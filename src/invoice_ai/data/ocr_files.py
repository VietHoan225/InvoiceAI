"""Intact OCR text from the original SROIE Task 1/2 annotation files.

The Hugging Face conversion keeps only the text before the first comma of every OCR
line. The original files hold the full line as ``x1,y1,...,x4,y4,text`` where the text
itself may contain commas, so the text is everything after the eighth comma. This module
reads those files at a pinned revision and swaps the truncated words for the intact ones
after proving that both sources describe the same lines.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import Any

from invoice_ai.config import ConfigError
from invoice_ai.data.download import DatasetSource, validate_immutable_revision

LOGGER = logging.getLogger(__name__)

OCR_SOURCE_KIND = "sroie_task1_box_files"
SUPPORTED_SPLITS = frozenset({"train", "test"})
REVISION_MARKER = ".revision"
# Boxes must match exactly; a few lines may differ in text because the two sources fixed
# different typos, but many differences mean the files were paired with the wrong receipts.
MAX_TEXT_DIFFERENCE_RATIO = 0.01

GitRunner = Callable[[Sequence[str], Path], str]


class OcrFileError(ValueError):
    """Raised when OCR files are malformed, cannot be fetched, or do not match the dataset."""


@dataclass(frozen=True, slots=True)
class OcrFileSource:
    """Pinned location of the original OCR box files for one dataset split."""

    repository: str
    revision: str
    box_directory: str
    split: str

    def __post_init__(self) -> None:
        if not isinstance(self.repository, str) or not self.repository.strip():
            raise ConfigError("data.ocr_source.repository must be a non-empty string.")
        object.__setattr__(self, "revision", validate_immutable_revision(self.revision))
        if not isinstance(self.box_directory, str) or not self.box_directory.strip():
            raise ConfigError("data.ocr_source.box_directory must be a non-empty string.")
        directory = PurePosixPath(self.box_directory)
        if directory.is_absolute() or ".." in directory.parts:
            raise ConfigError("data.ocr_source.box_directory must stay inside the repository.")
        if self.split not in SUPPORTED_SPLITS:
            raise ConfigError(f"data.ocr_source.split must be one of {sorted(SUPPORTED_SPLITS)}.")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> OcrFileSource | None:
        """Read ``data.ocr_source``; return ``None`` when it is not configured."""

        data = config.get("data")
        if not isinstance(data, Mapping):
            raise ConfigError("Configuration section 'data' must be a mapping.")
        block = data.get("ocr_source")
        if block is None:
            return None
        if not isinstance(block, Mapping):
            raise ConfigError("data.ocr_source must be a mapping.")
        if block.get("kind") != OCR_SOURCE_KIND:
            raise ConfigError(f"data.ocr_source.kind must be '{OCR_SOURCE_KIND}'.")
        unknown = set(block) - {"kind", "repository", "revision", "box_directory", "split"}
        if unknown:
            raise ConfigError("Unknown data.ocr_source fields: " + ", ".join(sorted(unknown)))
        return cls(
            repository=block.get("repository"),  # type: ignore[arg-type]
            revision=block.get("revision"),  # type: ignore[arg-type]
            box_directory=block.get("box_directory"),  # type: ignore[arg-type]
            split=block.get("split"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class OcrProvenance:
    """What was read, recorded in the fingerprint so changed text yields a new dataset."""

    repository: str
    revision: str
    box_directory: str
    split: str
    file_count: int
    files_sha256: str
    text_differences: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        return {
            "box_directory": self.box_directory,
            "file_count": self.file_count,
            "files_sha256": self.files_sha256,
            "repository": self.repository,
            "revision": self.revision,
            "split": self.split,
            "text_differences": self.text_differences,
            "text_source": OCR_SOURCE_KIND,
        }


@dataclass(frozen=True, slots=True)
class OcrLine:
    """One OCR line: its box as ``(x1, y1, x3, y3)`` and its full text."""

    box: tuple[int, int, int, int]
    text: str


def parse_box_file(content: str, *, context: str) -> tuple[OcrLine, ...]:
    """Parse ``x1,y1,x2,y2,x3,y3,x4,y4,text`` lines, keeping commas inside the text."""

    lines: list[OcrLine] = []
    for number, raw in enumerate(content.splitlines(), start=1):
        if not raw.strip():
            continue
        parts = raw.split(",", 8)
        if len(parts) != 9:
            raise OcrFileError(f"{context} line {number}: expected 8 coordinates and a text.")
        try:
            x1, y1, _x2, _y2, x3, y3, _x4, _y4 = (int(value) for value in parts[:8])
        except ValueError as error:
            raise OcrFileError(f"{context} line {number}: coordinates must be integers.") from error
        text = parts[8].strip()
        if not text:
            raise OcrFileError(f"{context} line {number}: text must not be empty.")
        lines.append(OcrLine(box=(x1, y1, x3, y3), text=text))
    if not lines:
        raise OcrFileError(f"{context}: no OCR lines found.")
    return tuple(lines)


def default_git_runner(arguments: Sequence[str], working_directory: Path) -> str:
    """Run ``git`` without a shell and return its standard output."""

    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=working_directory,
            check=True,
            capture_output=True,
            text=True,
            timeout=900,
        )
    except FileNotFoundError as error:
        raise OcrFileError("git is required to fetch the OCR files but was not found.") from error
    except subprocess.TimeoutExpired as error:
        raise OcrFileError("git timed out while fetching the OCR files.") from error
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or "").strip().splitlines()[-1:] or ["no error output"]
        raise OcrFileError(f"git {arguments[0]} failed: {detail[0]}") from error
    return completed.stdout


def fetch_ocr_files(
    source: OcrFileSource,
    destination: Path,
    *,
    git: GitRunner = default_git_runner,
) -> Path:
    """Fetch only the box directory at the pinned revision and return its path.

    The result is reused while its revision marker matches, so repeated runs are offline.
    """

    box_path = destination / source.box_directory
    marker = destination / REVISION_MARKER
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == source.revision:
        if box_path.is_dir():
            return box_path

    partial = destination.with_name(destination.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    LOGGER.info("Fetching OCR files %s@%s", source.repository, source.revision)
    git(["init", "-q"], partial)
    git(["remote", "add", "origin", source.repository], partial)
    git(["sparse-checkout", "set", "--no-cone", f"/{source.box_directory.strip('/')}/"], partial)
    git(["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", source.revision], partial)
    git(["checkout", "-q", "--detach", "FETCH_HEAD"], partial)
    head = git(["rev-parse", "HEAD"], partial).strip()
    if head != source.revision:
        raise OcrFileError(f"Fetched revision {head} does not match pinned {source.revision}.")
    shutil.rmtree(partial / ".git", ignore_errors=True)
    (partial / REVISION_MARKER).write_text(source.revision + "\n", encoding="utf-8")
    shutil.rmtree(destination, ignore_errors=True)
    partial.rename(destination)
    return box_path


def load_box_files(box_path: Path) -> tuple[tuple[tuple[OcrLine, ...], ...], str, int]:
    """Parse every ``*.csv`` in name order; return lines per file, a content digest, and count."""

    paths = sorted(box_path.glob("*.csv"))
    if not paths:
        raise OcrFileError(f"No OCR box files found in {box_path}.")
    parsed: list[tuple[OcrLine, ...]] = []
    digest = sha256()
    for path in paths:
        data = path.read_bytes()
        digest.update(f"{path.name}:{sha256(data).hexdigest()}\n".encode())
        parsed.append(parse_box_file(data.decode("utf-8", errors="replace"), context=path.name))
    return tuple(parsed), digest.hexdigest(), len(paths)


class _OcrOverlaySplit:
    """Lazy view of a split whose ``words`` come from intact OCR text."""

    def __init__(self, split: Any, words: Sequence[Sequence[str]]) -> None:
        self._split = split
        self._words = words
        self.features = getattr(split, "features", None)

    @property
    def column_names(self) -> Any:
        return self._split.column_names

    def __len__(self) -> int:
        return len(self._words)

    def __getitem__(self, item: int | str) -> Any:
        if isinstance(item, str):
            return self._split[item]
        record = dict(self._split[item])
        record["words"] = list(self._words[item])
        return record

    def __iter__(self) -> Iterator[Any]:
        for index in range(len(self._words)):
            yield self[index]


def _column(split: Any, name: str) -> list[Any]:
    if hasattr(split, "column_names"):
        return list(split[name])
    return [record[name] for record in split]


def overlay_intact_words(
    split: Any,
    files: Sequence[Sequence[OcrLine]],
    *,
    split_name: str,
) -> tuple[_OcrOverlaySplit, int]:
    """Pair every record with its file and prove both sources describe the same lines.

    Returns the overlay and the number of lines whose text differs between the sources.
    """

    keys = _column(split, "key")
    boxes = _column(split, "bboxes")
    words = _column(split, "words")
    if len(files) != len(keys):
        raise OcrFileError(
            f"Split '{split_name}' has {len(keys)} records but {len(files)} OCR files were found."
        )
    intact: list[list[str]] = []
    differences: list[str] = []
    total_lines = 0
    for index, lines in enumerate(files):
        context = f"split '{split_name}' record {index} ('{keys[index]}')"
        if len(lines) != len(boxes[index]):
            raise OcrFileError(
                f"{context}: {len(lines)} OCR lines but the dataset has {len(boxes[index])}."
            )
        pairs = zip(lines, boxes[index], words[index], strict=True)
        for position, (line, box, word) in enumerate(pairs):
            if tuple(int(value) for value in box) != line.box:
                raise OcrFileError(f"{context}: line {position} has a different box.")
            total_lines += 1
            if line.text.split(",", 1)[0].strip() != str(word).strip():
                differences.append(f"{context}: line {position} {word!r} != {line.text!r}")
        intact.append([line.text for line in lines])
    if len(differences) > MAX_TEXT_DIFFERENCE_RATIO * total_lines:
        raise OcrFileError(
            f"Split '{split_name}': {len(differences)} of {total_lines} OCR lines differ in text, "
            "so the files are probably paired with the wrong receipts."
        )
    for difference in differences:
        LOGGER.warning("OCR text differs between sources: %s", difference)
    return _OcrOverlaySplit(split, intact), len(differences)


def apply_configured_ocr(
    dataset: Mapping[str, Any],
    config: Mapping[str, Any],
    dataset_source: DatasetSource,
    *,
    git: GitRunner = default_git_runner,
) -> tuple[Mapping[str, Any], OcrProvenance | None]:
    """Replace truncated words with intact ones when ``data.ocr_source`` is configured."""

    source = OcrFileSource.from_config(config)
    if source is None:
        return dataset, None
    if source.split not in dataset:
        raise OcrFileError(f"Dataset has no split '{source.split}' for the OCR files.")
    destination = dataset_source.revision_root / "ocr" / source.revision
    box_path = fetch_ocr_files(source, destination, git=git)
    files, digest, count = load_box_files(box_path)
    overlay, differences = overlay_intact_words(
        dataset[source.split], files, split_name=source.split
    )
    merged = dict(dataset)
    merged[source.split] = overlay
    provenance = OcrProvenance(
        repository=source.repository,
        revision=source.revision,
        box_directory=source.box_directory,
        split=source.split,
        file_count=count,
        files_sha256=digest,
        text_differences=differences,
    )
    LOGGER.info("Using intact OCR text for split '%s' (%d files).", source.split, count)
    return merged, provenance
