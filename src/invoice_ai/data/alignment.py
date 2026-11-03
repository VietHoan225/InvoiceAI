"""Strict, deterministic alignment of SROIE entity strings to OCR words."""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from invoice_ai.data.sroie import LexicalWord

ENTITY_FIELDS = ("company", "address", "date", "total")


class AlignmentError(ValueError):
    """Raised when entity input is malformed or matched spans conflict."""


class AlignmentConflictError(AlignmentError):
    """Raised when independently matched entity fields overlap."""


class AlignmentStatus(str, Enum):
    """Possible strict alignment outcomes for one entity field."""

    MATCHED = "matched"
    UNMATCHED = "unmatched"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True, slots=True)
class AlignmentCandidate:
    """One contiguous lexical-word span matching a normalized entity."""

    word_start: int
    word_end: int
    ocr_text: str
    normalized_text: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable audit representation."""

        return {
            "word_start": self.word_start,
            "word_end": self.word_end,
            "ocr_text": self.ocr_text,
            "normalized_text": self.normalized_text,
        }


@dataclass(frozen=True, slots=True)
class FieldAlignment:
    """Auditable strict-alignment result for one Task 3 field."""

    field: str
    entity_text: str
    normalized_entity: str
    status: AlignmentStatus
    candidates: tuple[AlignmentCandidate, ...]
    method: str = "strict_normalized"

    @property
    def matched_candidate(self) -> AlignmentCandidate | None:
        """Return the unique matched candidate, if one exists."""

        if self.status is AlignmentStatus.MATCHED:
            return self.candidates[0]
        return None

    @property
    def labeled_candidates(self) -> tuple[AlignmentCandidate, ...]:
        """Return every candidate that receives labels: all occurrences of a found entity."""

        if self.status in (AlignmentStatus.MATCHED, AlignmentStatus.AMBIGUOUS):
            return self.candidates
        return ()

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable audit representation."""

        return {
            "field": self.field,
            "entity_text": self.entity_text,
            "normalized_entity": self.normalized_entity,
            "status": self.status.value,
            "method": self.method,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }


def normalize_for_matching(value: str) -> str:
    """Normalize Unicode, case, punctuation, and whitespace for strict matching."""

    if not isinstance(value, str):
        raise AlignmentError("Alignment text must be a string.")
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(character for character in normalized if character.isalnum())


def align_entity(
    field: str,
    entity_text: str,
    words: Sequence[LexicalWord],
) -> FieldAlignment:
    """Enumerate exact normalized occurrences and classify one field alignment."""

    if field not in ENTITY_FIELDS:
        raise AlignmentError(f"Unsupported SROIE entity field '{field}'.")
    if not isinstance(entity_text, str) or not entity_text.strip():
        raise AlignmentError(f"Entity '{field}' must be a non-empty string.")

    normalized_entity = normalize_for_matching(entity_text)
    if not normalized_entity:
        raise AlignmentError(
            f"Entity '{field}' has no alphanumeric characters after normalization."
        )

    candidates = _find_candidates(normalized_entity, words)
    if not candidates:
        status = AlignmentStatus.UNMATCHED
    elif len(candidates) == 1:
        status = AlignmentStatus.MATCHED
    else:
        status = AlignmentStatus.AMBIGUOUS
    return FieldAlignment(
        field=field,
        entity_text=entity_text,
        normalized_entity=normalized_entity,
        status=status,
        candidates=candidates,
    )


def align_entities(
    entities: Mapping[str, str],
    words: Sequence[LexicalWord],
) -> tuple[FieldAlignment, ...]:
    """Align all four Task 3 fields in a fixed field order."""

    missing = set(ENTITY_FIELDS).difference(entities)
    if missing:
        raise AlignmentError(f"Missing SROIE entity fields: {', '.join(sorted(missing))}.")
    return tuple(align_entity(field, entities[field], words) for field in ENTITY_FIELDS)


def validate_non_overlapping_alignments(alignments: Sequence[FieldAlignment]) -> None:
    """Fail loudly if uniquely matched fields claim any shared lexical word."""

    claimed_words: dict[int, str] = {}
    for alignment in alignments:
        candidate = alignment.matched_candidate
        if candidate is None:
            continue
        for word_index in range(candidate.word_start, candidate.word_end):
            previous_field = claimed_words.get(word_index)
            if previous_field is not None:
                raise AlignmentConflictError(
                    "Matched entity spans conflict at word "
                    f"{word_index}: '{previous_field}' overlaps '{alignment.field}'."
                )
            claimed_words[word_index] = alignment.field


def _find_candidates(
    normalized_entity: str,
    words: Sequence[LexicalWord],
) -> tuple[AlignmentCandidate, ...]:
    normalized_words = tuple(normalize_for_matching(word.text) for word in words)
    document_parts: list[str] = []
    character_words: list[int] = []
    word_starts: dict[int, int] = {}
    word_ends: dict[int, int] = {}
    for word_index, normalized_word in enumerate(normalized_words):
        if not normalized_word:
            continue
        word_starts[word_index] = len(character_words)
        document_parts.append(normalized_word)
        character_words.extend([word_index] * len(normalized_word))
        word_ends[word_index] = len(character_words)

    normalized_document = "".join(document_parts)
    candidates: list[AlignmentCandidate] = []
    search_start = 0
    while search_start <= len(normalized_document) - len(normalized_entity):
        occurrence = normalized_document.find(normalized_entity, search_start)
        if occurrence < 0:
            break
        occurrence_end = occurrence + len(normalized_entity)
        first_word = character_words[occurrence]
        last_word = character_words[occurrence_end - 1]
        if occurrence == word_starts[first_word] and occurrence_end == word_ends[last_word]:
            candidates.append(
                AlignmentCandidate(
                    word_start=first_word,
                    word_end=last_word + 1,
                    ocr_text=" ".join(word.text for word in words[first_word : last_word + 1]),
                    normalized_text=normalized_document[occurrence:occurrence_end],
                )
            )
        search_start = occurrence + 1
    return tuple(candidates)
