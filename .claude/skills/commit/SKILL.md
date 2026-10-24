---
name: commit
description: Suggest which files to add and what commit message to use for the current InvoiceAI changes. Never runs git add, commit, or push; the user does that.
disable-model-invocation: true
---

This skill only SUGGESTS. Never run `git add`, `git commit`, or `git push`, and
never stage or unstage anything. The user runs the commands.

1. Run `git status` and `git diff` (read-only) to see what changed. Work is on
   `main`.
2. Split the changes into logical commits, one concern each. Never suggest
   adding datasets, model weights, checkpoints, predictions, caches, logs,
   secrets, generated artifacts, or `LEARNING_PATH.md`. Point out any such file
   that appears in `git status`.
3. Suggest running `/verify` before committing, unless the user says to skip it.
4. For each suggested commit, output a ready-to-copy block:

   ```bash
   git add <file1> <file2> ...   # files by name, never `git add -A` or `.`
   git commit -m "type(scope): summary"
   ```

   Message format: a single line `type(scope): summary`, matching the history:
   - `feat(modeling): integrate LayoutLMv3 processor and token classifier`
   - `feat(data): add deterministic splits and dataset manifests`
   - `feat: add OCR normalization and BIO alignment`
   - `chore: establish project foundation`

   Types: `feat`, `fix`, `chore`, `docs`, `test`, `refactor`. Scope is optional
   and names the area (`data`, `modeling`, `training`, `cli`, ...). The summary
   is lowercase, imperative, with no trailing period.
5. No attribution in the message: no `Co-Authored-By`, no "Generated with
   Claude", no mention of Claude or any AI.
6. Do not suggest `git push` unless the user asks.
