# AGENTS.md

- use .venv/bin/python as python
- use .venv/bin/pytest as pytest
- use `uv add <package>` to add a core package
- use `uv add --group=test <package>` to add a test package
- use `uv add --group=dev <package>` to add a dev-only package

Line length is 88. `ruff format` when you change Python. Ruff and mypy are configured in `pyproject.toml`. They are not a required gate.

Required check: `.venv/bin/pytest`. Coverage floor is 80% of `munchkin`.

## Graphify

Knowledge graph lives at `graphify-out/`.

- For codebase questions, run `graphify query "<question>"` when `graphify-out/graph.json` exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for one concept.
- Read `graphify-out/GRAPH_REPORT.md` only when query, path, and explain are not enough.
- After changing code or docs, run `graphify update .` (AST for code). Re-run semantic extraction when docs change.

## Architecture

Prefer classes that own a real workflow boundary: corpus loading, the GPT network, training, generation. Constructor collaborators over a pile of free functions that share hidden state. Do not add a class that is only a namespace.

Terms are in `CONTEXT.md`. A training config is not a model. The character corpus and the BPE corpus are not the same run.

## Docstrings

Napoleon style on non-test Python.

- Class docstring states the contract. Include `Args:` when the constructor takes arguments.
- Function docstring: one-line summary, then only the sections that apply: `Side Effects:`, `Args:`, `Keyword Args:`, `Raises:`, `Returns:` or `Yields:`.
- No empty sections. No `None.` placeholders.
- `#:` comments on class attributes, attributes assigned in `__init__`, and module globals.

## Tests

The suite trains the character corpus on CPU with a toy override (`n_layer=1`, `n_head=1`, `n_embd=32`, `block_size=16`, `batch_size=2`, `max_iters=2`, `eval_iters=1`, `device=cpu`). It checks a real forward, a finite loss, the short loop, and a short generate. One test encodes a short string with the BPE encoder.

Do not run the published `shakespeare-char` schedule. It takes one to two hours to converge. Do not run the BPE `shakespeare` schedule. It takes days. `GPTTrainer.train` evaluates when `iter_num` is 0, so leave `eval_iters` at 1 in tests.

## Do not

- Weaken or delete a test to clear the coverage floor.
- Point tests at OpenWebText or any other download.
