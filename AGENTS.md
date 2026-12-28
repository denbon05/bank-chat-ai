# AGENTS.md

- `docs/specs/` is frozen history: why each part was built the way it was, in the names of that time. The code and the tests are the source of truth; leave the specs as they are.
- Markdown is compact: each fact once, a command or a table before prose.
- A top-level folder of code is one process: `api`, `mock_bank`, `actions`, `pdp` (policy decision point), `guardrail`. They don't import each other; what two of them need goes to `core/`. `evals/`, `scripts/` and `tests/` may import anything.
- Stage and commit only when the developer asked for it.
- A name says what a value holds or what a function, a script or a make target does (`describe_unreachable_services`, `STATE_ERRORS`). Comments are in English and explain why.
- A `# TODO: <what changes>` marker names a planned change at the spot it applies to. Remove the marker when the change lands.
- After changing dependencies run `make install`: CI refuses an outdated `uv.lock`.
