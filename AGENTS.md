# AGENTS.md

- `docs/specs/` is frozen history: why each part was built the way it was. The code and the tests are the source of truth; leave the specs as they are.
- Stage and commit only when the developer asked for it.
- Text the bank's client sees (replies, cards, refusals) is in Russian until the move to English, because the checks match it. Mark every other Russian-dependent spot with `# I18N: <what changes>`.
- A name says what a value holds or what a function returns or does (`describe_unreachable_services`, `STATE_ERRORS`). Comments are in English and explain why.
- A `# POST-QA: <what changes>` marker names a planned change at the spot it applies to. Remove the marker when the change lands.
- After changing dependencies run `make install`: CI refuses an outdated `uv.lock`.
