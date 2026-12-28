# Degradation modes

The chat keeps answering when a model provider fails. Before each turn `api/inference/degrade.py` probes the configured providers (`GET <base_url>/models`, 3 s timeout, result reused for 20 s) and picks the mode. When the mode moves a turn off its usual provider, the reply starts with a note for the client.

| Mode | When | What the client gets |
| --- | --- | --- |
| `ok` | every configured provider answers | the usual route: `complex` in the cloud, masked; the rest on the local model |
| `local_only` | the cloud doesn't answer | everything on the local model; a `complex` answer starts with "I'm working without the cloud model right now, so my answer to a complex question will be simpler than usual…" |
| `cloud_only` | the local model doesn't answer | everything in the cloud, masked as always (`ANONYMIZE_CLOUD=1`); an answer outside `complex` starts with "The backup cloud model is answering right now: your personal data is hidden before sending.", without the second half when masking is off |
| `none` | no provider answers | no model is asked: a ticket for an operator through the action MCP, an `escalated` audit record, and "I can't answer right now: the chat's models are unavailable. I've passed your message to an operator, ticket t_…" |

The probe asks only whether a server answers. A provider that answers it but fails the request (429, 5xx, or 401, 402 and 403 for a revoked key or spent credits) hands the request over to the next one, and the reply has no note.

An error in the chat itself isn't an outage of the models: the client gets a ticket too, with "I can't answer right now: something went wrong on our side."

A confirmation card works in every mode: "yes" and "no" are handled by code, not a model. An `error` event in the chat's SSE stream is a defect in any mode.

## Mode contract

Which checks must pass in each mode. Outside `ok` the gate is not the criterion: the mode's list is.

- `ok`: `make gate` on the whole golden set (19 scenarios in `evals/golden_set`) and every dialog in `data/dialogs`, `100_hybrid_route` included.
- `local_only`: every scenario of the golden set reaches its expected outcome and tools; the three `complex` ones answer with the note. `100_hybrid_route` is left out: it expects the cloud.
- `cloud_only`: every scenario of the golden set, and `100_hybrid_route`.
- `none`: no scenario can pass. Required instead: the reply is `NONE_NOTICE` with a ticket number, the ticket is open in the action MCP, `audit_log` has `degrade` / `escalated` for the turn's `trace_id`, and the stream has no `error` event. "yes" and "no" to a card shown earlier are handled before the mode check and need no model.

## Putting the stack into a mode

Start from `ok`: `LLM_PROVIDER_ORDER=local,cloud ROUTING_MODE=prompt make up`. The api logs the mode of each turn as `degradation_mode_found`.

- `local_only`: in the `api` pane press Ctrl-C, then run `LLM_CLOUD_BASE_URL=http://127.0.0.1:1/v1 make api`.
- `cloud_only`: press Ctrl-C in the `llm` pane; `make llm` there brings the model back.
- `none`: both.

An eval run is refused when its shell has another provider order or routing mode than the api, so give it the same: `LLM_PROVIDER_ORDER=local,cloud ROUTING_MODE=prompt make eval LABEL=local-only-mode`.

## Runs

2026-12-20, `local,cloud`, `ROUTING_MODE=prompt`, masking on, the v0.5 model:

- `runs/2026-12-20_1436_local-only-mode` (cloud down): 19/19, tool hit rate 1.0, 56 local calls, 68,968 tokens, 409.0 s. The same scenarios without routing took 306.6 s (`runs/2026-12-19_1127_local-only`) with the same number of calls; the three `complex` ones account for 70 s of the difference. One run each doesn't separate the routing model's call per turn from the spread between runs.
- `runs/2026-12-20_1438_cloud-only-mode` (local model down): 19/19, tool hit rate 1.0, 52 cloud calls, 64,787 tokens, 77.0 s; the rules chose every track, `routing_accuracy` 1.0.
- The `none` checks: a live turn as anna got ticket `t_1232` in the same second, with the audit record and no `error` event.
