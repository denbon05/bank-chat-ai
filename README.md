# Bank chat on a local model

[![ci](https://github.com/denbon05/bank-chat-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/denbon05/bank-chat-ai/actions/workflows/ci.yml)

A bank's support chat on a small local model (Gemma 4 E4B, llama.cpp), with a cloud model (Gemini) for complex questions and as a backup. It answers about accounts, cards and operations, and changes something, such as blocking a card, only after the client confirms it.

![The local model answers; it is stopped, the cloud takes over and says so; a card is blocked after a confirmation](docs/assets/demo.gif)

## Highlights

- **Local first.** A router sends complex questions to the cloud and the rest to the local model. When one fails, the other takes over.
- **Masked in the cloud.** Names, phones, emails and account numbers leave as placeholders and come back in the answer.
- **The model proposes, code decides.** An action first becomes a confirmation card. Code reads the "yes", a policy service allows the action, a repeated "yes" does nothing.
- **Measured.** A version is released only when its run of the golden set, 19 eval scenarios, passes the gate: the thresholds in [evals/thresholds.json](evals/thresholds.json).
- **Guarded.** Rules and a small classifier stop attacks before the model sees them.

## Numbers

The same 19 scenarios on a MacBook Air M4, 24 GB:

| Setup | Passed | Median answer | USD per dialog, 20,000 a month |
| --- | --- | --- | --- |
| [cloud](runs/2026-12-28_0749_cloud-baseline/report.md) | 19/19 | 3.8 s | 0.0046 |
| [local](runs/2026-12-28_0754_local-only/report.md) | 19/19 | 8.8 s | 0.0014 |
| [both, v1.0](runs/2026-12-28_1218_v1.0/report.md) | 19/19 | 7.4 s | 0.0030 |

Speed: 27 tokens/s locally, 82 in the cloud ([runs/bench](runs/bench)). Local costs less from about 5,800 dialogs a month ([docs/cost.md](docs/cost.md)).

## How it works

```mermaid
flowchart LR
    page[Web chat] --> api[api :8000]
    api --> local[Local model :8081]
    api -- masked --> cloud[Cloud model]
    api --> guardrail[guardrail :8300]
    api --> pdp[pdp, policy decision point :9100]
    api --> actions[actions, MCP :8220]
    api --> bank[mock_bank :8100<br/>read-only MCP, REST, access tokens]
    actions --> bank
    bank --> embeddings[Embedding model :8082]
    api & pdp & bank --> db[(Postgres + pgvector)]
```

1. The guardrail checks the message.
2. The router picks the model.
3. The planner splits the message into steps for narrow agents, which call MCP tools with the client's token.
4. An action becomes a confirmation card, if the policies allow it.
5. The editor writes the reply, and the guardrail checks it.

| Down | The client gets |
| --- | --- |
| cloud | local answers, with a note on complex questions |
| local model | cloud answers, masked, with a note |
| both | a ticket for an operator |
| guardrail | answers, but no actions |

Masking limits: another person's name is hidden only with an initial ("John K."), and the demo's account ids hold a first name (`acc_anna_main`).

## Setup

Needs [uv](https://docs.astral.sh/uv/), Docker, tmux, [llama.cpp](https://github.com/ggml-org/llama.cpp) and 7 GB for the models.

```bash
git clone https://github.com/denbon05/bank-chat-ai.git && cd bank-chat-ai
make install                    # dependencies and the pre-push hook
cp .env.example .env
make infra migrate seed         # Postgres in Docker, schema, demo data

mkdir -p models                 # pinned by commit: a release checks the file's sha256
curl -fL -o models/gemma-4-E4B-it-Q4_K_M.gguf \
  https://huggingface.co/lmstudio-community/gemma-4-E4B-it-GGUF/resolve/99210a71094c6aa8559f764e0cadedd7d89de94d/gemma-4-E4B-it-Q4_K_M.gguf
curl -fL -o models/embeddinggemma-300m-qat-Q4_0.gguf \
  https://huggingface.co/lmstudio-community/embeddinggemma-300m-qat-GGUF/resolve/e5f35b9a4eb9c87c376c4139ae5229a9e2ba6bc9/embeddinggemma-300m-qat-Q4_0.gguf
```

For the cloud, set `LLM_CLOUD_*` in `.env` to an OpenAI-compatible API. Without it the chat runs on the local model alone.

## Run

```bash
make up      # everything in the tmux session "bank"; the first start downloads the classifier, 640 MB
make down    # stop it; the database keeps running
make seed    # put the demo data back
```

Open http://127.0.0.1:8100. Anna may change her data, Ben only reads, Olivia is an operator. To see the backup work, press Ctrl-C in the `llm` pane and ask something.

## Checks

```bash
make lint typecheck test   # test needs Docker
make e2e                   # the running stack, no model
make gate                  # the golden set on real models, against the thresholds
make play-dialogs          # whole dialogs on real models; one needs the cloud
uv run python -m evals.measure_attack_classifier   # the attack classifier alone, seconds
uv run python -m evals.measure_routing             # how often each routing mode picks the right track
```

`e2e`, `gate` and `play-dialogs` reset the demo data. CI runs the first two lines. With colima: `export TESTCONTAINERS_DOCKER_SOCKET_OVERRIDE=/var/run/docker.sock`.

## Releases

A version is a git tag: code, prompts, the proving run, and the model's sha256 in [versions.json](versions.json).

```bash
make eval LABEL=v1.1                                  # on committed code
uv run python -m scripts.release v1.1 --notes "..."   # refuses a run that failed the gate
git push --follow-tags
```

Roll back, then check that the files, prompts and settings are the ones that passed:

```bash
make down && git checkout v1.0 && make migrate seed up
make verify   # in another terminal: make up stays in tmux; after v1.0 it is make check-running-version
```

## Fine-tuning

```bash
make down
LLM_PROVIDER_ORDER=cloud LLM_CAPTURE_DIR=data/finetune/capture make up
make dataset   # the cloud model's calls and synthetic data, without the golden set's messages; paid
```

[training/lora_kaggle.ipynb](training/lora_kaggle.ipynb) trains a LoRA adapter on Kaggle and uploads the merged GGUF to Hugging Face.

## License

[MIT](LICENSE)
