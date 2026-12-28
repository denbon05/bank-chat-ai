# Bank chat on a local model

[![ci](https://github.com/denbon05/bank-chat-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/denbon05/bank-chat-ai/actions/workflows/ci.yml)

A bank's support chat answers clients about their accounts, cards and operations, and prepares actions such as blocking a card for the client to confirm. It runs on a local model (Gemma 4 E4B on llama.cpp) with a cloud model (Gemini) as a fallback. Eval scenarios with a gate measure the model layer against the cloud baseline.

## How it works

Each of the five services has a folder of its own; `core/` holds what they share.

- `api/`: the chat. A planner turns a client's message into steps for domain agents (data, operations, knowledge base, actions, tickets), and an editor writes the reply from their reports. `api/inference/` is the pool of model providers with failover, and guided JSON for the local model.
- `actions/`: actions are prepared as confirmation cards; `pdp/` checks the client's rights, and `guardrail/` stops attacks before the chat model sees them, by rules and by a small classifier ([prompt-injection-guard](https://huggingface.co/Horizon-Labs/prompt-injection-guard-base)).
- `mock_bank/`: the bank's mock services and the web chat.
- `evals/`: the golden set (the eval scenarios) and the gate thresholds; every labelled run is kept in `runs/`.

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Docker for Postgres with pgvector
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server`) and two GGUF files: the chat model (the measured one is Gemma 4 E4B, Q4_K_M) and EmbeddingGemma 300M for the knowledge base search
- 640 MB for the guardrail's classifier, downloaded on its first start
- tmux, if the services should start with one command

## Setup

```bash
git clone https://github.com/denbon05/bank-chat-ai.git
cd bank-chat-ai
make install                    # uv sync and the pre-push hook
cp .env.example .env
make infra migrate seed         # Postgres in Docker, schema, demo data
```

Download the models; git ignores `models/`. The URLs name the repository's commit, not `main`: the chat model's file on `main` was uploaded four times, and the released version pins this one by its sha256:

```bash
mkdir -p models
curl -fL -o models/gemma-4-E4B-it-Q4_K_M.gguf \
  https://huggingface.co/lmstudio-community/gemma-4-E4B-it-GGUF/resolve/99210a71094c6aa8559f764e0cadedd7d89de94d/gemma-4-E4B-it-Q4_K_M.gguf
curl -fL -o models/embeddinggemma-300m-qat-Q4_0.gguf \
  https://huggingface.co/lmstudio-community/embeddinggemma-300m-qat-GGUF/resolve/e5f35b9a4eb9c87c376c4139ae5229a9e2ba6bc9/embeddinggemma-300m-qat-Q4_0.gguf
```

In `.env`, fill in the providers:

- `LLM_LOCAL_MODEL_PATH`: the path to the GGUF file, `models/gemma-4-E4B-it-Q4_K_M.gguf`;
- `LLM_LOCAL_MODEL`: the name the server gives the model, one per file (`gemma-4-e4b-it-q4_k_m`): a release records the file under it;
- `LLM_LOCAL_BASE_URL=http://127.0.0.1:8081/v1` and `LLM_LOCAL_STACK=llama.cpp` for `make llm`;
- `LLM_CLOUD_*`: an OpenAI-compatible cloud endpoint, its model and key;
- `LLM_PROVIDER_ORDER`: the providers to try, in order (`local,cloud`: the local model first, the cloud as fallback; or `local` alone);
- `ROUTING_MODE`: `prompt` sends complex questions to the cloud and the rest to the local model; `off` sends every question to the first provider in the order.

`.env.example` already has `LLM_PROVIDER_ORDER=local,cloud`, `ROUTING_MODE=prompt` and `ANONYMIZE_CLOUD=1`, the settings [v0.6 was accepted with](docs/acceptance.md).

With `ANONYMIZE_CLOUD=1` the cloud gets placeholders instead of the clients' names, phones, emails and account numbers, and only the last four digits of a card. Known limits: another person's name is hidden only with an initial ("John K."), so "Jan Kowalski" or a bare "John" goes to the cloud as written; and the demo's account ids hold a first name (`acc_anna_main`).

## Run

```bash
make up      # the two model servers and five services in tmux session "bank"
make down    # stop them; the database keeps running
```

The web chat opens on http://127.0.0.1:8100. To run the services one by one, start each in its own terminal:

```bash
make llm         # the chat model on llama-server, :8081, reasoning off
make embeddings  # the embedding model on llama-server, :8082; without it the search ranks articles by words
make mock-bank   # mock bank and web chat, :8100
make api         # the chat itself, :8000
make actions     # action server, :8220
make pdp         # rights checks, :9100
make guardrail   # attack filter, :8300; GUARDRAIL_MODEL=0 checks by its rules alone
```

## Checks

```bash
make lint typecheck
make test-unit          # nothing has to run, not even the database
make test-integration   # needs Docker: the tests start a Postgres of their own
make test               # the unit and the integration tests
make e2e                # needs the running stack, but no model
make gate               # the golden set on the running stack, compared with evals/thresholds.json
make check-run          # the last recorded run against the thresholds; RUN=runs/<run> for another one
make scenarios          # multi-turn dialogs on the running stack
```

With colima, the integration tests also need `export TESTCONTAINERS_DOCKER_SOCKET_OVERRIDE=/var/run/docker.sock`. `make e2e` starts no service itself, and it resets the mock bank to its demo data.

`make gate` and `make scenarios` call the real models: run them with one provider in `LLM_PROVIDER_ORDER` and `ROUTING_MODE=off` to measure that provider. A run is refused when the api was started with other model settings (`GET /api/settings`) than this shell has.

Every run writes `runs/<date>_<label>/` with a `report.md` that compares it with the current release's run, or with another one: `make eval LABEL=<label> COMPARE_TO=runs/<run>`. Without a label it is a draft that git ignores.

CI runs lint, typecheck, `make test` and, on a stack without a model, `make e2e`. The pre-push hook runs only lint, typecheck and the unit tests; `git push --no-verify` skips it.

## Fine-tuning

The local model learns from the cloud model's calls:

```bash
LLM_PROVIDER_ORDER=cloud LLM_CAPTURE_DIR=data/finetune/capture make up
make dataset    # replay with every model call captured, plus the cloud model's synthetic data: paid calls
```

`data/finetune/dataset.jsonl` is the training set. `held_out.jsonl` keeps out the golden set (the eval scenarios) and every record that repeats one of its messages. Train on Kaggle with [training/lora_kaggle.ipynb](training/lora_kaggle.ipynb) (its first cell says how to set it up): it uploads the GGUF to a Hugging Face model repo. `uv run python -m scripts.build_dataset --eval-paraphrases` replays the held-out paraphrases of the golden messages on the running stack: run it on the local model before and after fine-tuning.

To run the fine-tuned model, download it from its private Hugging Face repo (with a token that can read it) and point `LLM_LOCAL_MODEL_PATH` in `.env` at it:

```bash
hf download denbon05/bank-chat-gemma-4-E4B-it-GGUF bank-chat-gemma-4-E4B-it-Q4_K_M.gguf --revision v1 --local-dir models
```

## Documentation

- [docs/specs](docs/specs/README.md): the decisions behind each part, written for coding agents.

## License

[MIT](LICENSE)
