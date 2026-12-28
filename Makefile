# The targets that share their name with a folder.
.PHONY: api actions pdp guardrail

help:
	@echo "make install               - dependencies (uv sync) and the pre-push hook"
	@echo "make infra                 - Postgres with pgvector (docker compose)"
	@echo "make migrate               - apply db/*.sql"
	@echo "make seed                  - load the demo data and the knowledge base into Postgres, or put them back"
	@echo "make up                    - start the database, both model servers and the five services in tmux (session bank)"
	@echo "make down                  - stop them; the database keeps running"
	@echo "make llm                   - the local model on llama.cpp (:8081)"
	@echo "make embedding-server      - the embedding model of the knowledge base search (:8082)"
	@echo "make mock-bank             - the mock bank: token issuer, read-only MCP servers, REST API, web pages (:8100)"
	@echo "make api                   - the chat's HTTP API and its agents (:8000)"
	@echo "make actions               - the MCP server of actions (:8220)"
	@echo "make pdp                   - the policy decision point (PDP): allows or denies each step of a confirmation card (:9100)"
	@echo "make guardrail             - the guardrail service (:8300)"
	@echo "make kb-vectors            - compute the vectors of the knowledge base again, on the server in EMBED_URL"
	@echo "make lint                  - ruff on all code"
	@echo "make typecheck             - basedpyright on all code"
	@echo "make test                  - test-unit and test-integration"
	@echo "make test-unit             - unit tests: no database, no services, no .env"
	@echo "make test-integration      - tests that start their own Postgres, with Docker"
	@echo "make e2e                   - end-to-end tests on the running stack, without a model"
	@echo "make eval                  - run the golden set on real models and record it in runs/; LABEL=name (git ignores a run without it), COMPARE_TO=runs/<run>"
	@echo "make gate                  - run the golden set and fail if a metric is below evals/thresholds.json; the run is a draft: a release needs make eval LABEL=name"
	@echo "make check-recorded-run    - check a recorded run against evals/thresholds.json, without a new one; RUN=folder (runs/last)"
	@echo "make smoke-evals           - three scenarios of the golden set, without recording a run"
	@echo "make play-dialogs          - play the dialogs of data/dialogs on real models"
	@echo "make check-running-version - check that what runs is the released version: model file, prompts, settings, then smoke-evals"
	@echo "make bench                 - measure the local model's speed (CLOUD=1: the cloud one's); LABEL=file name in runs/bench"
	@echo "make model-usage           - tokens, latency and cost of the last day's agent runs, per model"
	@echo "make compare-costs         - what a dialog costs in the cloud, locally and with both, and the break-even point"
	@echo "make trace                 - a turn and the others about its card, in time order; TRACE_ID=id, the newest without it"
	@echo "make dataset               - build the fine-tuning dataset: replay the chat, then ask the cloud model for more examples"
	@echo ""
	@echo "These reset the demo data: e2e, eval, gate, smoke-evals, play-dialogs, check-running-version, dataset."
	@echo "These call the paid cloud model, if .env has one: eval, gate, play-dialogs, dataset, bench CLOUD=1."

install:
	uv sync
	git config core.hooksPath .githooks

test: test-unit test-integration

test-unit:
	uv run pytest tests/unit

test-integration:
	uv run pytest tests/integration

# The tests start no service themselves and reset the demo data.
e2e:
	uv run pytest tests/e2e

infra:
	docker compose -p bank-chat-ai up -d

migrate:
	uv run python -m core.db migrate

seed:
	uv run python -m mock_bank.seed

up: infra
	./scripts/up.sh

down:
	./scripts/down.sh

# Variables exported in the shell win over .env, as for the services:
# LLM_LOCAL_MODEL_PATH=... make llm serves another file.
llm:
	exported=$$(export -p); . ./.env; eval "$$exported"; exec llama-server -m "$$LLM_LOCAL_MODEL_PATH" --alias "$$LLM_LOCAL_MODEL" \
		-c $${LLM_LOCAL_CTX:-16384} -ngl 99 -fa on --parallel 1 --jinja \
		--host 127.0.0.1 --port 8081 --reasoning off

# The file is fixed, not a setting: a question's vector is comparable only with
# article vectors of the same model, and data/kb/vectors.json holds this one's.
# -ub is the longest text in tokens: the model reads 2048, the default is 512.
embedding-server:
	llama-server -m models/embeddinggemma-300m-qat-Q4_0.gguf --alias embeddinggemma-300m-qat \
		--embedding -ub 2048 --host 127.0.0.1 --port 8082

LABEL ?= run
CLIENTS ?= 1
TURNS ?= 4
bench:
	uv run python -m scripts.bench --label $(LABEL) --clients $(CLIENTS) --turns $(TURNS) $(if $(CLOUD),--cloud)

mock-bank:
	uv run python -m mock_bank.app

# LOG_LEVEL is for our own lines (core/logging.py), --log-level for uvicorn's.
LOG_LEVEL ?= DEBUG
api:
	LOG_LEVEL=$(LOG_LEVEL) uv run uvicorn api.main:app --host 127.0.0.1 --port $$(uv run python -c 'from core import config; print(config.API_PORT)') --log-level warning

actions:
	uv run uvicorn actions.server:app --host 127.0.0.1 --port $$(uv run python -c 'from core import config; print(config.ACTIONS_PORT)') --log-level warning

pdp:
	uv run python -m pdp.service

guardrail:
	LOG_LEVEL=$(LOG_LEVEL) uv run python -m guardrail.service

kb-vectors:
	uv run python -m mock_bank.kb_vectors

lint:
	uv run ruff check .

typecheck:
	uv run basedpyright

# LABEL=v0.2-base names the run: git ignores runs without a label (runs/*_run/),
# and a release needs a run it can commit. The report compares the run with the
# current release's one, or with COMPARE_TO=runs/<run>.
eval:
	uv run python -m evals.run_evals --label $(LABEL) $(if $(COMPARE_TO),--compare-to $(COMPARE_TO))

gate:
	uv run python -m evals.run_evals --gate

# The thresholds on a recorded run: no new run, so no models and no cost.
RUN ?= runs/last
check-recorded-run:
	uv run python -m evals.check_recorded_run $(RUN)

smoke-evals:
	uv run python -m evals.run_evals --smoke-set

play-dialogs:
	uv run python -m scripts.play_dialogs

dataset:
	uv run python -m scripts.build_dataset --all

check-running-version:
	uv run python -m scripts.check_running_version

model-usage:
	uv run python -m scripts.model_usage

TRACE_ID ?=
trace:
	uv run python -m scripts.show_trace $(TRACE_ID)

compare-costs:
	uv run python -m scripts.compare_costs
