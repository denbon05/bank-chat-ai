# The targets that share their name with a folder.
.PHONY: api actions pdp guardrail

help:
	@echo "make install    - dependencies (uv sync) and the pre-push hook"
	@echo "make setup      - install + migrate + seed"
	@echo "make infra      - Postgres with pgvector (docker compose)"
	@echo "make migrate    - apply db/*.sql"
	@echo "make seed       - load the demo data and the knowledge base into Postgres"
	@echo "make up         - start the database, both model servers and the five services in tmux (session bank)"
	@echo "make down       - stop them; the database keeps running"
	@echo "make llm        - the local model on llama.cpp (:8081)"
	@echo "make embeddings - the embedding model of the knowledge base search (:8082)"
	@echo "make bench      - measure the local model's speed (CLOUD=1: the cloud one's); LABEL=file name in runs/bench"
	@echo "make mock-bank  - the mock bank: token issuer, read-only MCP servers, REST API, web pages (:8100)"
	@echo "make api        - the chat's HTTP API and its agents (:8000)"
	@echo "make actions    - the MCP server of actions (:8220)"
	@echo "make pdp        - the policy decision point with the Dogwood policies (:9100)"
	@echo "make guardrail  - the guardrail service (:8300)"
	@echo "make snapshot   - compute the vectors of the knowledge base again, on the server in EMBED_URL"
	@echo "make lint       - ruff on all code"
	@echo "make typecheck  - basedpyright on all code"
	@echo "make test       - test-unit and test-integration"
	@echo "make test-unit  - unit tests: no database, no services, no .env"
	@echo "make test-integration - tests that start their own Postgres, with Docker"
	@echo "make e2e        - end-to-end tests on the running stack, without a model"
	@echo "make eval       - run the golden set into runs/; LABEL=name (a draft without it), COMPARE_TO=run to compare with"
	@echo "make gate       - run the golden set and check it against thresholds.json"
	@echo "make check-run  - check a recorded run against thresholds.json, without a new one; RUN=folder (runs/last)"
	@echo "make smoke-evals - three scenarios of the golden set, without recording a run"
	@echo "make scenarios  - play the dialogs of data/dialogs on the running stack"
	@echo "make dataset    - collect, generate and build the fine-tuning dataset on the running stack"
	@echo "make release    - release a version: python -m scripts.release v0.X --notes TEXT"
	@echo "make verify     - check that the current version is the one that answers"
	@echo "make rollback   - go back to a version: python -m scripts.rollback v0.X"
	@echo "make metrics    - report on the recent model calls (llm_calls)"
	@echo "make trace      - a turn and the others about its card, in time order; T=trace_id, the newest without it"
	@echo "make tco        - what a dialog costs in the cloud and locally, and the break-even point"
	@echo "make reset      - put the mock bank's demo data back"

install:
	uv sync
	git config core.hooksPath .githooks

setup: install migrate seed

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

# A candidate model before its release, with the flags of scripts/launch_local.py,
# which serves released versions. Variables exported in the shell win over .env,
# as for the services: LLM_LOCAL_MODEL_PATH=... make llm serves another file.
llm:
	exported=$$(export -p); . ./.env; eval "$$exported"; exec llama-server -m "$$LLM_LOCAL_MODEL_PATH" --alias "$$LLM_LOCAL_MODEL" \
		-c $${LLM_LOCAL_CTX:-16384} -ngl 99 -fa on --parallel 1 --jinja \
		--host 127.0.0.1 --port 8081 --reasoning off

# The file is fixed, not a setting: a question's vector is comparable only with
# article vectors of the same model, and data/kb/vectors.json holds this one's.
# -ub is the longest text in tokens: the model reads 2048, the default is 512.
embeddings:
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

snapshot:
	uv run python -m mock_bank.kb_snapshot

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
check-run:
	uv run python -m evals.check_run $(RUN)

smoke-evals:
	uv run python -m evals.run_evals --smoke-set

scenarios:
	uv run python scripts/run_scenarios.py

dataset:
	uv run python -m scripts.build_dataset --all

# POST-QA: drop make release and make rollback. Both scripts need a version
# and more, which a make target without variables can't pass; call the
# scripts instead.
release:
	uv run python -m scripts.release

verify:
	uv run python -m scripts.check_version

rollback:
	uv run python -m scripts.rollback

metrics:
	uv run python -m scripts.metrics_report

# T picks the turn; without it the newest one is shown.
T ?=
trace:
	uv run python -m scripts.show_trace $(T)

tco:
	uv run python -m scripts.tco

reset:
	curl -s -X POST http://127.0.0.1:8100/mock/admin/reset
