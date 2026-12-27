# The targets that share their name with a folder.
.PHONY: bench actions pdp guardrail

help:
	@echo "make install    - зависимости (uv sync) и pre-push хук"
	@echo "make setup      - install + migrate + seed"
	@echo "make infra      - postgres+pgvector (docker compose)"
	@echo "make migrate    - применить db/*.sql"
	@echo "make seed       - демо-данные + база знаний в Postgres"
	@echo "make up         - база, локальная модель, эмбеддинги и пять сервисов в tmux (сессия bank)"
	@echo "make down       - остановить их; база остаётся"
	@echo "make llm        - локальная модель на llama.cpp (:8081)"
	@echo "make embeddings - модель эмбеддингов для поиска по базе знаний (:8082)"
	@echo "make bench      - скорость локальной модели (CLOUD=1 — облачной), LABEL=имя файла в runs/bench"
	@echo "make stand      - стенд готового: issuer + read-MCP + моки банка + веб-чат (:8100)"
	@echo "make api        - backend + оркестратор (BACKEND_PORT)         [агенты]"
	@echo "make actions    - action-MCP (:8220)                    [контракты]"
	@echo "make pdp        - PDP с политиками Dogwood (:9100)      [права]"
	@echo "make guardrail  - guardrail-сервис (:8300)              [guardrail]"
	@echo "make snapshot   - пересчитать векторы базы знаний (сервер эмбеддингов из EMBED_*)"
	@echo "make lint       - ruff по всему коду"
	@echo "make typecheck  - basedpyright по всему коду"
	@echo "make test       - test-unit и test-integration"
	@echo "make test-unit  - юнит-тесты: ни базы, ни сервисов, ни .env"
	@echo "make test-integration - тесты со своим Postgres, нужен Docker"
	@echo "make e2e        - сквозные тесты на поднятом стеке, без модели"
	@echo "make eval       - прогон golden set в runs/; LABEL=метка (без неё черновик), COMPARE_TO=прогон для сравнения"
	@echo "make gate       - прогон golden set и сверка с thresholds.json"
	@echo "make check-run  - сверка записанного прогона с thresholds.json, без нового; RUN=каталог (runs/last)"
	@echo "make smoke-evals - три сценария golden set, без записи прогона"
	@echo "make scenarios  - диалоговые сценарии на живой LLM      [сценарии]"
	@echo "make dataset    - датасет дообучения: сбор + синтетика (стенд и api подняты)"
	@echo "make release    - выпуск: python -m scripts.release v0.X --notes ТЕКСТ"
	@echo "make verify     - та ли версия отвечает (check_version)"
	@echo "make rollback   - откат: python -m scripts.rollback v0.X"
	@echo "make metrics    - отчёт по llm_calls"
	@echo "make trace      - один ход: llm_calls, tool_calls, audit_log; T=trace_id, без него последний"
	@echo "make tco        - стоимость диалога и break-even"
	@echo "make reset      - вернуть демо-данные моков в исходное"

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
	uv run python -m core.seed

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
# article vectors of the same model, and kb/vectors.json holds this one's.
# -ub is the longest text in tokens: the model reads 2048, the default is 512.
embeddings:
	llama-server -m models/embeddinggemma-300m-qat-Q4_0.gguf --alias embeddinggemma-300m-qat \
		--embedding -ub 2048 --host 127.0.0.1 --port 8082

LABEL ?= run
CLIENTS ?= 1
TURNS ?= 4
bench:
	uv run python -m bench.bench --label $(LABEL) --clients $(CLIENTS) --turns $(TURNS) $(if $(CLOUD),--cloud)

stand:
	uv run python stand.py

# LOG_LEVEL is for our own lines (core/logging.py), --log-level for uvicorn's.
LOG_LEVEL ?= DEBUG
api:
	LOG_LEVEL=$(LOG_LEVEL) uv run uvicorn app.main:app --host 127.0.0.1 --port $$(uv run python -c 'from core import config; print(config.BACKEND_PORT)') --log-level warning

actions:
	uv run uvicorn actions.server:app --host 127.0.0.1 --port $$(uv run python -c 'from core import config; print(config.ACTIONS_PORT)') --log-level warning

pdp:
	uv run python -m pdp.service

guardrail:
	uv run python -m guardrail.service

snapshot:
	uv run python -m kb.build_snapshot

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
