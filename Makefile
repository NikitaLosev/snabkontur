PYTHON ?= .venv/bin/python
SYSTEM ?= rules
SPLIT ?= dev
REPEAT ?= 3
# Сохраненные прогоны КТ-3 лежат в runs/, новый прогон пишется рядом, чтобы его можно было сверить
OUT ?= runs/repro
# Многошаговые сценарии КТ-3 по одному на обязательный тип project.md: второй шаг зависит
# от первого (D-WOR-01), сбой поиска (D-WOR-16), лимит шагов (D-WOR-17), старое письмо
# после нового (D-WOR-04), повтор (D-WOR-07), откат (D-WOR-06), неизвестный голос (D-WOR-14)
SCENARIOS_FILE := eval/scenarios_kt3.txt
# 90 кейсов dev без memory: длинные истории memory идут отдельной целью
NONMEMORY_IDS := eval/ids_dev_nonmemory.txt
# S1.2, S1 и B1 по умолчанию; make scenarios SYSTEM=rules гоняет одну систему
SCENARIO_SYSTEMS ?= hybrid agent llm_single
ifeq ($(origin SYSTEM),command line)
SCENARIO_SYSTEMS := $(SYSTEM)
endif
# КТ-4: выбранная по ADR-001 B1.1 в двух повторах test; B0 на правилах детерминирован, у него один повтор
TEST_REPEAT ?= 2
# Замер памяти Ollama раз в MEMORY_INTERVAL_S секунд, время в UTC
MEMORY_CSV ?= runs/ollama-memory.csv
MEMORY_INTERVAL_S ?= 30
# Судья другого семейства, чем Qwen системы: gemma3:4b с окном 32k (eval/judge/Modelfile), через
# OpenAI-совместимый эндпоинт локального Ollama. Запрос длиннее ~27k токенов судья не получает: context_too_large
JUDGE_MODEL ?= snab-judge-gemma3
JUDGE_URL ?= http://localhost:11434/v1
JUDGE_MAX_CHARS ?= 80000
RUN ?= runs/kt4-dev-llm_single
DEMO_PORT ?= 8765
BROWSER_PORT ?= 8766
PYODIDE_DIR ?=

.PHONY: venv lint test baseline eval dev memory scenarios noisy report full judge-model judge phoenix traces dashboard replay ollama-memory demo-live demo-browser test-js

# observability ставит Phoenix для make phoenix и make traces
venv:
	uv sync --group dev --group observability

lint:
	$(PYTHON) -m ruff check snab tests scripts
	$(PYTHON) -m ruff format --check snab tests scripts

test:
	$(PYTHON) -m pytest

baseline:
	$(PYTHON) -m snab.run --system rules --split dev --out $(OUT)/kt3-ref

eval:
	$(PYTHON) -m snab.run --system $(SYSTEM) --split $(SPLIT) --out $(OUT)/eval-$(SYSTEM)-$(SPLIT)

dev:
	$(PYTHON) -m snab.run --system $(SYSTEM) --split dev --ids $(NONMEMORY_IDS) --out $(OUT)/dev-$(SYSTEM)

memory:
	$(PYTHON) -m snab.run --system $(SYSTEM) --split dev --category memory --out $(OUT)/dev-$(SYSTEM)-memory

scenarios:
	for system in $(SCENARIO_SYSTEMS); do \
		$(PYTHON) -m snab.run --system $$system --split dev --ids $(SCENARIOS_FILE) --repeat $(REPEAT) \
			--out $(OUT)/scenarios-$$system || exit 1; \
	done

noisy:
	$(PYTHON) -m snab.run --system $(SYSTEM) --cases eval/dev_noisy.jsonl --out $(OUT)/noisy-$(SYSTEM)

# make report RUNS="runs/kt3-ref runs/eval-agent-dev"
report:
	$(PYTHON) -m snab.report $(RUNS) --out $(OUT)/REPORT.md

# FULL: те же команды, что дали сохраненные прогоны КТ-4 (argv в их meta.json), в том же порядке.
# Сохраненные прогоны писались с OUT=runs; по умолчанию новый прогон идет в runs/repro рядом с ними
full:
	$(PYTHON) -m snab.run --system rules --split test --i-know-this-is-heldout --out $(OUT)/kt4-test-rules
	$(PYTHON) -m snab.run --system rules --split dev --out $(OUT)/kt4-dev-rules
	$(PYTHON) -m snab.run --system llm_single --split test --i-know-this-is-heldout --repeat $(TEST_REPEAT) \
		--out $(OUT)/kt4-test-llm_single
	$(PYTHON) -m snab.run --system llm_single --split dev --out $(OUT)/kt4-dev-llm_single

judge-model:
	ollama create snab-judge-gemma3 -f eval/judge/Modelfile

# make judge RUN=runs/kt4-dev-llm_single GOLD=eval/dev.jsonl: дооценка проверок, которые ждут судью
judge:
	$(PYTHON) eval/score.py --gold $(GOLD) --predictions $(RUN)/predictions$(SUFFIX).jsonl \
		--output $(RUN)/eval-report-judge$(SUFFIX).json --model $(JUDGE_MODEL) --base-url $(JUDGE_URL) --max-judge-chars $(JUDGE_MAX_CHARS)

phoenix:
	PHOENIX_WORKING_DIR=runs/phoenix PHOENIX_TELEMETRY_ENABLED=false .venv/bin/phoenix serve

traces:
	$(PYTHON) -m snab.otel $(RUN)

# make dashboard RUNS="runs/kt4-test-llm_single runs/kt4-dev-llm_single runs/kt4-test-rules runs/kt4-dev-rules"
dashboard:
	$(PYTHON) -m snab.dashboard $(RUNS) --out $(OUT)/dashboard.html

# Код 4: все кейсы совпали, но параметры системы изменились после прогона (num_predict у прогонов КТ-4), это не провал реплея
replay:
	$(PYTHON) -m snab.replay $(RUN) || [ $$? -eq 4 ]

# Память Ollama во время прогона, до Ctrl+C: make ollama-memory MEMORY_CSV=runs/<прогон>-memory.csv
ollama-memory:
	sh scripts/ollama_memory.sh $(MEMORY_CSV) $(MEMORY_INTERVAL_S)

# Живой режим демо: страница demo/ и настоящая B1.1 на локальной Ollama; адрес печатает сервер после запуска
demo-live:
	$(PYTHON) -m snab.demo_server --port $(DEMO_PORT)

# Модель в браузере: код системы в demo/py/snab.zip и статика с COOP/COEP, как в Space
demo-browser:
	$(PYTHON) -m demo.build_browser
	$(PYTHON) scripts/serve_isolated.py --port $(BROWSER_PORT)

# JS-тесты демо; тест на настоящем Pyodide идет, если задан PYODIDE_DIR (папка npm-пакета pyodide 314.0.8)
test-js:
	PYODIDE_DIR=$(PYODIDE_DIR) node --test demo/browser/tests/
