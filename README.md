# СнабКонтур

Проект по курсу ["Инженерия LLM-систем"](https://wiki.cs.hse.ru/%D0%98%D0%BD%D0%B6%D0%B5%D0%BD%D0%B5%D1%80%D0%B8%D1%8F_LLM-%D1%81%D0%B8%D1%81%D1%82%D0%B5%D0%BC)

Тема: "СнабКонтур" - система формирования и актуализации досье закупок из переписок, документов и встреч

Локальный агент разбирает записи встреч, переписку и документы и предлагает изменения карточек закупок в CRM: цены, сроки, количества и задачи. Каждая правка показана как дифф с прежним значением, новым и цитатой из источника

Закупщик, который ведет закупку, проверяет и подтверждает дифф. После этого код записывает изменения в CRM. Такая проверка нужна, поскольку ошибка модели в цене или сроке может стоить денег. Повторная обработка не создает дублей, изменения можно откатить. Каждое утро по сохраненным карточкам и задачам собирается сводка сроков и поставок

## Команда

- Ефимов Павел Дмитриевич, 249
- Лосев Никита Эдуардович, 245
- Фадеев Павел Викторович, 243

## Для команды: как запустить и где что лежит

К защите 21.12.2026: все материалы в [`defense/`](defense/README.md) - колода pptx и PDF, вопросы и ответы, план по дням и шаги демо. КТ-4 на ревью в [PR #5](https://github.com/NikitaLosev/snabkontur/pull/5)

```bash
make venv                                     # .venv по uv.lock, вместе с Phoenix
ollama pull qwen3:4b-instruct-2507-q4_K_M     # модель системы, Ollama на localhost:11434
make test                                     # тесты без Ollama

# один кейс: файл с ID, папка --out должна быть пустой или не существовать
printf 'D-WOR-01\n' > /tmp/ids.txt
.venv/bin/python -m snab.run --system llm_single --split dev --ids /tmp/ids.txt --out runs/repro/one-case

make phoenix                                  # Phoenix на http://localhost:6006
make traces RUN=runs/kt4-dev-llm_single       # отправить прогон в Phoenix, в другом терминале
make dashboard RUNS="runs/kt4-test-llm_single runs/kt4-dev-llm_single"  # -> runs/repro/dashboard.html
make replay RUN=runs/kt4-dev-llm_single       # реплей без Ollama, код 4 - не провал
```

- Design doc - [`design-doc/README.md`](design-doc/README.md), план защиты и демо - [`design-doc/defense.md`](design-doc/defense.md)
- ADR - [`adr/`](adr/)
- Полный прогон КТ-4 - `runs/kt4-test-llm_single`, `runs/kt4-test-rules`, `runs/kt4-dev-llm_single`, `runs/kt4-dev-rules`; чистый замер на test - повтор 1 (`*-r1`)
- Дашборд SLI - [`runs/kt4-dashboard/dashboard.html`](runs/kt4-dashboard/dashboard.html), разборы провалов - [`runs/kt4-failures`](runs/kt4-failures)
- Страница демо прогона: [HF Space](https://nikitalosev-snabkontur-demo.static.hf.space/) (страница Space: https://huggingface.co/spaces/NikitaLosev/snabkontur-demo), исходники в [`demo/`](demo/README.md), локально `open demo/index.html`, с настоящей B1.1 на Ollama `make demo-live`

## Где что лежит

- [`design-doc/README.md`](design-doc/README.md) - дизайн-документ: контракт, бюджеты, схема, память, eval, измерения, наблюдаемость, риски
- [`design-doc/defense.md`](design-doc/defense.md) - план защиты: демо, три минуты про продукт, ответы на вероятные вопросы
- [`adr/`](adr/) - записанные архитектурные решения: [ADR-001](adr/001-search-or-fixed-pipeline.md) о поиске по CRM, [ADR-002](adr/002-tracing-phoenix-otel.md) о трейсинге
- [`eval/`](eval/README.md) - наборы и методика оценки, [`eval/SCORING.md`](eval/SCORING.md) - как запускать оценщик, [`eval/judge/`](eval/judge) - Modelfile судьи
- [`snab/`](snab/) - харнесс: раннер, mock-CRM, инструменты, системы, отчет, страница хронометража; с КТ-4 еще трейсинг в Phoenix (`otel.py`), дашборд SLI (`dashboard.py`), структурированные логи (`logs.py`), реплей без модели (`replay.py`)
- [`runs/`](runs/) - сохраненные прогоны, список ниже
- [`TODO.md`](TODO.md) - задачи и контрольные точки

## Как запустить

Нужны Python 3.12 или новее и [uv](https://docs.astral.sh/uv/). Для LLM-систем нужен [Ollama](https://ollama.com) на `localhost:11434` с моделью:

```bash
make venv                             # uv sync --group dev --group observability: .venv по uv.lock, с Phoenix
ollama pull qwen3:4b-instruct-2507-q4_K_M
make test                             # тесты без Ollama
```

Системы лестницы из раздела 8 design doc:

| `--system` | Ступень | Что делает |
|---|---|---|
| `rules` | B0 | Регулярные выражения, без модели |
| `llm_single` | B1, B1.1 | Одно извлечение моделью на кусок, без инструментов. Текущий код - B1.1, выбранная по ADR-001; B1 снята на теге `kt3-s1` |
| `agent` | S1, S1.1 | То же извлечение, поиск закупки и прежних условий решает модель, не больше 2 вызовов инструментов на кусок |
| `hybrid` | S1.2 | Поиск, привязку и прежние условия решает код, модель получает кандидатов фактов от правил B0 |

Прогоны и отчеты:

```bash
make lint                             # ruff check и ruff format --check
make baseline                         # B0 по всему dev -> runs/repro/kt3-ref, сверка с runs/kt3-ref
make dev SYSTEM=llm_single            # 90 кейсов dev без memory -> runs/repro/dev-llm_single
make memory SYSTEM=hybrid             # 10 историй memory -> runs/repro/dev-hybrid-memory
make scenarios REPEAT=3               # 7 сценариев КТ-3 для hybrid, agent и llm_single по 3 повтора
make noisy SYSTEM=hybrid              # 15 шумных вариантов кейсов dev
make full                             # КТ-4: B0 и B1.1 на test в 2 повторах и на всем dev -> runs/repro/kt4-*
make report RUNS="runs/kt4-test-rules runs/kt4-test-llm_single"  # runs/repro/REPORT.md: срезы, 95% ДИ, разница пар
python -m snab.run --system rules --split dev --category workflow --out runs/rules-workflow
```

Наблюдаемость КТ-4 (раздел 9 design doc):

Phoenix ставится в `.venv` группой `observability` вместе с `make venv`; без make это `uv sync --group dev --group observability`

```bash
make phoenix                                  # Phoenix на http://localhost:6006, данные в runs/phoenix
make traces RUN=runs/kt4-dev-llm_single       # спаны прогона в Phoenix, отдельной командой после прогона
make dashboard RUNS="runs/kt4-dev-llm_single runs/kt4-test-llm_single"  # runs/repro/dashboard.html и dashboard.json
make replay RUN=runs/kt4-dev-llm_single       # реплей прогона без Ollama по записанным ответам
.venv/bin/python scripts/selfcheck.py runs/kt4-test-llm_single runs/kt4-dev-llm_single      # самопроверка, раздел 9
.venv/bin/python scripts/attack_metrics.py runs/kt4-test-llm_single runs/kt4-test-rules     # метрики атак, раздел 10.3
```

Судья для проверок, которые оценщик без модели оставляет незавершенными: модель другого семейства, чем Qwen системы, через тот же Ollama

```bash
make judge-model                              # собрать snab-judge-gemma3 из eval/judge/Modelfile
make judge RUN=runs/kt4-test-llm_single GOLD=eval/test.jsonl SUFFIX=-r1  # -> eval-report-judge-r1.json
```

Оценщик читает только несжатые предсказания: с чистого клона сначала `gunzip -k runs/kt4-test-llm_single/predictions-r1.jsonl.gz`

Судья и LLM-прогоны делят одну видеокарту: если запустить их одновременно, часть кусков упадет по таймауту 90 с (design doc, раздел 8.1). Test без флага `--i-know-this-is-heldout` не запускается

Хронометраж человека: `python -m snab.timing --predictions runs/kt3-ref/predictions.jsonl` открывает локальную страницу с 6 кейсами dev. Сводку замеров КТ-3 пересчитывает `python -m snab.timing --summary --out-dir runs/kt3-ref/timing`

## Прогоны

В папке прогона: `predictions.jsonl` в формате набора, `trace.jsonl` с шагами, `log.jsonl` со структурированными логами, `meta.json` с версиями, хэшами кода и промптов, `summary.json` со временем, вызовами и стоимостью, `eval-report.json` от `eval/score.py --judge off`. Кейс, до инъекции сбоя которого система не дошла, отмечен в отчете как `unsupported`. Папка `--out` должна быть пустой, поэтому цели make пишут в `runs/repro/` (меняется через `OUT=...`), а сохраненные прогоны лежат в `runs/` рядом для сверки

| Что | Где | Что в git |
|---|---|---|
| Эталонный прогон B0 и замеры хронометража | [`runs/kt3-ref`](runs/kt3-ref) | целиком |
| Прогоны КТ-3 | `runs/dev-*`, `runs/scenarios-*`, `runs/noisy-*` | `meta.json`, `summary.json`, `eval-report*.json` |
| Полный прогон КТ-4: B0 и B1.1 на test в 2 повторах и на всем dev | `runs/kt4-test-rules`, `runs/kt4-test-llm_single`, `runs/kt4-dev-rules`, `runs/kt4-dev-llm_single` | еще `log.jsonl`, `trace.jsonl.gz`, `predictions*.jsonl.gz`; реплей, дашборд и экспорт в Phoenix читают `.gz` сами |
| Дашборд SLI КТ-4 | [`runs/kt4-dashboard`](runs/kt4-dashboard): `dashboard.html` и `dashboard.json` | целиком |
| Выдержки трейсов к трем разборам провалов | [`runs/kt4-failures`](runs/kt4-failures) | целиком |
| Память Ollama во время прогонов КТ-4 | `runs/kt4-ollama-memory.csv` (снят вручную раз в 30 с, время московское); для новых замеров есть [`scripts/ollama_memory.sh`](scripts/ollama_memory.sh) | целиком |
