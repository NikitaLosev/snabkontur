"""Дашборд SLI: эпизоды из трейса и лога, перцентили, доли, стоимость, память и CLI."""

import gzip
import json
import logging
from pathlib import Path

import pytest

from snab.cost import LOCAL_RUB_PER_HOUR
from snab.dashboard import NO_TOOL_CALLS, fmt_ms, latency_bins, main, mentioned_purchases, run_slis
from snab.logs import STEP_LOGGER, step_log
from snab.trace import Tracer

HOUR_MS = 3_600_000
CARD_A = {"title": "Двигатели", "supplier": "Север"}
CARD_B = {"title": "Кожухи", "supplier": "Север"}


def prompt(text: str, cards: dict) -> str:
    """Промпт вызова extract: системное сообщение и JSON с events и cards."""
    payload = {"events": [{"id": "e1", "text": text}], "cards": cards}
    return json.dumps([{"role": "system", "content": "..."}, {"role": "user", "content": json.dumps(payload)}])


def llm(
    text: str = "По P-1 цена 100 рублей.",
    cards: dict | None = None,
    omitted: list[str] | None = None,
    dropped: int = 0,
    latency_ms: float = 1000.0,
    tokens: tuple[int, int] = (100, 10),
    estimated: int = 120,
    ttft_ms: float | None = 100.0,
) -> dict:
    """Вызов модели с метаданными сборщика контекста."""
    cards = {"P-1": CARD_A} if cards is None else cards
    context = {
        "estimated_tokens": estimated,
        "cards_shown": list(cards),
        "cards_omitted": omitted or [],
        "quotes_dropped": dropped,
    }
    return {
        "kind": "llm",
        "name": "extract",
        "args": {"phase": "extract", "context": context},
        "latency_ms": latency_ms,
        "tokens_in": tokens[0],
        "tokens_out": tokens[1],
        "ttft_ms": ttft_ms,
        "prompt": prompt(text, cards),
    }


def tool(name: str, result: dict, error: str | None = None) -> dict:
    """Вызов инструмента с ToolResult."""
    return {"kind": "tool", "name": name, "args": {}, "result": result, "error": error}


FOUND = {"ok": True, "data": {"candidates": [{"purchase_id": "P-1"}]}, "error": None}
NOT_FOUND = {"ok": True, "data": {"candidates": []}, "error": None}
FRAGMENTS = {"ok": True, "data": {"fragments": [{"event_id": "e1"}]}, "error": None}
NO_FRAGMENTS = {"ok": True, "data": {"fragments": []}, "error": None}
AMBIGUOUS = {"ok": False, "data": None, "error": {"code": "ambiguous"}}


def add_episode(
    tracer: Tracer, point: str, name: str, latency_ms: float, stop_reason: str, children: list[dict]
) -> None:
    """Эпизод как в CaseReplay.call_system: корень при старте, дети, итог в корне и строкой episode_end."""
    tracer.point = point
    span = tracer.record("system", name)
    tracer.parent = span["step"]
    for child in children:
        tracer.record(**child)
    tracer.parent = None
    span.update(latency_ms=latency_ms, stop_reason=stop_reason)
    logging.getLogger(STEP_LOGGER).info("episode_end", extra={"fields": span})


def write_trace(run_dir: Path, records: list[dict]) -> None:
    """Записи -> trace.jsonl прогона."""
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    (run_dir / "trace.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_run(
    run_dir: Path, episodes: dict[str, list[tuple]], trace: bool = True, repeats: dict[int, dict] | None = None
) -> Path:
    """Кейсы с эпизодами по повторам -> папка прогона с trace.jsonl и log.jsonl; по умолчанию один повтор."""
    run_dir.mkdir(parents=True)
    records = []
    with step_log(run_dir / "log.jsonl"):
        for repeat, case_id, case_episodes in [
            (repeat, case_id, case_episodes)
            for repeat, by_case in (repeats or {1: episodes}).items()
            for case_id, case_episodes in by_case.items()
        ]:
            tracer = Tracer("run", case_id, repeat)
            for index, (name, latency_ms, stop_reason, children) in enumerate(case_episodes):
                add_episode(tracer, f"ep{index}", name, latency_ms, stop_reason, children)
            # Действие закупщика - запись стенда вне эпизодов
            tracer.point = "a1"
            tracer.record("crm", "approve")
            records += tracer.records
    if trace:
        write_trace(run_dir, records)
    return run_dir


def one_episode_slis(tmp_path: Path, children: list[dict], stop_reason: str = "done") -> dict:
    """Прогон из одного эпизода process_episode -> SLI."""
    return run_slis(write_run(tmp_path / "run", {"C1": [("process_episode", 10.0, stop_reason, children)]}))


@pytest.fixture
def episodes() -> dict[str, list[tuple]]:
    """Два кейса: пять эпизодов process_episode и один answer_query."""
    return {
        "C1": [
            (
                "process_episode",
                400.0,
                "done",
                [llm(), tool("find_purchase", FOUND), llm(latency_ms=HOUR_MS, tokens=(500, 10), estimated=600)],
            ),
            ("process_episode", 100.0, "clarify", [llm(tokens=(1000, 1000), estimated=900)]),
            ("process_episode", 300.0, "done", [llm(tokens=(300, 0), estimated=400)]),
            ("process_episode", 200.0, "tool_error", [tool("find_purchase", AMBIGUOUS, "ambiguous")]),
        ],
        "C2": [
            ("process_episode", 50.0, "done", [llm(cards={"P-1": CARD_A, "P-2": CARD_B}, omitted=["P-3"])]),
            ("answer_query", 7.0, "done", []),
        ],
    }


@pytest.fixture
def slis(tmp_path: Path, episodes: dict) -> dict:
    return run_slis(write_run(tmp_path / "run", episodes))


def test_latency_percentiles_split_by_root_kind(slis: dict) -> None:
    # Ближайший ранг на [50, 100, 200, 300, 400]: P50 - 3-й, P95 - 5-й
    process = slis["latency_ms"]["process_episode"]
    assert (process["n"], process["p50"], process["p95"]) == (5, 200.0, 400.0)
    assert slis["latency_ms"]["answer_query"]["p50"] == 7.0


def test_stop_reasons_give_escalation_and_failure_shares(slis: dict) -> None:
    stops = slis["stop_reasons"]
    assert stops["escalation"] == {"numerator": 1, "denominator": 6, "value": round(1 / 6, 4)}
    assert stops["failure"] == {"numerator": 1, "denominator": 6, "value": round(1 / 6, 4)}


def test_steps_count_children_plus_root_and_exclude_buyer_actions(slis: dict) -> None:
    # Шаги эпизодов: 4, 2, 2, 2, 2, 1; запись approve в эпизоды не входит
    steps = slis["steps"]
    assert steps["per_episode"]["max"] == 4
    assert steps["per_episode"]["mean"] == pytest.approx(13 / 6, abs=1e-4)
    assert sorted(slis["histograms"]["steps_per_episode"], key=lambda item: item["label"]) == [
        {"label": "1", "tick": "1", "count": 1},
        {"label": "2", "tick": "2", "count": 4},
        {"label": "3", "tick": "3", "count": 0},
        {"label": "4", "tick": "4", "count": 1},
    ]
    assert steps["per_case"]["max"] == 10
    assert steps["llm_calls_per_episode"]["max"] == 2


def test_cost_sums_llm_calls_per_episode_and_case(slis: dict) -> None:
    # Час работы модели стоит LOCAL_RUB_PER_HOUR; 2000 токенов по 0,5 руб. за тысячу - 1 рубль
    local, cloud = slis["cost_rub"]["local"], slis["cost_rub"]["cloud"]
    assert local["per_episode"]["max"] == pytest.approx(LOCAL_RUB_PER_HOUR * (1 + 1000 / HOUR_MS))
    assert cloud["per_episode"]["max"] == pytest.approx(1.0)
    assert cloud["per_case"]["n"] == 2
    assert cloud["total"] == pytest.approx((110 + 510 + 2000 + 300 + 110) / 1000 * 0.5, abs=1e-4)


def test_ttft_skips_llm_calls_without_first_token(tmp_path: Path) -> None:
    children = [llm(ttft_ms=300.0), llm(ttft_ms=100.0), llm(ttft_ms=200.0), llm(ttft_ms=None)]
    ttft = one_episode_slis(tmp_path, children)["ttft_ms"]
    # Ближайший ранг на [100, 200, 300]: P50 - 2-й, P95 - 3-й
    assert (ttft["n"], ttft["p50"], ttft["p95"]) == (3, 200.0, 300.0)


def test_ttft_reports_calls_without_first_token_before_deadline(tmp_path: Path) -> None:
    children = [
        llm(ttft_ms=100.0),
        {**llm(ttft_ms=None), "error": "timeout"},
        # Первый токен пришел, но ответ не уложился в дедлайн: TTFT есть
        {**llm(ttft_ms=900.0), "error": "timeout"},
        # Отклонен по окну до отправки: первого токена не ждали
        {**llm(ttft_ms=None), "error": "context_overflow"},
    ]
    slis = one_episode_slis(tmp_path, children)
    assert slis["ttft_no_first_token"] == {"numerator": 1, "denominator": 4, "value": 0.25}
    assert slis["ttft_ms"]["n"] == 2


def crm(name: str, error: str | None = None) -> dict:
    """Действие закупщика в CRM."""
    return {"kind": "crm", "name": name, "error": error}


def test_crm_errors_separate_approve_not_found(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    tracer = Tracer("run", "C1", 1)
    add_episode(tracer, "ep0", "process_episode", 10.0, "done", [])
    tracer.point = "a1"
    for action in [
        crm("approve"),
        crm("approve", "not_found"),
        crm("edit_then_approve", "not_found"),
        crm("approve", "conflict"),
        crm("manual_edit", "write_failed"),
        crm("undo", "not_found"),
    ]:
        tracer.record(**action)
    write_trace(run_dir, tracer.records)
    result = run_slis(run_dir)["crm"]
    assert result["errors"] == {"numerator": 2, "denominator": 6, "value": round(2 / 6, 4)}
    assert result["approve_not_found"] == {"numerator": 2, "denominator": 4, "value": 0.5}
    assert result["by_error"]["undo not_found"] == 1


def test_slis_by_repeat_and_combined(tmp_path: Path) -> None:
    repeats = {
        1: {"C1": [("process_episode", 100.0, "done", [llm(ttft_ms=100.0)])]},
        2: {"C1": [("process_episode", 900.0, "timeout", [{**llm(ttft_ms=None), "error": "timeout"}])]},
    }
    run_dir = write_run(tmp_path / "run", {}, repeats=repeats)
    slis = run_slis(run_dir)
    first, second = slis["by_repeat"]
    assert (first["repeat"], second["repeat"]) == (1, 2)
    assert first["latency_ms"]["process_episode"]["max"] == 100.0
    assert second["latency_ms"]["process_episode"]["max"] == 900.0
    assert second["ttft_no_first_token"]["value"] == 1.0
    assert slis["latency_ms"]["process_episode"]["n"] == 2
    assert slis["stop_reasons"]["failure"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    out = tmp_path / "dashboard.html"
    assert main([str(run_dir), "--out", str(out)]) == 0
    page = out.read_text(encoding="utf-8")
    assert "<h3>По повторам</h3>" in page
    assert "<th>повтор 2</th><th>все повторы</th>" in page


def test_single_repeat_has_no_repeat_table(tmp_path: Path) -> None:
    run_dir = write_run(tmp_path / "run", {"C1": [("process_episode", 1.0, "done", [])]})
    assert [item["repeat"] for item in run_slis(run_dir)["by_repeat"]] == [1]
    out = tmp_path / "dashboard.html"
    assert main([str(run_dir), "--out", str(out)]) == 0
    assert "<h3>По повторам</h3>" not in out.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["trace.jsonl", "log.jsonl"])
def test_gzipped_telemetry_gives_same_slis(tmp_path: Path, episodes: dict, name: str) -> None:
    run_dir = write_run(tmp_path / "run", episodes, trace=name == "trace.jsonl")
    expected = run_slis(run_dir)
    plain = run_dir / name
    plain.with_name(name + ".gz").write_bytes(gzip.compress(plain.read_bytes()))
    plain.unlink()
    slis = run_slis(run_dir)
    assert slis["source"] == name + ".gz"
    assert {**slis, "source": name} == expected


def test_tool_errors_share(slis: dict) -> None:
    assert slis["tool_errors"]["share"] == {"numerator": 1, "denominator": 2, "value": 0.5}


def test_tool_hit_needs_ok_and_found_items(tmp_path: Path) -> None:
    children = [
        tool("find_purchase", FOUND),
        tool("find_purchase", NOT_FOUND),
        tool("find_purchase", AMBIGUOUS, "ambiguous"),
        tool("read_evidence", FRAGMENTS),
        tool("read_evidence", NO_FRAGMENTS),
    ]
    hits = one_episode_slis(tmp_path, children)["memory"]["tool_hits"]
    assert hits["find_purchase"] == {"numerator": 1, "denominator": 3, "value": round(1 / 3, 4)}
    assert hits["read_evidence"] == {"numerator": 1, "denominator": 2, "value": 0.5}


@pytest.mark.parametrize(
    ("reason", "escalation", "failure"),
    [
        ("budget_exhausted", 0, 1),
        ("timeout", 0, 1),
        ("invalid_output", 0, 1),
        ("tool_error", 0, 1),
        ("clarify", 1, 0),
        ("done", 0, 0),
    ],
)
def test_stop_reason_kind(tmp_path: Path, reason: str, escalation: int, failure: int) -> None:
    stops = one_episode_slis(tmp_path, [], reason)["stop_reasons"]
    assert (stops["escalation"]["numerator"], stops["failure"]["numerator"]) == (escalation, failure)


def test_system_roots_besides_units_are_not_episodes(tmp_path: Path) -> None:
    tracer = Tracer("run", "C1", 1)
    add_episode(tracer, "ep0", "process_episode", 10.0, "done", [])
    # stop_reason у duplicate_source не пишется; здесь он есть, чтобы отсеять по имени, а не по нему
    tracer.point = "ep1"
    tracer.record("system", "duplicate_source", stop_reason="done", latency_ms=99.0)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_trace(run_dir, tracer.records)
    slis = run_slis(run_dir)
    assert slis["episodes"] == 1
    assert slis["latency_ms"]["process_episode"]["max"] == 10.0


def test_memory_trimming_and_input_growth(slis: dict) -> None:
    memory = slis["memory"]
    assert memory["trimming"] == {"numerator": 1, "denominator": 4, "value": 0.25}
    # Позиция 1: максимумы эпизодов C1 (500 и 600) и C2 (100 и 120)
    rows = [
        (row["position"], row["episodes"], row["tokens_in_mean"], row["estimated_tokens_mean"])
        for row in memory["input_by_position"]
    ]
    assert rows == [("1", 2, 300.0, 360.0), ("2", 1, 1000.0, 900.0), ("3", 1, 300.0, 400.0)]
    assert memory["estimated_tokens_max"] == 900


@pytest.mark.parametrize(
    ("omitted", "dropped", "trimmed"),
    [([], 0, 0), (["P-3"], 0, 1), ([], 2, 1)],
)
def test_trimming_counts_omitted_cards_or_dropped_quotes(
    tmp_path: Path, omitted: list[str], dropped: int, trimmed: int
) -> None:
    trimming = one_episode_slis(tmp_path, [llm(omitted=omitted, dropped=dropped)])["memory"]["trimming"]
    assert (trimming["numerator"], trimming["denominator"]) == (trimmed, 1)


def test_irrelevant_context_counts_only_chunks_with_reference(tmp_path: Path) -> None:
    both = {"P-1": CARD_A, "P-2": CARD_B}
    children = [
        llm("По P-1 цена.", both),  # P-2 не упомянута
        llm("По P-1 цена, кожухи позже.", both),  # P-2 упомянута словом карточки
        llm("Двигатели привезут завтра.", both),  # ссылка только по слову P-1, P-2 лишняя
        llm("Привезут завтра.", {"P-1": CARD_A}),  # ссылки нет
    ]
    memory = one_episode_slis(tmp_path, children)["memory"]
    assert memory["irrelevant_context"] == {"numerator": 2, "denominator": 3, "value": round(2 / 3, 4)}
    assert memory["no_reference"] == {"numerator": 1, "denominator": 4, "value": 0.25}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("По P-1 цена 100 рублей.", {"P-1"}),
        ("Кожухи привезут 5 декабря.", {"P-2"}),  # без номера по названию
        ("Северу передали двигатели.", {"P-1", "P-2"}),  # поставщик общий
        ("По P-1 Север подтвердил.", {"P-1", "P-2"}),  # поставщик в relevance и при номере
        ("По P-1 цена, а кожух отложили.", {"P-1", "P-2"}),  # номер и словоформа названия
        ("По P-7 цена.", {"P-7"}),  # номер без карточки - тоже ссылка на закупку
        ("Привезут завтра.", set()),
    ],
)
def test_mentioned_purchases(text: str, expected: set[str]) -> None:
    assert mentioned_purchases(text, {"P-1": CARD_A, "P-2": CARD_B}) == expected


def test_old_trace_without_span_ids_gives_same_slis(tmp_path: Path, episodes: dict) -> None:
    run_dir = write_run(tmp_path / "run", episodes)
    trace = run_dir / "trace.jsonl"
    old = []
    for line in trace.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        for key in ("trace_id", "span_id", "parent_span_id"):
            del record[key]
        old.append(json.dumps(record, ensure_ascii=False))
    expected = run_slis(run_dir)
    trace.write_text("\n".join(old) + "\n", encoding="utf-8")
    assert run_slis(run_dir) == expected


def test_log_without_trace_skips_unfinished_episode_and_memory(tmp_path: Path, episodes: dict) -> None:
    run_dir = write_run(tmp_path / "run", episodes, trace=False)
    with step_log(run_dir / "log.jsonl"):
        Tracer("run", "C3", 1).record("system", "process_episode")
    slis = run_slis(run_dir)
    assert slis["source"] == "log.jsonl"
    assert slis["latency_ms"]["process_episode"]["p95"] == 400.0
    assert slis["episodes"] == 6
    assert slis["tool_errors"]["share"]["value"] == 0.5
    # В логе нет args, result и промптов: метрики памяти без знаменателя
    assert slis["memory"]["trimming"]["value"] is None
    assert slis["memory"]["irrelevant_context"]["value"] is None
    assert slis["memory"]["tool_hits"]["find_purchase"]["value"] is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [(999.5, "999.50 мс"), (999.996, "1.0 с"), (5000, "5 с"), (1250, "1.2 с")],
)
def test_fmt_ms_switches_to_seconds_after_rounding(value: float, expected: str) -> None:
    assert fmt_ms(value) == expected


def test_latency_bins_put_edges_into_upper_bin() -> None:
    counts = [item["count"] for item in latency_bins([0.5, 1, 999, 1000, 60_000, 90_000])]
    assert counts == [1, 1, 0, 1, 1, 0, 0, 0, 2]


def test_cli_writes_json_and_static_html(tmp_path: Path) -> None:
    run_dir = write_run(tmp_path / "rules", {"C1": [("process_episode", 1.0, "done", [])]})
    out = tmp_path / "out" / "dashboard.html"
    assert main([str(run_dir), "--out", str(out)]) == 0
    dashboard = json.loads((out.parent / "dashboard.json").read_text(encoding="utf-8"))
    assert dashboard["runs"][0]["tool_errors"]["share"]["value"] is None
    page = out.read_text(encoding="utf-8")
    assert NO_TOOL_CALLS in page
    assert "<script" not in page


def test_cli_rejects_folder_without_telemetry(tmp_path: Path) -> None:
    assert main([str(tmp_path), "--out", str(tmp_path / "dashboard.html")]) == 2
