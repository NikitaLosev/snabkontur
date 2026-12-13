"""Экспорт трейса в OpenTelemetry: идентификаторы, иерархия, время и атрибуты спанов без сервера."""

import gzip
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from snab.logs import span_id_for, trace_id_for
from snab.otel import PromptTemplates, SpanSpec, build_specs, export_run

RUN_ID = "20261201T000000Z_agent_dev"
T0 = "2026-12-01T10:00:00.000+00:00"
T0_NS = int(datetime(2026, 12, 1, 10, tzinfo=UTC).timestamp()) * 1_000_000_000
MS = 1_000_000
PROMPT = [
    {"role": "system", "content": "извлеки изменения"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "find_purchase", "arguments": {"q": 1}}}],
    },
    {"role": "tool", "tool_name": "find_purchase", "content": "{}"},
    {"role": "user", "content": "теперь найди закупку"},
]
EXTRACT_SHA = "1111aaaa" + "0" * 56
TOOLS_SHA = "2222bbbb" + "0" * 56
META = {
    "prompts": {"extract": "извлеки изменения", "tools": "найди закупку", "retry": "исправь JSON"},
    "prompt_hashes": {"extract": EXTRACT_SHA, "tools": TOOLS_SHA, "retry": "3333cccc" + "0" * 56},
}
TEMPLATES = PromptTemplates(META["prompts"], META["prompt_hashes"])
CONTEXT = {"estimated_tokens": 900, "cards_shown": ["P-1"], "cards_omitted": ["P-2"], "quotes_dropped": 1}


def make_record(step: int, parent_step: int | None, ts: str, kind: str, name: str, **fields: object) -> dict:
    """Запись trace.jsonl старого формата: без trace_id и span_id."""
    record = {
        "run_id": RUN_ID,
        "case_id": "C1",
        "repeat": 1,
        "episode": "ingest",
        "step": step,
        "parent_step": parent_step,
        "ts": ts,
        "kind": kind,
        "name": name,
        "args": {},
        "result": None,
        "error": None,
        "idempotency_key": None,
        "tokens_in": 0,
        "tokens_out": 0,
        "latency_ms": 0.0,
        "stop_reason": None,
        "model": None,
        "prompt_hash": None,
        "prompt": None,
        "output": None,
        "ttft_ms": None,
    }
    return record | fields


def episode_records() -> list[dict]:
    """Эпизод агента: поиск, инструмент, извлечение, слияние; затем подтверждение закупщика.

    Как в раннере: llm и merge записаны после возврата системы (ts - конец эпизода),
    инструмент - по своему завершению, шаг системы - в начале эпизода.
    """
    end = "2026-12-01T10:00:01.000+00:00"
    return [
        make_record(1, None, T0, "system", "process_episode", latency_ms=1000.0, stop_reason="done", result={"n": 1}),
        make_record(2, 1, "2026-12-01T10:00:00.300+00:00", "tool", "read_purchase", latency_ms=100.0,
                    args={"purchase_id": "P-1"}, result={"ok": True}),
        make_record(3, 1, end, "llm", "search", latency_ms=200.0, tokens_in=100, tokens_out=20, model="qwen",
                    prompt_hash="abc", prompt=json.dumps(PROMPT), output='[{"name": "read_purchase"}]',
                    args={"phase": "search", "context": CONTEXT, "prompt_tokens": 950}, ttft_ms=50.0),
        make_record(4, 1, end, "llm", "extract", latency_ms=500.0, prompt=json.dumps(PROMPT[:1]), output="{}"),
        make_record(5, 1, end, "system", "merge"),
        make_record(6, None, "2026-12-01T10:00:02.000+00:00", "crm", "approve", episode="a1", latency_ms=2.0,
                    idempotency_key="c1", args={"proposal_ids": ["p1"]}, result={"status": "applied"},
                    error="conflict"),
    ]  # fmt: skip


@pytest.fixture
def specs() -> dict[str, SpanSpec]:
    return {spec.name: spec for spec in build_specs(episode_records(), TEMPLATES)}


def test_ids_derived_for_old_runs(specs: dict) -> None:
    trace_id = trace_id_for(RUN_ID, "C1", 1, "ingest")
    assert specs["system.process_episode"].trace_id == trace_id
    assert specs["system.process_episode"].span_id == span_id_for(trace_id, 1)
    assert specs["system.process_episode"].parent_span_id is None
    assert {specs[name].parent_span_id for name in ("tool.read_purchase", "llm.search", "system.merge")} == {
        span_id_for(trace_id, 1)
    }
    # Действие закупщика - отдельный трейс со своим корнем
    assert specs["crm.approve"].trace_id == trace_id_for(RUN_ID, "C1", 1, "a1")
    assert specs["crm.approve"].parent_span_id is None


def test_explicit_ids_kept() -> None:
    record = make_record(1, None, T0, "system", "process_episode")
    record |= {"trace_id": "1" * 32, "span_id": "2" * 16, "parent_span_id": None}
    [spec] = build_specs([record])
    assert (spec.trace_id, spec.span_id) == ("1" * 32, "2" * 16)


@pytest.mark.parametrize(
    ("name", "start_ms", "end_ms"),
    [
        ("system.process_episode", 0, 1000),
        ("tool.read_purchase", 200, 300),
        # шаги из trace_steps раскладываются подряд от начала эпизода
        ("llm.search", 0, 200),
        ("llm.extract", 200, 700),
        ("system.merge", 700, 700),
        ("crm.approve", 1998, 2000),
    ],
)
def test_span_times(specs: dict, name: str, start_ms: int, end_ms: int) -> None:
    assert (specs[name].start_ns, specs[name].end_ns) == (T0_NS + start_ms * MS, T0_NS + end_ms * MS)


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("system.process_episode", "CHAIN"),
        ("llm.search", "LLM"),
        ("tool.read_purchase", "TOOL"),
        ("crm.approve", "TOOL"),
    ],
)
def test_span_kind(specs: dict, name: str, kind: str) -> None:
    assert specs[name].attributes["openinference.span.kind"] == kind


def test_llm_attributes(specs: dict) -> None:
    attributes = specs["llm.search"].attributes
    assert attributes["input.value"] == json.dumps(PROMPT)
    assert attributes["output.value"] == '[{"name": "read_purchase"}]'
    assert attributes["llm.model_name"] == "qwen"
    assert attributes["llm.token_count.prompt"] == 100
    assert attributes["llm.token_count.completion"] == 20
    assert attributes["llm.token_count.total"] == 120
    assert attributes["snab.prompt_sha256"] == "abc"
    assert attributes["llm.input_messages.0.message.role"] == "system"
    assert attributes["llm.input_messages.1.message.tool_calls.0.tool_call.function.name"] == "find_purchase"
    assert attributes["llm.input_messages.2.message.name"] == "find_purchase"
    assert attributes["llm.output_messages.0.message.content"] == '[{"name": "read_purchase"}]'
    assert attributes["snab.prompt_tokens"] == 950
    assert attributes["snab.ttft_ms"] == 50.0
    # 120 токенов по 0,50 руб. за тысячу; 0,2 с ноутбука по ~17,4 руб. в час (раздел 3)
    assert attributes["snab.cost.cloud_rub"] == pytest.approx(0.06)
    hourly = 100_000 / 36 / 164.3 + 0.0495 * 8.90
    assert attributes["snab.cost.local_rub"] == pytest.approx(0.2 / 3600 * hourly)
    assert json.loads(attributes["snab.state.read"]) == {
        "cards_shown": ["P-1"],
        "cards_omitted": ["P-2"],
        "quotes_dropped": 1,
    }


@pytest.mark.parametrize(
    ("output", "mime"),
    [
        # вызовы инструментов llm_step пишет JSON-списком
        ('[{"function": {"name": "find_purchase", "arguments": {}}}]', "application/json"),
        ('{"answer": "5 дней"}', "application/json"),
        ("Срок поставки 5 дней", "text/plain"),
    ],
)
def test_llm_output_mime(output: str, mime: str) -> None:
    record = make_record(1, None, T0, "llm", "answer", prompt=json.dumps(PROMPT[:1]), output=output)
    [spec] = build_specs([record])
    assert spec.attributes["output.mime_type"] == mime


def test_llm_without_output_has_no_mime() -> None:
    record = make_record(1, None, T0, "llm", "extract", prompt=json.dumps(PROMPT[:1]), error="timeout")
    [spec] = build_specs([record])
    assert "output.value" not in spec.attributes
    assert "output.mime_type" not in spec.attributes


@pytest.mark.parametrize(
    ("key", "value"),
    [("snab.run_id", RUN_ID), ("snab.case_id", "C1"), ("snab.repeat", 1), ("snab.episode", "ingest")],
)
def test_run_coordinates_exported(specs: dict, key: str, value: object) -> None:
    assert specs["tool.read_purchase"].attributes[key] == value


def test_error_exported(specs: dict) -> None:
    assert specs["crm.approve"].attributes["snab.error"] == "conflict"


@pytest.mark.parametrize("name", ["read_purchase", "read_evidence"])
def test_purchase_reads_mark_state_read(name: str) -> None:
    record = make_record(1, None, T0, "tool", name, args={"purchase_id": "P-7", "period": None})
    [spec] = build_specs([record])
    assert spec.attributes["snab.state.read"] == "P-7"


def test_find_purchase_reads_no_card() -> None:
    [spec] = build_specs([make_record(1, None, T0, "tool", "find_purchase", args={"query": "P-7"})])
    assert "snab.state.read" not in spec.attributes


def new_format(records: list[dict]) -> list[dict]:
    """Записи старого формата -> новый: идентификаторы записаны раннером."""
    return [{**record, "trace_id": "1" * 32, "span_id": f"{record['step']:016x}",
             "parent_span_id": None if record["parent_step"] is None else f"{record['parent_step']:016x}"}
            for record in records]  # fmt: skip


@pytest.mark.parametrize(
    ("step", "ts", "latency_ms", "start_ms"),
    [
        (2, "2026-12-01T10:00:00.300+00:00", 100.0, 300),
        # llm пишет начало вызова, а не конец эпизода
        (3, "2026-12-01T10:00:00.500+00:00", 200.0, 500),
        # ts обрезан до миллисекунды: шаг, вылезший за конец родителя, сдвигается внутрь
        (4, "2026-12-01T10:00:01.000+00:00", 0.5, 999.5),
    ],
)
def test_new_format_starts_at_ts(step: int, ts: str, latency_ms: float, start_ms: float) -> None:
    records = [
        make_record(1, None, T0, "system", "process_episode", latency_ms=1000.0),
        make_record(step, 1, ts, "llm", "extract", latency_ms=latency_ms, prompt=json.dumps(PROMPT[:1])),
    ]
    root, child = build_specs(new_format(records))
    assert (root.start_ns, root.end_ns) == (T0_NS, T0_NS + 1000 * MS)
    start = T0_NS + round(start_ms * MS)
    assert (child.start_ns, child.end_ns) == (start, start + round(latency_ms * MS))


@pytest.mark.parametrize(
    ("name", "version", "used"),
    [
        # Фаза search идет по tools.md, в сообщениях еще системная инструкция extract
        ("llm.search", "2222bbbb", "extract=1111aaaa,tools=2222bbbb"),
        ("llm.extract", "1111aaaa", "extract=1111aaaa"),
    ],
)
def test_prompt_template_version_from_meta(specs: dict, name: str, version: str, used: str) -> None:
    attributes = specs[name].attributes
    assert attributes["llm.prompt_template.version"] == version
    assert attributes["snab.prompt_templates"] == used


def test_prompt_template_version_absent_without_meta() -> None:
    specs = {spec.name: spec for spec in build_specs(episode_records())}
    assert "llm.prompt_template.version" not in specs["llm.search"].attributes
    assert specs["llm.search"].attributes["snab.prompt_sha256"] == "abc"


def test_tool_and_crm_state(specs: dict) -> None:
    assert specs["tool.read_purchase"].attributes["snab.state.read"] == "P-1"
    assert json.loads(specs["tool.read_purchase"].attributes["output.value"]) == {"ok": True}
    write = json.loads(specs["crm.approve"].attributes["snab.state.write"])
    assert write == {"name": "approve", "idempotency_key": "c1", "result": {"status": "applied"}}


def test_empty_fields_not_exported(specs: dict) -> None:
    attributes = specs["system.merge"].attributes
    assert "snab.error" not in attributes
    assert "snab.stop_reason" not in attributes
    assert specs["system.process_episode"].attributes["snab.stop_reason"] == "done"


@pytest.mark.parametrize("compressed", [False, True])
def test_export_run_sends_spans(tmp_path: Path, compressed: bool) -> None:
    text = "\n".join(json.dumps(record, ensure_ascii=False) for record in episode_records()) + "\n"
    if compressed:
        (tmp_path / "trace.jsonl.gz").write_bytes(gzip.compress(text.encode("utf-8")))
    else:
        (tmp_path / "trace.jsonl").write_text(text, encoding="utf-8")
    (tmp_path / "meta.json").write_text(json.dumps(META, ensure_ascii=False), encoding="utf-8")
    exporter = InMemorySpanExporter()

    assert export_run(tmp_path, exporter, "kt4") == 6

    spans = {span.name: span for span in exporter.get_finished_spans()}
    trace_id = trace_id_for(RUN_ID, "C1", 1, "ingest")
    search = spans["llm.search"]
    assert search.context.trace_id == int(trace_id, 16)
    assert search.parent.span_id == int(span_id_for(trace_id, 1), 16)
    assert spans["system.process_episode"].parent is None
    assert search.start_time == T0_NS
    assert search.attributes["llm.prompt_template.version"] == "2222bbbb"
    assert spans["crm.approve"].status.status_code is StatusCode.ERROR
    assert spans["crm.approve"].status.description == "conflict"
    assert search.status.status_code is StatusCode.UNSET
    assert search.resource.attributes["openinference.project.name"] == "kt4"
    assert search.resource.attributes["service.name"] == "snabkontur"
