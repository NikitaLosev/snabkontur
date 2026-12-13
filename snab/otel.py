"""Экспорт трейса прогона в Phoenix: python -m snab.otel runs/<run> [--endpoint URL] [--project NAME].

Каждая запись trace.jsonl становится спаном OpenTelemetry с атрибутами OpenInference: кусок,
вопрос или действие закупщика - один трейс, шаги системы, вызовы модели и инструментов -
дочерние спаны корня. Идентификаторы берутся из записи, а у старых прогонов без них
считаются теми же trace_id_for и span_id_for, что и в логах: по trace_id из лога шаг
находится в Phoenix.

Phoenix поднимается локально, данные лежат в runs/phoenix:
    PHOENIX_WORKING_DIR=runs/phoenix .venv/bin/phoenix serve
интерфейс и прием OTLP/HTTP - http://localhost:6006.

Время спана. В новом формате (у записи есть trace_id) ts - начало шага: корня системы,
шагов из trace_steps (TraceStep.ts ставится при создании, у вызова модели - в начале
вызова) и инструментов; операции CRM пишутся в момент выполнения, их длительность близка
к нулю. Спан идет от ts на latency_ms; ts обрезан до миллисекунды, поэтому дочерний спан
сдвигается внутрь окна родителя, если вылез за него на эту погрешность.

У старых прогонов без trace_id время восстанавливается по тому, когда раннер пишет запись.
Шаг системы (process_episode, answer_query) пишется в начале эпизода, latency_ms - его
длительность. Инструменты и операции CRM пишутся по завершении: начало - ts минус
latency_ms. Вызовы модели и собственные шаги системы (merge, code_answer) приходят в
trace_steps ответа и пишутся уже после возврата системы, их ts - конец эпизода. Система
делает их последовательно, поэтому они раскладываются подряд от начала эпизода в порядке шагов.

Версия промпта. llm.prompt_template.version - первые 8 hex sha256 файла промпта из
snab/prompts, по которому идет фаза вызова (extract, answer, у search - tools), из
prompt_hashes в meta.json прогона: по ней вызовы группируются по версии шаблона.
snab.prompt_templates перечисляет все шаблоны, чьи тексты вошли в сообщения вызова (hybrid у
S1.2, final после поиска, retry при повторе), snab.prompt_sha256 - sha256 всего промпта вызова.
trace.jsonl читается и из сжатого trace.jsonl.gz.

snab.state.read у вызова модели - карточки урезанного входа: поиск, извлечение и ответ
получают этот вход в промпте целиком, поэтому статистика верна для каждой фазы.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from openinference.semconv.resource import ResourceAttributes
from openinference.semconv.trace import (
    MessageAttributes,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolCallAttributes,
)
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import SpanContext, Status, StatusCode, TraceFlags

from snab.cost import cloud_cost_rub, local_cost_rub
from snab.jsonl import read_jsonl
from snab.logs import with_ids

DEFAULT_ENDPOINT = "http://localhost:6006/v1/traces"
DEFAULT_PROJECT = "snabkontur"
SERVICE = "snabkontur"
SCOPE = InstrumentationScope("snab.otel")
# Пачка с промптами агента - несколько мегабайт: такой запрос Phoenix принимает за раз
EXPORT_BATCH = 100
EXPORT_TIMEOUT_S = 30
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
NS_PER_MS = 1_000_000
# Шаги, которые система возвращает в trace_steps, а раннер пишет после ее возврата
INTERNAL_KINDS = ("llm", "system")
# Запись CRM - внешняя операция с аргументами и результатом, как вызов инструмента
SPAN_KINDS = {
    "system": OpenInferenceSpanKindValues.CHAIN.value,
    "llm": OpenInferenceSpanKindValues.LLM.value,
    "tool": OpenInferenceSpanKindValues.TOOL.value,
    "crm": OpenInferenceSpanKindValues.TOOL.value,
}
JSON_MIME = OpenInferenceMimeTypeValues.JSON.value
TEXT_MIME = OpenInferenceMimeTypeValues.TEXT.value
CONTEXT_STATS = ("cards_shown", "cards_omitted", "quotes_dropped")
PURCHASE_READS = ("read_purchase", "read_evidence")
# Фаза вызова модели -> файл промпта в snab/prompts, по которому она идет
PHASE_TEMPLATES = {"extract": "extract", "answer": "answer", "search": "tools"}
TEMPLATE_VERSION_HEX = 8
TRACE_FILE = "trace.jsonl"
META_FILE = "meta.json"


@dataclass(frozen=True)
class PromptTemplates:
    """Тексты и sha256 промптов прогона из meta.json по имени файла."""

    texts: dict[str, str]
    hashes: dict[str, str]


@dataclass(frozen=True)
class SpanSpec:
    """Спан без привязки к SDK: идентификаторы hex, время в наносекундах от эпохи."""

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    start_ns: int
    end_ns: int
    attributes: dict
    error: str | None


def read_templates(run_dir: Path) -> PromptTemplates:
    """meta.json прогона -> его промпты; у прогона без модели и без meta.json их нет."""
    meta_path = run_dir / META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return PromptTemplates(meta.get("prompts", {}), meta.get("prompt_hashes", {}))


def template_version(name: str, templates: PromptTemplates) -> str | None:
    """Имя файла промпта -> короткая версия шаблона: первые 8 hex его sha256."""
    digest = templates.hashes.get(name)
    return None if digest is None else digest[:TEMPLATE_VERSION_HEX]


def used_templates(messages: list[dict], templates: PromptTemplates) -> str | None:
    """Сообщения вызова -> "имя=версия" шаблонов, чьи тексты в них вошли, через запятую."""
    contents = [message["content"] or "" for message in messages]
    used = [
        f"{name}={template_version(name, templates)}"
        for name, text in templates.texts.items()
        if any(text in content for content in contents)
    ]
    return ",".join(used) or None


def ts_ns(ts: str) -> int:
    """ISO-время записи -> наносекунды от эпохи без потери точности float."""
    return (datetime.fromisoformat(ts) - EPOCH) // timedelta(microseconds=1) * 1000


def start_at_ts(records: list[dict]) -> dict[str, tuple[int, int]]:
    """Записи нового формата -> span_id: (начало, конец) в наносекундах; ts - начало шага."""
    windows = {}
    for record in records:
        start = ts_ns(record["ts"])
        duration = round(record["latency_ms"] * NS_PER_MS)
        parent = record["parent_span_id"]
        if parent is not None:
            # ts обрезан до миллисекунды: шаг внутри короткого родителя иначе вылезает за его конец
            parent_start, parent_end = windows[parent]
            start = max(parent_start, min(start, parent_end - duration))
        windows[record["span_id"]] = (start, start + duration)
    return windows


def lay_out_spans(records: list[dict]) -> dict[str, tuple[int, int]]:
    """Записи старого формата с посчитанными идентификаторами -> span_id: (начало, конец) в наносекундах."""
    windows = {}
    cursors = {}
    for record in records:
        written = ts_ns(record["ts"])
        duration = round(record["latency_ms"] * NS_PER_MS)
        parent = record["parent_span_id"]
        if parent is None and record["kind"] == "system":
            start = written
        elif parent is not None and record["kind"] in INTERNAL_KINDS:
            start = cursors.get(parent, windows[parent][0])
            cursors[parent] = start + duration
        else:
            start = written - duration
        windows[record["span_id"]] = (start, start + duration)
    return windows


def to_json(value: object) -> str:
    """Значение -> JSON для атрибута: кириллица читается в интерфейсе Phoenix."""
    return json.dumps(value, ensure_ascii=False)


def message_attributes(prefix: str, index: int, message: dict) -> dict:
    """Сообщение чата -> плоские атрибуты OpenInference llm.*_messages.<i>.message.*."""
    base = f"{prefix}.{index}."
    attributes = {
        base + MessageAttributes.MESSAGE_ROLE: message["role"],
        base + MessageAttributes.MESSAGE_CONTENT: message["content"],
        base + MessageAttributes.MESSAGE_NAME: message.get("tool_name"),
    }
    for number, call in enumerate(message.get("tool_calls", [])):
        call_base = f"{base}{MessageAttributes.MESSAGE_TOOL_CALLS}.{number}."
        attributes[call_base + ToolCallAttributes.TOOL_CALL_FUNCTION_NAME] = call["function"]["name"]
        attributes[call_base + ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON] = to_json(
            call["function"]["arguments"]
        )
    return attributes


def output_mime(output: str | None) -> str | None:
    """Ответ модели -> JSON для вызовов инструментов и структурного ответа, текст для остального."""
    if output is None:
        return None
    try:
        json.loads(output)
    except json.JSONDecodeError:
        return TEXT_MIME
    return JSON_MIME


def llm_attributes(record: dict, templates: PromptTemplates) -> dict:
    """Вызов модели -> промпт и ответ сообщениями, токены, версия промпта, стоимость и прочитанный контекст."""
    messages = json.loads(record["prompt"])
    template = PHASE_TEMPLATES.get(record["name"])
    attributes = {
        SpanAttributes.INPUT_VALUE: record["prompt"],
        SpanAttributes.INPUT_MIME_TYPE: JSON_MIME,
        SpanAttributes.OUTPUT_VALUE: record["output"],
        SpanAttributes.OUTPUT_MIME_TYPE: output_mime(record["output"]),
        SpanAttributes.LLM_MODEL_NAME: record["model"],
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT: record["tokens_in"],
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: record["tokens_out"],
        SpanAttributes.LLM_TOKEN_COUNT_TOTAL: record["tokens_in"] + record["tokens_out"],
        SpanAttributes.LLM_PROMPT_TEMPLATE_VERSION: None if template is None else template_version(template, templates),
        "snab.prompt_templates": used_templates(messages, templates),
        "snab.prompt_sha256": record["prompt_hash"],
        "snab.cost.local_rub": local_cost_rub(record["latency_ms"]),
        "snab.cost.cloud_rub": cloud_cost_rub(record["tokens_in"], record["tokens_out"]),
        "snab.prompt_tokens": record["args"].get("prompt_tokens"),
    }
    for index, message in enumerate(messages):
        attributes.update(message_attributes(SpanAttributes.LLM_INPUT_MESSAGES, index, message))
    if record["output"] is not None:
        attributes.update(
            message_attributes(
                SpanAttributes.LLM_OUTPUT_MESSAGES, 0, {"role": "assistant", "content": record["output"]}
            )
        )
    context = record["args"].get("context")
    if context is not None:
        attributes["snab.state.read"] = to_json({key: context[key] for key in CONTEXT_STATS})
    return attributes


def io_attributes(record: dict) -> dict:
    """Шаг с аргументами и результатом -> input.value и output.value в JSON."""
    return {
        SpanAttributes.INPUT_VALUE: to_json(record["args"]),
        SpanAttributes.INPUT_MIME_TYPE: JSON_MIME,
        SpanAttributes.OUTPUT_VALUE: to_json(record["result"]),
        SpanAttributes.OUTPUT_MIME_TYPE: JSON_MIME,
    }


def tool_attributes(record: dict) -> dict:
    """Вызов инструмента -> аргументы, результат и карточка, которую он прочитал."""
    attributes = {**io_attributes(record), SpanAttributes.TOOL_NAME: record["name"]}
    if record["name"] in PURCHASE_READS:
        attributes["snab.state.read"] = record["args"]["purchase_id"]
    return attributes


def crm_attributes(record: dict) -> dict:
    """Запись в CRM -> аргументы, результат и что изменилось с ключом идемпотентности."""
    write = {"name": record["name"], "idempotency_key": record["idempotency_key"], "result": record["result"]}
    return {**io_attributes(record), SpanAttributes.TOOL_NAME: record["name"], "snab.state.write": to_json(write)}


KIND_ATTRIBUTES = {"system": io_attributes, "tool": tool_attributes, "crm": crm_attributes}


def span_attributes(record: dict, templates: PromptTemplates) -> dict:
    """Запись -> атрибуты спана; пустые поля не передаются, OTLP не принимает None."""
    if record["kind"] == "llm":
        kind_attributes = llm_attributes(record, templates)
    else:
        kind_attributes = KIND_ATTRIBUTES[record["kind"]](record)
    attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: SPAN_KINDS[record["kind"]],
        "snab.run_id": record["run_id"],
        "snab.case_id": record["case_id"],
        "snab.repeat": record["repeat"],
        "snab.episode": record["episode"],
        "snab.stop_reason": record["stop_reason"],
        "snab.error": record["error"],
        "snab.ttft_ms": record["ttft_ms"],
        "snab.latency_ms": record["latency_ms"],
        **kind_attributes,
    }
    return {key: value for key, value in attributes.items() if value is not None}


def build_specs(records: list[dict], templates: PromptTemplates = PromptTemplates({}, {})) -> list[SpanSpec]:
    """Записи trace.jsonl и промпты прогона -> описания спанов с иерархией шагов и восстановленным временем."""
    new_format = any("trace_id" in record for record in records)
    records = [with_ids(record) for record in records]
    windows = start_at_ts(records) if new_format else lay_out_spans(records)
    return [
        SpanSpec(
            name=f"{record['kind']}.{record['name']}",
            trace_id=record["trace_id"],
            span_id=record["span_id"],
            parent_span_id=record["parent_span_id"],
            start_ns=windows[record["span_id"]][0],
            end_ns=windows[record["span_id"]][1],
            attributes=span_attributes(record, templates),
            error=record["error"],
        )
        for record in records
    ]


def build_resource(project: str) -> Resource:
    """Имя проекта Phoenix -> ресурс, по которому Phoenix раскладывает спаны по проектам."""
    return Resource.create({SERVICE_NAME: SERVICE, ResourceAttributes.PROJECT_NAME: project})


def span_context(trace_id: str, span_id: str) -> SpanContext:
    """hex-идентификаторы -> контекст записанного спана."""
    return SpanContext(int(trace_id, 16), int(span_id, 16), is_remote=False, trace_flags=TraceFlags(TraceFlags.SAMPLED))


def to_readable_span(spec: SpanSpec, resource: Resource) -> ReadableSpan:
    """Описание -> законченный спан SDK с заданными идентификаторами и временем."""
    parent = None if spec.parent_span_id is None else span_context(spec.trace_id, spec.parent_span_id)
    status = Status(StatusCode.UNSET) if spec.error is None else Status(StatusCode.ERROR, spec.error)
    return ReadableSpan(
        name=spec.name,
        context=span_context(spec.trace_id, spec.span_id),
        parent=parent,
        resource=resource,
        attributes=spec.attributes,
        status=status,
        start_time=spec.start_ns,
        end_time=spec.end_ns,
        instrumentation_scope=SCOPE,
    )


def export_spans(spans: Sequence[ReadableSpan], exporter: SpanExporter) -> None:
    """Отправляет спаны пачками; отказ приемника останавливает экспорт с ошибкой."""
    for start in range(0, len(spans), EXPORT_BATCH):
        batch = spans[start : start + EXPORT_BATCH]
        if exporter.export(batch) is not SpanExportResult.SUCCESS:
            raise RuntimeError(f"exporter rejected spans {start}..{start + len(batch) - 1}")


def export_run(run_dir: Path, exporter: SpanExporter, project: str) -> int:
    """Папка прогона -> число отправленных спанов из ее trace.jsonl или trace.jsonl.gz."""
    resource = build_resource(project)
    specs = build_specs(read_jsonl(run_dir / TRACE_FILE), read_templates(run_dir))
    spans = [to_readable_span(spec, resource) for spec in specs]
    export_spans(spans, exporter)
    return len(spans)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Экспорт trace.jsonl прогона в Phoenix по OTLP/HTTP")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exporter = OTLPSpanExporter(endpoint=args.endpoint, timeout=EXPORT_TIMEOUT_S)
    try:
        count = export_run(args.run_dir, exporter, args.project)
    finally:
        exporter.shutdown()
    print(f"{args.run_dir}: {count} спанов -> {args.endpoint}, проект {args.project}")


if __name__ == "__main__":
    main()
