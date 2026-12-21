"""Структурированные логи прогона: одна JSON-строка на шаг с trace_id и span_id.

В лог идут только идентификаторы, коды и числа из LOGGED_FIELDS. Тексты сообщений,
промпты, ответы модели, аргументы инструментов и значения полей карточек в лог не
попадают: в них имена поставщиков, цены и реплики людей. Полный шаг лежит в trace.jsonl
прогона на ноутбуке, по trace_id из лога его можно найти там и в Phoenix.
"""

import hashlib
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

STEP_LOGGER = "snab.steps"
LOGGED_FIELDS = (
    "run_id",
    "case_id",
    "repeat",
    "episode",
    "trace_id",
    "span_id",
    "parent_span_id",
    "kind",
    "name",
    "error",
    "stop_reason",
    "latency_ms",
    "ttft_ms",
    "tokens_in",
    "tokens_out",
    "model",
    "prompt_hash",
    "idempotency_key",
)


def trace_id_for(run_id: str, case_id: str, repeat: int, episode: str | None) -> str:
    """Один кусок, вопрос или действие закупщика -> 32 hex trace_id OpenTelemetry."""
    return hashlib.sha256(f"{run_id}|{case_id}|{repeat}|{episode}".encode()).hexdigest()[:32]


def span_id_for(trace_id: str, step: int) -> str:
    """Шаг внутри трейса -> 16 hex span_id."""
    return hashlib.sha256(f"{trace_id}|{step}".encode()).hexdigest()[:16]


def with_ids(record: dict) -> dict:
    """Запись трейса -> запись с trace_id, span_id и parent_span_id; у старых прогонов они считаются."""
    if "span_id" in record:
        return record
    trace_id = trace_id_for(record["run_id"], record["case_id"], record["repeat"], record["episode"])
    parent = record["parent_step"]
    return {
        **record,
        "trace_id": trace_id,
        "span_id": span_id_for(trace_id, record["step"]),
        "parent_span_id": None if parent is None else span_id_for(trace_id, parent),
    }


class JsonLineFormatter(logging.Formatter):
    """Запись лога -> JSON-строка только из разрешенных полей."""

    def format(self, record: logging.LogRecord) -> str:
        fields = getattr(record, "fields", {})
        # Время в UTC с миллисекундами, как ts в trace.jsonl: строки лога и трейса сверяются без сдвига пояса
        written = datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds")
        line = {"ts": written, "level": record.levelname, "event": record.getMessage()}
        line.update({key: fields[key] for key in LOGGED_FIELDS if key in fields})
        return json.dumps(line, ensure_ascii=False)


@contextmanager
def step_log(path: Path) -> Iterator[None]:
    """Пишет шаги прогона в JSONL-файл, пока открыт контекст."""
    logger = logging.getLogger(STEP_LOGGER)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(JsonLineFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()
