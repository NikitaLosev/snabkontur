"""Общий вид шага для демо: нормализация текста файла и итог стадий конвейера.

Ими пользуются сборщик статической демки (demo/build.py) и сервер живого режима
(snab/demo_server.py): записи трейса прогона и tracer.records живого разбора одной формы,
поэтому шаг на странице рендерится одной функцией в обоих режимах.
"""

import hashlib
import re
import unicodedata

# Формат строки файла примера: его пишет demo/build.py и читает snab/demo_server.py
NO_AUTHOR = "Автор не указан"
CALL_SUFFIX = " (звонок)"
AUTHORITY_CODES = {"unknown_speaker_authority", "conflicting_unconfirmed_claim"}
EVENT_VIEW_KEYS = ("id", "author", "speaker_id", "modality", "occurred_at", "text")
# Только пробел и таб: rstrip Python без аргумента срезал бы больше, чем trimEnd в JS страницы
TRAILING_SPACE = re.compile(r"[ \t]+$")


def normalize_text(text: str) -> str:
    """Текст файла -> вид для хэша: без BOM, переводы строк LF, NFC, без хвостовых пробелов и пустых краев.

    Те же правила повторяет страница: файл, сохраненный в другом редакторе, узнается как пример.
    """
    text = unicodedata.normalize("NFC", text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n"))
    lines = [TRAILING_SPACE.sub("", line) for line in text.split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def text_sha256(text: str) -> str:
    """Текст -> SHA-256 hex от UTF-8 байтов нормализованного текста."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def view_event(event: dict) -> dict:
    """Событие -> поля, которые показывает колонка "Файл"."""
    return {key: event.get(key) for key in EVENT_VIEW_KEYS}


def view_read(events: list[dict]) -> dict:
    """События шага -> итог чтения: сколько сообщений и какие типы, в порядке появления."""
    return {"events": len(events), "modalities": list(dict.fromkeys(event["modality"] for event in events))}


def view_stages(records: list[dict], issues: list[dict]) -> dict:
    """Спаны шага и его вопросы -> итог каждой стадии конвейера.

    Время замерено только у корня и у вызова модели; проверки и сведение идут кодом внутри корня,
    поэтому у них одно общее время: корень минус модель.
    """
    root = next(record for record in records if record["parent_step"] is None)
    calls = [record for record in records if record["kind"] == "llm"]
    merge = next((record["result"] for record in records if record["name"] == "merge"), {})
    unverified = [
        record
        for record in records
        if record["name"] == "validate_proposal" and (record["result"] or {}).get("code") == "unverified_quote"
    ]
    model_ms = sum(record["latency_ms"] for record in calls)
    return {
        "extract": {
            "calls": len(calls),
            "ms": model_ms,
            "tokens_in": sum(record["tokens_in"] for record in calls),
            "tokens_out": sum(record["tokens_out"] for record in calls),
            "error": next((record["error"] for record in calls if record["error"]), None),
        },
        "quotes": {
            "dropped_without_quote": merge.get("dropped_without_quote", 0),
            "dropped_not_number": merge.get("dropped_not_number", 0),
            "unverified": len(unverified),
        },
        "authority": {"issues": [issue["code"] for issue in issues if issue["code"] in AUTHORITY_CODES]},
        "merge": {"final": merge.get("final", []), "pending": merge.get("pending", [])},
        "code_ms": round(root["latency_ms"] - model_ms, 3),
    }


def merge_statuses(records: list[dict]) -> dict[tuple, str]:
    """Итог merge эпизода -> статус договоренности по (закупка, поле, значение)."""
    final = next((record["result"]["final"] for record in records if record["name"] == "merge"), [])
    return {(purchase, field, str(value)): status for purchase, field, value, status in final}


def view_operations(proposal: dict, card: dict, statuses: dict[tuple, str]) -> list[dict]:
    """Операции предложения -> строки диффа: прежнее значение карточки, новое, цитата, статус."""
    rows = []
    for operation in proposal["operations"]:
        purchase, field = operation.get("purchase_id"), operation.get("field")
        fields = card["purchases"].get(purchase, {}).get("fields", {})
        rows.append(
            {
                "op": operation["op"],
                "purchase_id": purchase,
                "field": field,
                "old": fields.get(field),
                # У update_task нового значения поля нет: меняются поля задачи
                "new": operation.get("value", operation.get("fields")),
                "task": operation.get("task"),
                "task_id": operation.get("task_id"),
                "status": statuses.get((purchase, field, str(operation.get("value")))),
                "evidence": operation["evidence"],
            }
        )
    return rows
