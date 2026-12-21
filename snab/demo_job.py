"""Разбор файла живого режима, общий для сервера (snab/demo_server.py) и браузера (snab/demo_browser.py).

Загруженный .txt разбирается на сообщения, каждое сообщение - кусок и свой эпизод, как в
записанных кейсах. Куски идут в B1.1 (llm_single из snab.systems) тем же путем раннера
CaseReplay: контекст без gold, проверка цитат кодом, трейс. CRM - MockCrm с карточкой и реестром
полномочий выбранного кейса-примера. Подтверждение, отклонение и откат пишет код через MockCrm.

Порядок шагов задает генератор job_steps: он отдает управление, когда кусок ждет решения
закупщика. Сервер крутит его в потоке и ждет на job.cond, браузер возобновляет после decide.
"""

import logging
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http import HTTPStatus

from snab.contracts import ToolResult
from snab.demo_view import (
    CALL_SUFFIX,
    NO_AUTHOR,
    merge_statuses,
    normalize_text,
    view_event,
    view_operations,
    view_read,
    view_stages,
)
from snab.run import CaseReplay
from snab.systems import SYSTEMS
from snab.systems.llm import MODEL, OllamaClient
from snab.tokens import count_prompt_tokens
from snab.tools import DEFAULT_BUDGET, StepBudget

logger = logging.getLogger(__name__)

SYSTEM_NAME = "llm_single"
SYSTEM_LABEL = "B1.1"
MAX_BYTES = 64 * 1024
# Длинное сообщение режется по предложениям: кусок расшифровки встречи в наборе до ~1500 символов
CHUNK_CHARS = 1500
# При медиане шага ~5 с это около 2,5 минуты разбора
MAX_CHUNKS = 30
POLL_TIMEOUT_S = 25.0
TIMEZONE = "+03:00"
# Строка "[ДД.ММ.ГГГГ] Автор: текст" без времени: событию нужна полная метка, время берем полночь
DATE_ONLY_TIME = "00:00"
STAMPED_LINE = re.compile(
    r"^(?:\[(?:(?P<day>\d{2})\.(?P<month>\d{2})\.(?P<year>\d{4})|(?P<iso>\d{4}-\d{2}-\d{2}))"
    r"(?: (?P<time>\d{2}:\d{2}))?\]\s*)?"
    r"(?P<author>[^\s:.\d][^:.]{0,39}):\s+(?P<text>.*)$"
)
SPEAKER = re.compile(r"SPEAKER_\d+")
PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+")
# Решение и откат возможны, только пока система не работает: разбор куска читает ту же CRM
IDLE_STATUSES = ("awaiting_decision", "done")
ACTIVE_STATUSES = ("running", "awaiting_decision")
ERROR_MESSAGE = "Разбор остановился на ошибке кода, подробности в консоли"


class ApiError(Exception):
    """Ошибка ручки: HTTP-статус, код и текст для закупщика."""

    def __init__(self, status: HTTPStatus, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class JobCancelledError(Exception):
    """Закупщик остановил разбор посреди вызова модели: клиент прервал генерацию."""


@dataclass(frozen=True)
class DemoConfig:
    """Клиент модели, подсчет токенов, бюджет шагов и имя модели; в тестах клиент и токены подменяются.

    inline - раннер без потоков (браузер), on_append получает каждую запись журнала разбора.
    """

    client: object = field(default_factory=OllamaClient)
    count_tokens: Callable[[str, list[dict], list[dict] | None], int] = count_prompt_tokens
    poll_timeout_s: float = POLL_TIMEOUT_S
    budget: StepBudget = DEFAULT_BUDGET
    inline: bool = False
    model: str = MODEL
    on_append: Callable[[dict], None] | None = None


@dataclass
class Job:
    """Один разбор файла: куски, прогон раннера, журнал для страницы и ожидание решений."""

    id: str
    events: list[dict]
    parse_ms: float
    # Система держит клиента с этим разбором, поэтому прогон раннера создается после разбора
    replay: CaseReplay | None = None
    status: str = "running"
    chunk: int = 0
    model_calls: int = 0
    awaiting: set[str] = field(default_factory=set)
    cancelled: bool = False
    log: list[dict] = field(default_factory=list)
    cond: threading.Condition = field(default_factory=threading.Condition)
    on_append: Callable[[dict], None] | None = None

    def append(self, entry_type: str, **entry: object) -> None:
        """Новая запись журнала будит ждущие long-poll запросы и поток разбора и уходит в on_append."""
        with self.cond:
            record = {"seq": len(self.log) + 1, "type": entry_type, **entry}
            self.log.append(record)
            self.cond.notify_all()
        if self.on_append is not None:
            self.on_append(record)


@dataclass(frozen=True)
class ProgressClient:
    """Клиент модели, который пишет в журнал начало и конец каждого вызова: так страница видит стадию 2."""

    inner: object
    job: Job

    def chat(self, payload: dict, timeout_s: float) -> dict:
        """Вызов модели внутреннего клиента между записями model_start и model_end."""
        self.job.model_calls += 1
        call, chunk = self.job.model_calls, self.job.chunk
        self.job.append("model_start", chunk=chunk, call=call)
        started = time.perf_counter()
        try:
            return self.inner.chat(payload, timeout_s)
        except JobCancelledError:
            # Раннер превратит исключение в статус шага, а разбор не должен идти к следующему куску
            cancel_job(self.job)
            raise
        finally:
            self.job.append(
                "model_end", chunk=chunk, call=call, latency_ms=round((time.perf_counter() - started) * 1000, 3)
            )

    def model_digest(self, model: str) -> str | None:
        """Digest модели внутреннего клиента."""
        return self.inner.model_digest(model)


def split_message(text: str) -> list[str]:
    """Текст сообщения -> куски не длиннее CHUNK_CHARS по границам предложений; длинное предложение не режется."""
    if len(text) <= CHUNK_CHARS:
        return [text]
    parts, current = [], ""
    for sentence in SENTENCE_BREAK.split(text):
        if current and len(current) + 1 + len(sentence) > CHUNK_CHARS:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}" if current else sentence
    return [*parts, current]


def stamped_message(match: re.Match) -> dict:
    """Размеченная строка -> сообщение с автором, голосом, типом и временем."""
    name, modality = match["author"].strip(), "chat"
    if name.endswith(CALL_SUFFIX):
        name, modality = name.removesuffix(CALL_SUFFIX), "speech_text"
    speaker = name if SPEAKER.fullmatch(name) else None
    if speaker:
        modality = "speech_text"
    occurred_at = None
    if match["iso"] or match["day"]:
        date = match["iso"] or f"{match['year']}-{match['month']}-{match['day']}"
        occurred_at = f"{date}T{match['time'] or DATE_ONLY_TIME}:00{TIMEZONE}"
    author = None if speaker or name == NO_AUTHOR else name
    return {
        "author": author,
        "speaker_id": speaker,
        "modality": modality,
        "occurred_at": occurred_at,
        "text": match["text"],
    }


def unmarked_message(text: str) -> dict:
    """Текст без разметки -> сообщение чата без автора и времени."""
    return {"author": None, "speaker_id": None, "modality": "chat", "occurred_at": None, "text": text}


def parse_messages(text: str) -> list[dict]:
    """Нормализованный текст файла -> сообщения по формату из раздела "Формат файла" страницы.

    Строка без разметки продолжает предыдущее сообщение. Если размеченных строк нет вовсе,
    каждый абзац - отдельное сообщение без автора.
    """
    lines = [line for line in text.split("\n") if not line.startswith("#")]
    matches = [STAMPED_LINE.match(line) for line in lines]
    if not any(matches):
        paragraphs = PARAGRAPH_BREAK.split("\n".join(lines))
        return [unmarked_message(paragraph.strip()) for paragraph in paragraphs if paragraph.strip()]
    messages = []
    for line, match in zip(lines, matches, strict=True):
        if match:
            messages.append(stamped_message(match))
        elif line.strip() and messages:
            messages[-1]["text"] += f"\n{line}"
        elif line.strip():
            messages.append(unmarked_message(line))
    return messages


def parse_text(text: str, job_id: str) -> list[dict]:
    """Текст файла -> события-куски: у кусков одного сообщения общий source_id."""
    events = []
    for number, message in enumerate(parse_messages(normalize_text(text)), start=1):
        source_id = f"{job_id}-e{number}"
        parts = split_message(message["text"])
        for index, part in enumerate(parts, start=1):
            event_id = source_id if len(parts) == 1 else f"{source_id}.{index}"
            events.append({"id": event_id, "source_id": source_id, **message, "text": part})
    return events


def case_label(case: dict) -> tuple[list[str], str]:
    """Кейс-пример -> закупки карточки и подпись для списка "Карточка, к которой относится файл"."""
    purchases = case["input"]["initial_state"]["purchases"]
    labels = []
    for purchase_id, card in purchases.items():
        title, supplier = card["fields"].get("title"), card["fields"].get("supplier")
        labels.append(f"{purchase_id}, {title.lower()} у {supplier}" if title and supplier else purchase_id)
    return list(purchases), "; ".join(labels)


def case_options(cases: dict[str, dict]) -> list[dict]:
    """Карточки кейсов-примеров -> пункты списка выбора карточки на странице."""
    options = []
    for case_id, case in cases.items():
        purchase_ids, label = case_label({"input": case})
        options.append({"id": case_id, "purchase_ids": purchase_ids, "label": label})
    return options


def read_upload(body: dict, cases: dict[str, dict]) -> tuple[str, str]:
    """Тело POST /api/jobs -> текст и кейс карточки; плохой вход - ApiError с текстом для закупщика."""
    filename, text, case_id = body.get("filename"), body.get("text"), body.get("case_id")
    if not isinstance(filename, str) or not filename.lower().endswith(".txt"):
        raise ApiError(HTTPStatus.BAD_REQUEST, "not_txt", "Принимаем только .txt")
    if not isinstance(text, str):
        raise ApiError(HTTPStatus.BAD_REQUEST, "empty", "В файле нет текста")
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "too_large", "Файл больше 64 КБ")
    if not normalize_text(text):
        raise ApiError(HTTPStatus.BAD_REQUEST, "empty", "В файле нет текста")
    if case_id not in cases:
        raise ApiError(HTTPStatus.BAD_REQUEST, "unknown_case", "Выберите карточку, к которой относится файл")
    return text, case_id


def build_job(text: str, case: dict, config: DemoConfig) -> Job:
    """Текст и карточка кейса -> разбор с MockCrm и системой B1.1 на клиенте с записью хода в журнал."""
    job_id = uuid.uuid4().hex[:10]
    started = time.perf_counter()
    events = parse_text(text, job_id)
    parse_ms = round((time.perf_counter() - started) * 1000, 3)
    if len(events) > MAX_CHUNKS:
        raise ApiError(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            "too_many_chunks",
            f"В файле {len(events)} кусков, живой режим разбирает до {MAX_CHUNKS}: разделите файл",
        )
    timeline = [{"episode_id": f"{job_id}-step{number}", "events": [event]} for number, event in enumerate(events, 1)]
    # Синтетический кейс без gold: системе уходят только карточки и реестр полномочий
    live_case = {"id": f"live-{job_id}", "input": {**case, "timeline": timeline}, "gold": {"checks": []}}
    job = Job(id=job_id, events=events, parse_ms=parse_ms, on_append=config.on_append)
    client = ProgressClient(config.client, job)
    system = SYSTEMS[SYSTEM_NAME](client=client, count_tokens=config.count_tokens, model=config.model)
    job.replay = CaseReplay(live_case, system, f"demo-{job_id}", budget=config.budget, inline=config.inline)
    job.replay.crm.load(case["initial_state"])
    return job


def job_summary(job: Job, case_id: str, case: dict) -> dict:
    """Новый разбор -> ответ POST /api/jobs: сообщения файла, число кусков, карточка и реестр полномочий."""
    return {
        "job_id": job.id,
        "events": [view_event(event) for event in job.events],
        "chunks": len(job.events),
        "messages": len({event["source_id"] for event in job.events}),
        "parse_ms": job.parse_ms,
        "initial": case["initial_state"],
        "authority_registry": case["authority_registry"],
        "case_id": case_id,
    }


def run_chunk(job: Job, number: int, episode: dict) -> dict:
    """Кусок -> шаг в форме шага data.js: сообщения, дифф к карточке, вопросы, карточка и итог стадий."""
    replay = job.replay
    records_before, issues_before = len(replay.tracer.records), len(replay.issues)
    known = set(replay.proposals) | set(replay.blocked_proposals)
    card_before = replay.crm.snapshot()
    replay.run_episode(episode["episode_id"], episode)
    records = replay.tracer.records[records_before:]
    root = next(record for record in records if record["parent_step"] is None)
    statuses = merge_statuses(records)
    issues = [{"code": issue["code"], "event_id": issue.get("event_id")} for issue in replay.issues[issues_before:]]
    proposals = [
        {
            "id": proposal_id,
            "blocked": proposal_id in replay.blocked_proposals,
            "operations": view_operations(proposal, card_before, statuses),
        }
        for proposal_id, proposal in [*replay.proposals.items(), *replay.blocked_proposals.items()]
        if proposal_id not in known
    ]
    read = view_read(episode["events"]) | ({"ms": job.parse_ms} if number == 1 else {})
    return {
        "kind": "episode",
        "id": episode["episode_id"],
        "events": [view_event(event) for event in episode["events"]],
        "latency_ms": root["latency_ms"],
        "stop_reason": root["stop_reason"],
        "proposals": proposals,
        "issues": issues,
        "card": replay.crm.snapshot(),
        "stages": {"read": read} | view_stages(records, issues),
    }


def await_decisions(job: Job, number: int, proposal_ids: list[str]) -> None:
    """Кусок с правками ждет решения закупщика по каждому своему пакету."""
    with job.cond:
        job.awaiting = set(proposal_ids)
        job.status = "awaiting_decision"
    job.append("awaiting_decision", chunk=number, proposal_ids=proposal_ids)


def job_steps(job: Job) -> Iterator[int]:
    """Все куски по порядку; генератор отдает номер куска, который ждет решения закупщика.

    Драйвер возобновляет генератор, когда решены все пакеты куска или разбор отменен. Итог -
    статус done, error или cancelled в журнале.
    """
    timeline = job.replay.case["input"]["timeline"]
    try:
        for number, episode in enumerate(timeline, start=1):
            job.chunk = number
            event_ids = [event["id"] for event in episode["events"]]
            job.append(
                "chunk_start", chunk=number, of=len(timeline), episode_id=episode["episode_id"], event_ids=event_ids
            )
            step = run_chunk(job, number, episode)
            if job.cancelled:
                job.append("cancelled", chunk=number)
                return
            job.append("chunk_done", chunk=number, step=step)
            waiting = [proposal["id"] for proposal in step["proposals"] if not proposal["blocked"]]
            if not waiting:
                continue
            await_decisions(job, number, waiting)
            yield number
            with job.cond:
                if job.cancelled:
                    return
                job.status = "running"
        job.status = "done"
        job.append("done")
    except Exception:  # граница разбора: страница получает статус error, а не вечное ожидание
        logger.exception("demo job %s failed", job.id)
        job.status = "error"
        job.append("error", message=ERROR_MESSAGE)


def cancel_job(job: Job) -> None:
    """Разбор останавливается: закупщик загрузил другой файл или нажал "Остановить разбор"."""
    with job.cond:
        job.cancelled = True
        job.status = "cancelled"
        job.cond.notify_all()


def decide(job: Job, proposal_id: str, decision: str) -> dict:
    """Подтверждение или отклонение пакета через MockCrm; подтверждается предложение системы как есть."""
    replay = job.replay
    if proposal_id not in replay.proposals and proposal_id not in replay.blocked_proposals:
        raise ApiError(HTTPStatus.NOT_FOUND, "unknown_proposal", "Такого пакета правок нет")
    if decision not in ("approve", "reject"):
        raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request", "Решение - approve или reject")
    with job.cond:
        if proposal_id in replay.blocked_proposals:
            raise ApiError(HTTPStatus.CONFLICT, "not_awaiting", "Цитата не найдена в тексте, подтвердить нельзя")
        if job.status != "awaiting_decision" or proposal_id not in job.awaiting:
            raise ApiError(HTTPStatus.CONFLICT, "not_awaiting", "По этому пакету решение уже принято")
        change_id = f"{proposal_id}-change"
        if decision == "approve":
            proposal = replay.proposals[proposal_id]
            result = replay.crm.apply(proposal["operations"], change_id, proposal["based_on"], proposal_id, "approve")
        else:
            result = replay.crm.reject(proposal_id)
        job.awaiting.discard(proposal_id)
        answer = {"result": result.model_dump(), "card": replay.crm.snapshot(), "change_id": change_id}
    job.append("decision", proposal_id=proposal_id, decision=decision, **answer)
    return answer


def undo(job: Job, change_id: str) -> dict:
    """Откат записанного изменения новой ревизией через MockCrm."""
    with job.cond:
        if job.status not in IDLE_STATUSES:
            raise ApiError(HTTPStatus.CONFLICT, "busy", "Откат доступен, когда разбор ждет решения или закончен")
        result: ToolResult = job.replay.crm.undo(change_id, f"{change_id}-undo")
        answer = {"result": result.model_dump(), "card": job.replay.crm.snapshot()}
    job.append("undo", change_id=change_id, **answer)
    return answer
