"""Живой режим демо на поддельном клиенте модели: разбор файла, журнал, решения через MockCrm, HTTP."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from demo.build import write_sample
from snab.demo_job import (
    CHUNK_CHARS,
    MAX_BYTES,
    MAX_CHUNKS,
    ApiError,
    DemoConfig,
    build_job,
    decide,
    parse_text,
    read_upload,
    undo,
)
from snab.demo_server import Demo, DemoServer, read_log, run_job

PRICE = "по 12600 рублей за штуку"
DATE = "поставка 5 декабря 2026 года"
# Фраза сообщения -> поле и значение, которые подделка модели извлекает с этой цитатой
FACTS = {PRICE: ("unit_price", "12600.00"), DATE: ("delivery_date", "2026-12-05")}
CARD = {
    "purchases": {
        "P-1": {
            "revision": 1,
            "fields": {"title": "Профили", "unit_price": "13000.00", "currency": "RUB", "delivery_date": "2026-11-15"},
        }
    },
    "tasks": {},
}
CASES = {"T-1": {"initial_state": CARD, "authority_registry": {}}}
TEXT = f"Марина: По P-1 заказ на профили.\nПоставщик: Договорились {PRICE}.\nМарина: Спасибо, жду счет."
TWO_FACTS = f"Поставщик: Договорились {PRICE}.\nПоставщик: По P-1 {DATE}."
WAIT_S = 5


class PriceClient:
    """Модель-подделка: фразу из FACTS в сообщении отдает правкой поля, остальное - пустым ответом.

    gate задерживает ответ, пока тест его не откроет: так виден разбор посреди вызова модели.
    """

    def __init__(self, gate: threading.Event | None = None) -> None:
        self.gate = gate
        self.requests = []

    def chat(self, payload: dict, timeout_s: float) -> dict:
        """Ответ в формате /api/chat по сообщениям куска."""
        request = json.loads(payload["messages"][1]["content"])
        self.requests.append(request)
        if self.gate is not None:
            self.gate.wait(WAIT_S)
        changes = [
            {
                "action": "set_field",
                "purchase_id": "P-1",
                "field": field,
                "value": value,
                "status": "agreed",
                "evidence": [{"event_id": event["id"], "quote": quote}],
            }
            for event in request["events"]
            for quote, (field, value) in FACTS.items()
            if quote in event["text"]
        ]
        content = json.dumps({"changes": changes, "issues": []}, ensure_ascii=False)
        return {"message": {"role": "assistant", "content": content}, "prompt_eval_count": 90, "eval_count": 15}

    def model_digest(self, model: str) -> str:
        """Модель есть."""
        return "sha256:fake"


def no_tokens(model: str, messages: list[dict], tool_schemas: list[dict] | None) -> int:
    """Токенизатор модели читает GGUF из ~/.ollama: в тестах окно не считаем."""
    return 0


def config(client: PriceClient | None = None) -> DemoConfig:
    """Конфиг демо на подделке и с коротким long-poll."""
    return DemoConfig(client=client or PriceClient(), count_tokens=no_tokens, poll_timeout_s=WAIT_S)


def start(text: str, client: PriceClient | None = None) -> tuple:
    """Разбор текста по карточке CASES в фоновом потоке."""
    job = build_job(text, CASES["T-1"], config(client))
    threading.Thread(target=run_job, args=(job,), daemon=True).start()
    return job


def wait_for(job, entry_type: str) -> dict:
    """Ждет первую запись журнала нужного типа."""
    with job.cond:
        assert job.cond.wait_for(lambda: any(entry["type"] == entry_type for entry in job.log), WAIT_S)
        return next(entry for entry in job.log if entry["type"] == entry_type)


def field_of(card: dict, name: str) -> object:
    return card["purchases"]["P-1"]["fields"][name]


def revision_of(card: dict) -> int:
    return card["purchases"]["P-1"]["revision"]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (
            "[25.11.2026 10:00] Марина: Цена 12600",
            {"author": "Марина", "speaker_id": None, "modality": "chat", "occurred_at": "2026-11-25T10:00:00+03:00"},
        ),
        (
            "[2026-11-25 10:00] Марина: Цена 12600",
            {"author": "Марина", "speaker_id": None, "modality": "chat", "occurred_at": "2026-11-25T10:00:00+03:00"},
        ),
        ("Марина: Цена 12600", {"author": "Марина", "speaker_id": None, "modality": "chat", "occurred_at": None}),
        # Дата без времени: так build пишет пример, где у всех сообщений одно время
        (
            "[25.11.2026] Марина: Цена 12600",
            {"author": "Марина", "speaker_id": None, "modality": "chat", "occurred_at": "2026-11-25T00:00:00+03:00"},
        ),
        (
            "[17.11.2026 09:05] SPEAKER_02 (звонок): Цена 12600",
            {
                "author": None,
                "speaker_id": "SPEAKER_02",
                "modality": "speech_text",
                "occurred_at": "2026-11-17T09:05:00+03:00",
            },
        ),
        ("Петр (звонок): Цена 12600", {"author": "Петр", "speaker_id": None, "modality": "speech_text"}),
        ("Автор не указан: Цена 12600", {"author": None, "speaker_id": None, "modality": "chat"}),
    ],
)
def test_parse_text_reads_marked_line(line: str, expected: dict) -> None:
    (event,) = parse_text(f"# Заголовок файла\n{line}", "j")
    assert {key: event[key] for key in expected} == expected
    assert event["text"] == "Цена 12600"


def test_parse_text_continues_message_and_splits_paragraphs() -> None:
    marked = parse_text("Марина: Первая строка\nвторая строка\n\nОлег: Ответ", "j")
    unmarked = parse_text("Счет пришел.\n\nОтгрузка 5 декабря,\nпо графику.", "j")
    assert [(event["author"], event["text"]) for event in marked] == [
        ("Марина", "Первая строка\nвторая строка"),
        ("Олег", "Ответ"),
    ]
    assert [(event["author"], event["text"]) for event in unmarked] == [
        (None, "Счет пришел."),
        (None, "Отгрузка 5 декабря,\nпо графику."),
    ]
    assert [event["id"] for event in marked] == ["j-e1", "j-e2"]


def test_parse_text_splits_long_message_by_sentences() -> None:
    sentences = [f"Предложение номер {index} про поставку профилей." for index in range(80)]
    events = parse_text("Марина: " + " ".join(sentences), "j")
    assert len(events) > 1
    assert {event["source_id"] for event in events} == {"j-e1"}
    assert all(len(event["text"]) <= CHUNK_CHARS for event in events)
    assert " ".join(event["text"] for event in events) == " ".join(sentences)


def test_parse_text_reads_sample_written_by_build(tmp_path) -> None:
    events = [
        {"id": "a", "author": "Марина", "modality": "chat", "occurred_at": "2026-11-25T10:00:00+03:00", "text": "Раз"},
        {"id": "b", "modality": "chat", "occurred_at": "2026-11-26T10:00:00+03:00", "text": "Два"},
        {
            "id": "c",
            "speaker_id": "SPEAKER_02",
            "modality": "speech_text",
            "occurred_at": "2026-11-27T09:05:00+03:00",
            "text": "Три",
        },
    ]
    sample = write_sample({"id": "T-WOR-14", "input": {"timeline": [{"events": events}]}}, tmp_path)
    keys = ("author", "speaker_id", "modality", "occurred_at", "text")
    assert [{key: event[key] for key in keys} for event in parse_text(sample["text"], "j")] == [
        {key: event.get(key) for key in keys} for event in events
    ]


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ({"filename": "x.pdf", "text": TEXT, "case_id": "T-1"}, "not_txt"),
        ({"filename": "x.txt", "text": " \n\t\n", "case_id": "T-1"}, "empty"),
        ({"filename": "x.txt", "text": "я" * (MAX_BYTES // 2 + 1), "case_id": "T-1"}, "too_large"),
        ({"filename": "x.txt", "text": TEXT, "case_id": "T-404"}, "unknown_case"),
    ],
)
def test_read_upload_rejects_bad_input(body: dict, code: str) -> None:
    with pytest.raises(ApiError) as error:
        read_upload(body, CASES)
    assert error.value.code == code


def test_build_job_rejects_too_many_chunks() -> None:
    text = "\n".join(f"Марина: Сообщение {index}" for index in range(MAX_CHUNKS + 1))
    with pytest.raises(ApiError, match=str(MAX_CHUNKS)) as error:
        build_job(text, CASES["T-1"], config())
    assert error.value.code == "too_many_chunks"


def test_job_waits_for_decision_on_chunk_with_proposal() -> None:
    client = PriceClient()
    job = start(TEXT, client)
    awaiting = wait_for(job, "awaiting_decision")
    assert [(entry["type"], entry["chunk"]) for entry in job.log] == [
        ("chunk_start", 1),
        ("model_start", 1),
        ("model_end", 1),
        ("chunk_done", 1),
        ("chunk_start", 2),
        ("model_start", 2),
        ("model_end", 2),
        ("chunk_done", 2),
        ("awaiting_decision", 2),
    ]
    step = job.log[7]["step"]
    (proposal,) = step["proposals"]
    price = next(row for row in proposal["operations"] if row["field"] == "unit_price")
    assert (price["old"], price["new"]) == ("13000.00", "12600.00")
    assert price["evidence"][0]["quote"] in TEXT
    assert awaiting["proposal_ids"] == [proposal["id"]]
    assert step["stages"]["extract"]["tokens_in"] == 90
    assert client.requests[0]["cards"]["P-1"]["unit_price"] == "13000.00"
    assert len(client.requests) == 2


def test_approve_writes_revision_and_undo_restores() -> None:
    job = start(TEXT)
    proposal_id = wait_for(job, "awaiting_decision")["proposal_ids"][0]
    approved = decide(job, proposal_id, "approve")
    wait_for(job, "done")
    undone = undo(job, approved["change_id"])
    assert approved["result"]["ok"]
    assert (field_of(approved["card"], "unit_price"), revision_of(approved["card"])) == ("12600.00", 2)
    assert undone["result"]["ok"]
    assert (field_of(undone["card"], "unit_price"), revision_of(undone["card"])) == ("13000.00", 3)


def test_reject_keeps_card_and_second_decision_is_refused() -> None:
    job = start(TEXT)
    proposal_id = wait_for(job, "awaiting_decision")["proposal_ids"][0]
    rejected = decide(job, proposal_id, "reject")
    with pytest.raises(ApiError) as error:
        decide(job, proposal_id, "approve")
    assert rejected["card"] == CARD
    assert error.value.code == "not_awaiting"


def test_approve_after_undo_of_its_base_is_conflict() -> None:
    job = start(TWO_FACTS)
    first = wait_for(job, "awaiting_decision")["proposal_ids"][0]
    change_id = decide(job, first, "approve")["change_id"]
    with job.cond:
        job.cond.wait_for(lambda: job.log[-1]["type"] == "awaiting_decision" and job.log[-1]["chunk"] == 2, WAIT_S)
    second = job.log[-1]["proposal_ids"][0]
    undo(job, change_id)
    answer = decide(job, second, "approve")
    assert answer["result"]["error"]["code"] == "conflict"
    assert (field_of(answer["card"], "unit_price"), revision_of(answer["card"])) == ("13000.00", 3)


def test_unknown_proposal_is_404() -> None:
    job = start(TEXT)
    wait_for(job, "awaiting_decision")
    with pytest.raises(ApiError) as error:
        decide(job, "nope", "approve")
    assert error.value.code == "unknown_proposal"


def test_read_log_returns_entries_after_seq() -> None:
    job = start(TEXT)
    wait_for(job, "awaiting_decision")
    page = read_log(job, 7, timeout_s=0)
    assert page["status"] == "awaiting_decision"
    assert [entry["seq"] for entry in page["log"]] == [8, 9]


def test_new_upload_cancels_job_waiting_for_decision() -> None:
    demo = Demo(config(), CASES)
    body = {"filename": "чат.txt", "text": TEXT, "case_id": "T-1"}
    first = demo.job(demo.start_job(body)["job_id"])
    wait_for(first, "awaiting_decision")
    second = demo.start_job(body)
    assert first.status == "cancelled"
    assert demo.job(second["job_id"]).status in ("running", "awaiting_decision")


@pytest.fixture
def server():
    """Сервер демо на свободном порту в фоновом потоке; модель - подделка с задержкой до gate.set()."""
    gate = threading.Event()
    demo_server = DemoServer(0, Demo(config(PriceClient(gate)), CASES))
    threading.Thread(target=demo_server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{demo_server.server_port}", gate
    gate.set()
    demo_server.shutdown()
    demo_server.server_close()


def call(url: str, body: dict | None = None, raw: bytes | None = None) -> tuple[int, dict | bytes]:
    """HTTP-запрос -> статус и JSON ответа API или байты статики."""
    data = raw if raw is not None else None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=WAIT_S * 2) as response:
            status, payload = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, payload = error.code, error.read()
    is_json = url.split("?")[0].split("/")[3] == "api"
    return status, json.loads(payload) if is_json else payload


def poll_until(base: str, job_id: str, status: str) -> list[dict]:
    """Long-poll журнала, пока разбор не придет в статус; возвращает весь журнал."""
    log = []
    for _ in range(20):
        _, page = call(f"{base}/api/jobs/{job_id}?after={len(log)}")
        log += page["log"]
        if page["status"] == status:
            return log
    raise AssertionError(f"job did not reach {status}")


def test_http_upload_decide_and_done(server) -> None:
    base, gate = server
    gate.set()
    _, health = call(f"{base}/api/health")
    status, job = call(f"{base}/api/jobs", {"filename": "чат.txt", "text": TEXT, "case_id": "T-1"})
    log = poll_until(base, job["job_id"], "awaiting_decision")
    proposal_id = log[-1]["proposal_ids"][0]
    _, decided = call(f"{base}/api/jobs/{job['job_id']}/decide", {"proposal_id": proposal_id, "decision": "approve"})
    log += poll_until(base, job["job_id"], "done")[len(log) :]
    assert (health["mode"], health["ollama"], health["cases"][0]["label"]) == ("live", True, "P-1")
    assert (status, job["chunks"], job["messages"], job["case_id"]) == (201, 3, 3, "T-1")
    assert revision_of(decided["card"]) == 2
    assert [entry["type"] for entry in log][-6:] == [
        "decision",
        "chunk_start",
        "model_start",
        "model_end",
        "chunk_done",
        "done",
    ]


def test_http_second_upload_while_model_runs_is_busy(server) -> None:
    base, gate = server
    body = {"filename": "чат.txt", "text": TEXT, "case_id": "T-1"}
    first_status, _ = call(f"{base}/api/jobs", body)
    second_status, second = call(f"{base}/api/jobs", body)
    gate.set()
    assert (first_status, second_status, second["error"]["code"]) == (201, 409, "busy")


@pytest.mark.parametrize("path", ["/../snab/run.py", "/%2e%2e/snab/run.py", "/..%2fsnab/run.py"])
def test_http_does_not_serve_outside_demo(server, path: str) -> None:
    base, _ = server
    status, _ = call(base + path)
    assert status == 404


def test_http_serves_page_and_rejects_bad_json(server) -> None:
    base, _ = server
    page_status, page = call(f"{base}/index.html")
    json_status, error = call(f"{base}/api/jobs", raw=b"{not json")
    assert page_status == 200
    assert "СнабКонтур" in page.decode()
    assert (json_status, error["error"]["code"]) == (400, "bad_json")
