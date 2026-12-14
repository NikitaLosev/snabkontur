"""Живой режим в браузере без браузера: мост к WebLLM, журнал как у сервера, отмена, ограничения Pyodide."""

import json
import subprocess
import sys
import threading

import pytest

from snab.contracts import REPO_ROOT
from snab.demo_browser import BROWSER_BUDGET, BrowserClient, BrowserDemo, to_webllm
from snab.demo_job import DemoConfig, build_job, decide
from snab.demo_server import run_job
from snab.jsonl import read_jsonl
from snab.replay import TRACE_FILE, ReplayClient
from snab.run import CaseReplay, read_cases
from snab.systems import SYSTEMS
from snab.systems.llm import Extraction
from snab.tokens import render_prompt

PRICE = "по 12600 рублей за штуку"
CARD = {
    "purchases": {"P-1": {"revision": 1, "fields": {"title": "Профили", "unit_price": "13000.00", "currency": "RUB"}}},
    "tasks": {},
}
CASES = {"T-1": {"initial_state": CARD, "authority_registry": {}}}
TEXT = f"Марина: По P-1 заказ на профили.\nПоставщик: Договорились {PRICE}.\nМарина: Спасибо, жду счет."
RUN_DIR = REPO_ROOT / "runs" / "kt4-test-llm_single"
RECORDED_CASE = "T-WOR-23"
WAIT_S = 5
# Время и счетчики журнала у двух прогонов разные, а id разбора случайный
VOLATILE_KEYS = {"seq", "latency_ms", "ms", "code_ms"}


class PriceClient:
    """Модель-подделка: фразу PRICE в сообщении отдает правкой цены, остальное - пустым ответом."""

    def chat(self, payload: dict, timeout_s: float) -> dict:
        request = json.loads(payload["messages"][1]["content"])
        changes = [
            {
                "action": "set_field",
                "purchase_id": "P-1",
                "field": "unit_price",
                "value": "12600.00",
                "status": "agreed",
                "evidence": [{"event_id": event["id"], "quote": PRICE}],
            }
            for event in request["events"]
            if PRICE in event["text"]
        ]
        content = json.dumps({"changes": changes, "issues": []}, ensure_ascii=False)
        return {"message": {"role": "assistant", "content": content}, "prompt_eval_count": 90, "eval_count": 15}

    def model_digest(self, model: str) -> str:
        return "sha256:fake"


class ScriptedWait:
    """Функция wait воркера: отдает ответы по очереди и запоминает запросы WebLLM."""

    def __init__(self, *replies: dict) -> None:
        self.replies = list(replies)
        self.requests = []

    def __call__(self, request: str, timeout_s: float) -> str:
        self.requests.append(json.loads(request))
        return json.dumps(self.replies.pop(0))


def no_tokens(model: str, messages: list[dict], tool_schemas: list[dict] | None) -> int:
    return 0


def webllm_reply(content: str, finish_reason: str = "stop") -> dict:
    return {
        "status": "ok",
        "content": content,
        "finish_reason": finish_reason,
        "usage": {"prompt_tokens": 120, "completion_tokens": 30},
        "ttft_ms": 40.0,
        "model": "Qwen3-4B-Instruct-2507-q4f16_1-MLC",
    }


def browser_demo(client: object) -> BrowserDemo:
    config = DemoConfig(client=client, count_tokens=no_tokens, budget=BROWSER_BUDGET, inline=True)
    return BrowserDemo(config, CASES)


def call(demo: BrowserDemo, path: str, body: dict | None = None) -> tuple[int, dict]:
    """Ручка BrowserDemo, как ее зовет воркер: JSON туда и обратно."""
    answer = json.loads(demo.route(path, json.dumps(body) if body is not None else ""))
    return answer["status"], answer["payload"]


def upload(demo: BrowserDemo, text: str = TEXT) -> str:
    status, payload = call(demo, "api/jobs", {"filename": "чат.txt", "text": text, "case_id": "T-1"})
    if status != 201:
        raise ValueError(f"upload failed: {payload}")
    return payload["job_id"]


def stable(value: object, job_id: str) -> object:
    """Запись журнала без времени, счетчиков и id разбора: сравниваются только решения."""
    if isinstance(value, dict):
        return {key: stable(item, job_id) for key, item in value.items() if key not in VOLATILE_KEYS}
    if isinstance(value, list):
        return [stable(item, job_id) for item in value]
    return value.replace(job_id, "JOB") if isinstance(value, str) else value


def server_journal() -> list:
    """Разбор TEXT сервером: поток run_job, подтверждение первого пакета."""
    job = build_job(TEXT, CASES["T-1"], DemoConfig(client=PriceClient(), count_tokens=no_tokens))
    threading.Thread(target=run_job, args=(job,), daemon=True).start()
    with job.cond:
        assert job.cond.wait_for(lambda: job.status == "awaiting_decision", WAIT_S)
        proposal_id = job.log[-1]["proposal_ids"][0]
    decide(job, proposal_id, "approve")
    with job.cond:
        assert job.cond.wait_for(lambda: job.status == "done", WAIT_S)
    return stable(job.log, job.id)


def browser_journal() -> list:
    """Разбор TEXT в BrowserDemo: шаги через advance, решение через ручку decide."""
    demo = browser_demo(PriceClient())
    job_id = upload(demo)
    demo.advance()
    proposal_id = demo.job.log[-1]["proposal_ids"][0]
    call(demo, f"api/jobs/{job_id}/decide", {"proposal_id": proposal_id, "decision": "approve"})
    demo.advance()
    return stable(demo.job.log, job_id)


def test_browser_driver_writes_same_journal_as_server() -> None:
    browser = browser_journal()
    assert browser == server_journal()
    chunk = ["chunk_start", "model_start", "model_end", "chunk_done"]
    assert [entry["type"] for entry in browser] == [*chunk, *chunk, "awaiting_decision", "decision", *chunk, "done"]


def test_browser_decide_before_proposal_is_unknown_and_undo_writes_revision() -> None:
    demo = browser_demo(PriceClient())
    job_id = upload(demo)
    early, _ = call(demo, f"api/jobs/{job_id}/decide", {"proposal_id": "p1", "decision": "approve"})
    demo.advance()
    proposal_id = demo.job.log[-1]["proposal_ids"][0]
    _, approved = call(demo, f"api/jobs/{job_id}/decide", {"proposal_id": proposal_id, "decision": "approve"})
    demo.advance()
    _, undone = call(demo, f"api/jobs/{job_id}/undo", {"change_id": approved["change_id"]})
    assert early == 404
    assert approved["card"]["purchases"]["P-1"]["fields"]["unit_price"] == "12600.00"
    assert undone["card"]["purchases"]["P-1"] == {**CARD["purchases"]["P-1"], "revision": 3}


def test_new_upload_cancels_waiting_job_and_old_id_is_gone() -> None:
    demo = browser_demo(PriceClient())
    first = upload(demo)
    demo.advance()
    old_job = demo.job
    upload(demo)
    status, payload = call(demo, f"api/jobs/{first}/undo", {"change_id": "x"})
    assert old_job.status == "cancelled"
    assert (status, payload["error"]["code"]) == (404, "unknown_job")


def recorded_payload() -> tuple[dict, dict]:
    """Первый вызов модели B1.1 на записанном кейсе -> payload Ollama, который строит LlmSystem, и запись трейса."""
    case = next(case for case in read_cases(REPO_ROOT / "eval" / "test.jsonl") if case["id"] == RECORDED_CASE)
    records = [
        record
        for record in read_jsonl(RUN_DIR / TRACE_FILE)
        if record["case_id"] == RECORDED_CASE and record["repeat"] == 1 and record["kind"] == "llm"
    ]
    replay_client, payloads = ReplayClient(records, None), []

    class CapturingClient:
        def chat(self, payload: dict, timeout_s: float) -> dict:
            payloads.append(payload)
            return replay_client.chat(payload, timeout_s)

    system = SYSTEMS["llm_single"](client=CapturingClient(), count_tokens=replay_client.count_tokens)
    CaseReplay(case, system, "test", inline=True).run()
    return payloads[0], records[0]


def test_to_webllm_keeps_prompt_schema_and_generation_options_of_recorded_call() -> None:
    payload, record = recorded_payload()
    request = to_webllm(payload)
    assert render_webllm(request["messages"]) == render_prompt(json.loads(record["prompt"]))
    assert json.loads(request["response_format"]["schema"]) == Extraction.model_json_schema()
    assert (request["temperature"], request["seed"], request["max_tokens"]) == (0, 42, 1024)
    # Без enable_thinking=False WebLLM не вставляет пустой <think></think>, которого нет у Ollama
    assert "extra_body" not in request


def render_webllm(messages: list[dict]) -> str:
    """Промпт WebLLM по conv_template qwen2 из mlc-chat-config.json весов 2507 (system_template, roles, seps)."""
    system = "".join(message["content"] for message in messages if message["role"] == "system")
    parts = [f"<|im_start|>system\n{system}<|im_end|>\n"]
    parts += [
        f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
        for message in messages
        if message["role"] != "system"
    ]
    return "".join(parts) + "<|im_start|>assistant\n"


def test_to_webllm_refuses_tool_calls() -> None:
    payload = {"messages": [], "think": False, "options": {}, "tools": [{"type": "function"}]}
    with pytest.raises(ValueError, match="tool calls"):
        to_webllm(payload)


@pytest.mark.parametrize(
    ("reply", "error", "stop_reason", "calls"),
    [
        # Обрыв по max_tokens при T=0 повторился бы так же: второго вызова нет
        (webllm_reply('{"changes": [', "length"), "reply_truncated", "invalid_output", 1),
        ({"status": "timeout", "ttft_ms": None, "content": "", "tokens": 0}, "timeout", "timeout", 1),
    ],
)
def test_browser_reply_becomes_step_outcome(reply: dict, error: str, stop_reason: str, calls: int) -> None:
    wait = ScriptedWait(reply, reply)
    demo = browser_demo(BrowserClient(wait, None))
    upload(demo, "Марина: Цена 12600 за штуку.")
    demo.advance()
    step = next(entry["step"] for entry in demo.job.log if entry["type"] == "chunk_done")
    assert (step["stages"]["extract"]["error"], step["stop_reason"]) == (error, stop_reason)
    assert len(wait.requests) == calls


def test_browser_reply_counts_reach_trace() -> None:
    wait = ScriptedWait(webllm_reply('{"changes": [], "issues": []}'))
    demo = browser_demo(BrowserClient(wait, None))
    upload(demo, "Марина: Цена 12600 за штуку.")
    demo.advance()
    (record,) = [record for record in demo.job.replay.tracer.records if record["kind"] == "llm"]
    assert (record["tokens_in"], record["tokens_out"], record["ttft_ms"]) == (120, 30, 40.0)


def test_cancelled_generation_stops_job_before_next_chunk() -> None:
    wait = ScriptedWait({"status": "cancelled"})
    demo = browser_demo(BrowserClient(wait, None))
    upload(demo)
    demo.advance()
    assert [entry["type"] for entry in demo.job.log] == ["chunk_start", "model_start", "model_end", "cancelled"]
    assert demo.job.status == "cancelled"
    assert not demo.advance()
    assert len(wait.requests) == 1


def run_wasm_check(*args: str, cwd: str = str(REPO_ROOT)) -> dict:
    """tests/wasm_check.py в отдельном процессе: ограничения Pyodide не трогают процесс pytest."""
    script = REPO_ROOT / "tests" / "wasm_check.py"
    done = subprocess.run(
        [sys.executable, "-I", str(script), "--root", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        cwd=cwd,
        check=False,
    )
    if done.returncode != 0:
        raise AssertionError(done.stderr)
    return json.loads(done.stdout)


def test_recorded_samples_replay_without_threads_and_missing_modules() -> None:
    # Главная проверка "тот же код": под ограничениями Pyodide раннер inline на записанных
    # ответах модели дает те же predictions, что прогон КТ-4, по каждому кейсу-примеру
    result = run_wasm_check()
    assert result["replay"] == {"T-WOR-14": None, "T-WOR-23": None, "T-CRM-02": None}
    assert result["stubs"] == ["tokenizers", "ollama", "httpx"]
    assert result["journal"][-1] == "done"
