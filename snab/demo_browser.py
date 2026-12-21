"""Живой режим в браузере посетителя: тот же разбор B1.1 (snab/demo_job.py) в Pyodide, модель в WebLLM.

Страница демо грузит этот код и его зависимости из demo/py/snab.zip в воркер Pyodide. Python
остается синхронным: BrowserClient переводит запрос Ollama в запрос WebLLM, отдает его странице
через функцию wait и ждет ответ (в воркере это Atomics.wait на общем буфере), а ответ WebLLM
переводит обратно в словарь формы Ollama. Проверка цитат, гейт полномочий, сведение и запись
в MockCrm идут тем же кодом, что в раннере и на сервере. Раннер работает без потоков (inline):
дедлайн куска держат таймауты вызовов модели, бюджет у видеокарты посетителя больше, чем в eval.
"""

import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from http import HTTPStatus

from snab.demo_job import (
    ACTIVE_STATUSES,
    SYSTEM_LABEL,
    ApiError,
    DemoConfig,
    Job,
    JobCancelledError,
    build_job,
    cancel_job,
    case_options,
    decide,
    job_steps,
    job_summary,
    read_upload,
    undo,
)
from snab.systems.llm import TRUNCATED_REPLY, ModelTimeoutError
from snab.tokens import render_prompt
from snab.tools import DEFAULT_BUDGET

# Слабая видеокарта читает промпт 7k токенов дольше Ollama на ноутбуке: в eval 90 и 180 с
BROWSER_BUDGET = replace(DEFAULT_BUDGET, model_timeout_s=240.0, episode_timeout_s=540.0)
JOB_ROUTE = re.compile(r"^api/jobs/(?P<job>[0-9a-f]+)/(?P<action>decide|undo)$")
REPLY_OK = "ok"
REPLY_TIMEOUT = "timeout"
REPLY_CANCELLED = "cancelled"
STOP_REPLY = "stop"
SYSTEM_SUFFIX = "\n\n"


class BrowserModelError(Exception):
    """Движок модели в браузере ответил ошибкой: потеря видеокарты, переполнение буфера ответа."""


def to_webllm(payload: dict) -> dict:
    """Запрос Ollama /api/chat -> запрос WebLLM chat.completions со стримом и той же JSON-схемой.

    num_ctx в запросе WebLLM не задается: окно задает движок при загрузке модели (models.js).
    """
    if payload.get("tools"):
        raise ValueError("tool calls are not supported by the browser engine: only B1.1 runs here")
    if payload["think"]:
        raise ValueError("thinking is off in B1.1: the browser engine runs only B1.1")
    options = payload["options"]
    # Промпт должен совпасть с промптом Ollama (render_prompt в snab/tokens.py) до токена. Шаблон WebLLM
    # ставит системный промпт без пустой строки перед <|im_end|>, Ollama - с ней, поэтому она добавлена.
    # enable_thinking=False не передаем: с ним WebLLM вставляет пустой <think></think> перед ответом,
    # которого у Ollama для 2507-Instruct нет; без флага думать модели не дает JSON-схема
    messages = [
        {**message, "content": message["content"] + SYSTEM_SUFFIX} if message["role"] == "system" else message
        for message in payload["messages"]
    ]
    request = {
        "messages": messages,
        "temperature": options["temperature"],
        "seed": options["seed"],
        "max_tokens": options["num_predict"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if "format" in payload:
        # Аналог format=schema Ollama: xgrammar в WebLLM держит ответ в той же схеме pydantic
        request["response_format"] = {"type": "json_object", "schema": json.dumps(payload["format"])}
    return request


def from_webllm(reply: dict) -> dict:
    """Ответ воркера WebLLM -> словарь формы Ollama, который читают LlmSystem.chat и llm_step."""
    usage = reply["usage"]
    return {
        "model": reply["model"],
        "message": {"role": "assistant", "content": reply["content"], "tool_calls": None},
        "done": True,
        # Обрыв по max_tokens: тогда ask не повторяет вызов, как с num_predict в Ollama
        "done_reason": TRUNCATED_REPLY if reply["finish_reason"] == TRUNCATED_REPLY else STOP_REPLY,
        "prompt_eval_count": usage["prompt_tokens"],
        "eval_count": usage["completion_tokens"],
        "ttft_ms": reply["ttft_ms"],
    }


@dataclass(frozen=True)
class BrowserClient:
    """Клиент с интерфейсом OllamaClient поверх функции wait(запрос JSON, таймаут) -> ответ JSON.

    В воркере wait отдает запрос воркеру WebLLM и ждет ответ на общем буфере; в тестах - подделка.
    """

    wait: Callable[[str, float], str]
    digest: str | None

    def chat(self, payload: dict, timeout_s: float) -> dict:
        """Вызов модели не дольше timeout_s; таймаут - ModelTimeoutError с тем, что успело прийти."""
        reply = json.loads(self.wait(json.dumps(to_webllm(payload), ensure_ascii=False), timeout_s))
        status = reply["status"]
        if status == REPLY_TIMEOUT:
            raise ModelTimeoutError(timeout_s, reply["ttft_ms"], reply["content"], reply["tokens"])
        if status == REPLY_CANCELLED:
            raise JobCancelledError("generation interrupted by the purchaser")
        if status != REPLY_OK:
            raise BrowserModelError(reply["message"])
        return from_webllm(reply)

    def model_digest(self, model: str) -> str | None:
        """Ревизия весов модели в браузере: commit репозитория на Hugging Face."""
        return self.digest


def browser_count_tokens(count_text: Callable[[str], int]) -> Callable[[str, list[dict], list[dict] | None], int]:
    """Счетчик токенов текста токенизатором модели -> счетчик промпта по шаблону qwen3, как у Ollama."""

    def count_tokens(model: str, messages: list[dict], tool_schemas: list[dict] | None) -> int:
        return count_text(render_prompt(messages, tool_schemas))

    return count_tokens


@dataclass
class BrowserDemo:
    """Состояние живого режима в воркере: кейсы карточек, конфиг модели и текущий разбор."""

    config: DemoConfig
    cases: dict[str, dict]
    job: Job | None = None
    steps: Iterator[int] | None = None

    def health(self) -> dict:
        """Режим, система, модель в браузере, лимит шага и карточки для выбора."""
        return {
            "mode": "browser",
            "system": SYSTEM_LABEL,
            "model": self.config.model,
            "episode_timeout_s": self.config.budget.episode_timeout_s,
            "cases": case_options(self.cases),
        }

    def start_job(self, body: dict) -> dict:
        """Новый разбор; разбор, который ждал решения, отменяется. Шаги идут в advance."""
        text, case_id = read_upload(body, self.cases)
        if self.job is not None and self.job.status == "running":
            raise ApiError(HTTPStatus.CONFLICT, "busy", "Идет разбор другого файла: дождитесь его конца")
        job = build_job(text, self.cases[case_id], self.config)
        if self.job is not None and self.job.status in ACTIVE_STATUSES:
            cancel_job(self.job)
        self.job, self.steps = job, job_steps(job)
        return job_summary(job, case_id, self.cases[case_id])

    def advance(self) -> bool:
        """Куски разбора до следующего ожидания решения или до конца; False - шагать сейчас нечего."""
        job = self.job
        if job is None or job.awaiting or job.status not in ACTIVE_STATUSES:
            return False
        next(self.steps, None)
        return True

    def find_job(self, job_id: str) -> Job:
        """Текущий разбор по id или ApiError: старый разбор после новой загрузки не найден."""
        if self.job is None or self.job.id != job_id:
            raise ApiError(HTTPStatus.NOT_FOUND, "unknown_job", "Разбор не найден: загрузите файл заново")
        return self.job

    def route(self, path: str, body: str) -> str:
        """Ручка api/* страницы -> JSON {status, payload}; журнал разбора страница читает сама из on_append."""
        try:
            status, payload = self.answer(path, json.loads(body) if body else {})
        except ApiError as error:
            # Тело ошибки как у сервера живого режима: страница читает error.code и error.message
            status, payload = error.status, {"error": {"code": error.code, "message": error.message}}
        return json.dumps({"status": int(status), "payload": payload}, ensure_ascii=False)

    def answer(self, path: str, body: dict) -> tuple[int, dict]:
        """GET api/health, POST api/jobs, api/jobs/{id}/decide и api/jobs/{id}/undo."""
        if path == "api/health":
            return HTTPStatus.OK, self.health()
        if path == "api/jobs":
            return HTTPStatus.CREATED, self.start_job(body)
        match = JOB_ROUTE.match(path)
        if match is None:
            raise ApiError(HTTPStatus.NOT_FOUND, "not_found", "Нет такой ручки")
        job = self.find_job(match["job"])
        if match["action"] == "decide":
            return HTTPStatus.OK, decide(job, str(body.get("proposal_id")), str(body.get("decision")))
        return HTTPStatus.OK, undo(job, str(body.get("change_id")))


def boot(
    cases_json: str,
    wait: Callable[[str, float], str],
    count_text: Callable[[str], int],
    post: Callable[[str], None],
    model: str,
    digest: str | None,
) -> BrowserDemo:
    """Функции воркера и карточки примеров -> живой режим на модели браузера; записи журнала уходят в post."""
    config = DemoConfig(
        client=BrowserClient(wait, digest),
        count_tokens=browser_count_tokens(count_text),
        budget=BROWSER_BUDGET,
        inline=True,
        model=model,
        on_append=lambda record: post(json.dumps(record, ensure_ascii=False)),
    )
    return BrowserDemo(config, json.loads(cases_json))
