"""Живой режим демо: python -m snab.demo_server --port 8765, страница на http://localhost:8765.

Сервер отдает demo/ (index.html, data.js, samples/) и ручки /api/*. Разбор файла, B1.1, MockCrm
и решения закупщика - общий код snab/demo_job.py, тот же, что идет в браузере. Здесь только
транспорт: поток разбора на каждый файл, дедлайн куска раннера и long-poll журнала, по которому
страница узнает ход разбора. Слушает только 127.0.0.1, разбор один за раз: GPU один.
"""

import argparse
import json
import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import ollama

from demo.build import CASES_PATH, SAMPLES, read_jsonl
from snab.contracts import REPO_ROOT
from snab.demo_job import (
    ACTIVE_STATUSES,
    MAX_BYTES,
    SYSTEM_LABEL,
    ApiError,
    DemoConfig,
    Job,
    build_job,
    cancel_job,
    case_options,
    decide,
    job_steps,
    job_summary,
    read_upload,
    undo,
)
from snab.logs import STEP_LOGGER

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEMO_DIR = REPO_ROOT / "demo"
# JSON с текстом файла: кириллица идет без экранирования, запас на кавычки и переводы строк
MAX_BODY = 4 * MAX_BYTES
JOB_PATH = re.compile(r"^/api/jobs/(?P<job>[0-9a-f]+)(?P<action>/decide|/undo)?$")


def load_cases(path: Path = CASES_PATH) -> dict[str, dict]:
    """Кейсы примеров из набора -> только то, что можно отдать системе: карточки и реестр полномочий."""
    cases = {case["id"]: case for case in read_jsonl(path) if case["id"] in SAMPLES}
    missing = sorted(set(SAMPLES) - set(cases))
    if missing:
        raise ValueError(f"sample cases not found in {path}: {', '.join(missing)}")
    return {
        case_id: {
            "initial_state": cases[case_id]["input"]["initial_state"],
            "authority_registry": cases[case_id]["input"].get("authority_registry", {}),
        }
        for case_id in SAMPLES
    }


def run_job(job: Job) -> None:
    """Все куски по порядку в потоке разбора; кусок с правками ждет решения закупщика на job.cond."""
    for _ in job_steps(job):
        with job.cond:
            job.cond.wait_for(lambda: not job.awaiting or job.cancelled)


@dataclass
class Demo:
    """Состояние сервера: кейсы карточек, конфиг модели и разборы; активный разбор один."""

    config: DemoConfig
    cases: dict[str, dict]
    jobs: dict[str, Job] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def health(self) -> dict:
        """Режим, система, модель, отвечает ли Ollama и карточки для выбора."""
        return {
            "mode": "live",
            "system": SYSTEM_LABEL,
            "model": self.config.model,
            "episode_timeout_s": self.config.budget.episode_timeout_s,
            "ollama": ollama_available(self.config),
            "cases": case_options(self.cases),
        }

    def start_job(self, body: dict) -> dict:
        """Новый разбор; идущий вызов модели не прерывается, ждущий решения разбор отменяется."""
        text, case_id = read_upload(body, self.cases)
        with self.lock:
            active = [job for job in self.jobs.values() if job.status in ACTIVE_STATUSES]
            if any(job.status == "running" for job in active):
                raise ApiError(HTTPStatus.CONFLICT, "busy", "Идет разбор другого файла: дождитесь его конца")
            job = build_job(text, self.cases[case_id], self.config)
            for waiting in active:
                cancel_job(waiting)
            self.jobs[job.id] = job
        threading.Thread(target=run_job, args=(job,), daemon=True, name=f"job-{job.id}").start()
        return job_summary(job, case_id, self.cases[case_id])

    def job(self, job_id: str) -> Job:
        """Разбор по id или ApiError."""
        job = self.jobs.get(job_id)
        if job is None:
            raise ApiError(HTTPStatus.NOT_FOUND, "unknown_job", "Разбор не найден: загрузите файл заново")
        return job


def ollama_available(config: DemoConfig) -> bool:
    """Отвечает ли Ollama и есть ли в нем модель: запрос /api/tags, без генерации."""
    try:
        return config.client.model_digest(config.model) is not None
    except (ConnectionError, httpx.HTTPError, ollama.ResponseError) as error:
        logger.warning("ollama is not available: %s", error)
        return False


def read_log(job: Job, after: int, timeout_s: float) -> dict:
    """Записи журнала после seq after; без новых записей ждем до timeout_s и отдаем пустой список."""
    with job.cond:
        job.cond.wait_for(lambda: len(job.log) > after, timeout_s)
        return {"status": job.status, "log": job.log[after:]}


class DemoHandler(SimpleHTTPRequestHandler):
    """Статика из demo/ и ручки /api/*; путь вне demo/ SimpleHTTPRequestHandler не отдает."""

    server: "DemoServer"

    def do_GET(self) -> None:  # noqa: N802 - имя задает http.server
        url = urlsplit(self.path)
        if not url.path.startswith("/api/"):
            super().do_GET()
            return
        self.answer(lambda: self.route_get(url.path, parse_qs(url.query)))

    def do_POST(self) -> None:  # noqa: N802 - имя задает http.server
        self.answer(lambda: self.route_post(urlsplit(self.path).path, self.read_json()))

    def route_get(self, path: str, query: dict[str, list[str]]) -> tuple[HTTPStatus, dict]:
        """GET /api/health и long-poll GET /api/jobs/{id}?after=N."""
        demo = self.server.demo
        if path == "/api/health":
            return HTTPStatus.OK, demo.health()
        match = JOB_PATH.match(path)
        if match is None or match["action"]:
            raise ApiError(HTTPStatus.NOT_FOUND, "not_found", "Нет такой ручки")
        after = query.get("after", ["0"])[0]
        if not after.isdigit():
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request", "after - номер записи журнала")
        return HTTPStatus.OK, read_log(demo.job(match["job"]), int(after), demo.config.poll_timeout_s)

    def route_post(self, path: str, body: dict) -> tuple[HTTPStatus, dict]:
        """POST /api/jobs, /api/jobs/{id}/decide, /api/jobs/{id}/undo."""
        demo = self.server.demo
        if path == "/api/jobs":
            return HTTPStatus.CREATED, demo.start_job(body)
        match = JOB_PATH.match(path)
        if match is None or not match["action"]:
            raise ApiError(HTTPStatus.NOT_FOUND, "not_found", "Нет такой ручки")
        job = demo.job(match["job"])
        if match["action"] == "/decide":
            return HTTPStatus.OK, decide(job, str(body.get("proposal_id")), str(body.get("decision")))
        return HTTPStatus.OK, undo(job, str(body.get("change_id")))

    def read_json(self) -> dict:
        """Тело запроса -> JSON-объект; слишком большое или не JSON - ApiError."""
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "too_large", "Файл больше 64 КБ")
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_json", "Тело запроса - не JSON в UTF-8") from error
        if not isinstance(body, dict):
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_json", "Тело запроса - JSON-объект")
        return body

    def answer(self, route: Callable[[], tuple[HTTPStatus, dict]]) -> None:
        """Ответ ручки JSON; ApiError - статус и {"error": {code, message}}."""
        try:
            status, payload = route()
        except ApiError as error:
            status, payload = error.status, {"error": {"code": error.code, "message": error.message}}
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - сигнатура http.server
        logger.debug(format, *args)


class DemoServer(ThreadingHTTPServer):
    """ThreadingHTTPServer с состоянием демо для обработчиков."""

    daemon_threads = True

    def __init__(self, port: int, demo: Demo) -> None:
        super().__init__((HOST, port), partial(DemoHandler, directory=str(DEMO_DIR)))
        self.demo = demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # Шаги трейса раннер пишет в лог прогона; в консоли демо они заслонили бы адрес и ошибки
    logging.getLogger(STEP_LOGGER).setLevel(logging.WARNING)
    args = parse_args()
    server = DemoServer(args.port, Demo(DemoConfig(), load_cases()))
    print(f"Живой режим демо: http://localhost:{server.server_port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
