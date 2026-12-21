"""Код браузерного живого режима под ограничениями Pyodide на CPython: python -m tests.wasm_check.

Запускается тестом в отдельном процессе: импорт разрешен только из stdlib без модулей, которых
нет в Pyodide, из pydantic с зависимостями и из snab; потоки не стартуют. Потом заглушки
snab.wasm, повтор записанных кейсов-примеров раннером inline и полный разбор файла в BrowserDemo.
Печатает JSON с итогом: расхождение повтора по кейсам и журнал разбора.
С --root DIR --imports-only импортирует snab.demo_browser из распакованного бандла и печатает,
откуда пришли модули snab: так проверяется, что в snab.zip есть все, что нужно воркеру.
"""

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from importlib.abc import MetaPathFinder

PYODIDE_PACKAGES = {"pydantic", "pydantic_core", "typing_extensions", "annotated_types", "typing_inspection"}
OWN_PACKAGES = {"snab", "snab_eval_score", "tests"}
# Есть в sys.stdlib_module_names CPython, но нет в Pyodide
MISSING_STDLIB = {"resource", "_multiprocessing"}
SYSCONFIG_DATA = "_sysconfigdata"
SAMPLE_CASES = ("T-WOR-14", "T-WOR-23", "T-CRM-02")
RUN = "runs/kt4-test-llm_single"
# Карточки примеров, которые страница отдает воркеру: python -m demo.build_browser
CASES_FILE = "demo/py/cases.json"
REPEAT = 1
SAMPLE_TEXT = "Марина: По P-T714 договорились по 12600 рублей за штуку.\nПоставщик: Подтверждаю."
EMPTY_REPLY = {
    "status": "ok",
    "content": '{"changes": [], "issues": []}',
    "finish_reason": "stop",
    "usage": {"prompt_tokens": 100, "completion_tokens": 10},
    "ttft_ms": 5.0,
    "model": "browser-model",
}


class PyodideOnlyFinder(MetaPathFinder):
    """Импорт модуля, которого не будет в Pyodide, падает так же, как в браузере."""

    def find_spec(self, name: str, path: object, target: object = None) -> None:
        top = name.split(".")[0]
        # _sysconfigdata_* - stdlib с именем платформы, его нет в sys.stdlib_module_names
        stdlib = top in sys.stdlib_module_names or top.startswith(SYSCONFIG_DATA)
        allowed = top in PYODIDE_PACKAGES or top in OWN_PACKAGES or stdlib
        if top in MISSING_STDLIB or not allowed:
            raise ModuleNotFoundError(f"{name} is not available in Pyodide")


def no_threads(*args: object, **kwargs: object) -> None:
    raise RuntimeError("can't start new thread: Pyodide has no threads")


def restrict_to_pyodide() -> None:
    """Запрет импорта вне Pyodide и запуска потоков до первого импорта snab."""
    sys.meta_path.insert(0, PyodideOnlyFinder())
    threading.Thread.start = no_threads
    ThreadPoolExecutor.submit = no_threads


def replay_samples() -> dict[str, str | None]:
    """Записанные кейсы-примеры раннером inline -> первое расхождение с predictions прогона по кейсу."""
    from pathlib import Path

    from snab.contracts import REPO_ROOT
    from snab.jsonl import read_jsonl
    from snab.replay import TRACE_FILE, predictions_path, replay_case
    from snab.run import read_cases

    run_dir = REPO_ROOT / RUN
    meta = json.loads(Path(run_dir / "meta.json").read_text(encoding="utf-8"))
    cases = {case["id"]: case for case in read_cases(REPO_ROOT / meta["dataset"])}
    rows = {row["id"]: row for row in read_jsonl(predictions_path(run_dir, meta, REPEAT))}
    records = [record for record in read_jsonl(run_dir / TRACE_FILE) if record["repeat"] == REPEAT]
    return {
        case_id: replay_case(
            cases[case_id], [record for record in records if record["case_id"] == case_id], rows[case_id], meta, True
        )
        for case_id in SAMPLE_CASES
    }


def browser_journal() -> list[str]:
    """Разбор файла в BrowserDemo на подделке модели и карточках бандла -> типы записей журнала по порядку."""
    from snab.contracts import REPO_ROOT
    from snab.demo_browser import boot

    journal = []
    demo = boot(
        (REPO_ROOT / CASES_FILE).read_text(encoding="utf-8"),
        wait=lambda request, timeout_s: json.dumps(EMPTY_REPLY),
        count_text=len,
        post=lambda record: journal.append(json.loads(record)["type"]),
        model="browser-model",
        digest=None,
    )
    body = json.dumps({"filename": "чат.txt", "text": SAMPLE_TEXT, "case_id": SAMPLE_CASES[0]})
    started = json.loads(demo.route("api/jobs", body))
    if started["status"] != 201:
        raise ValueError(f"job did not start: {started}")
    demo.advance()
    return journal


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", help="корень распакованного snab.zip, первым в sys.path")
    parser.add_argument("--imports-only", action="store_true", help="только импорт snab.demo_browser")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.root:
        sys.path.insert(0, args.root)
    restrict_to_pyodide()
    from snab.wasm import install_stubs

    stubs = install_stubs()
    if args.imports_only:
        import snab.demo_browser  # noqa: F401 - проверяется сам импорт

        files = sorted(module.__file__ for name, module in sys.modules.items() if name.split(".")[0] == "snab")
        print(json.dumps({"stubs": stubs, "files": files}, ensure_ascii=False))
        return
    print(json.dumps({"stubs": stubs, "replay": replay_samples(), "journal": browser_journal()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
