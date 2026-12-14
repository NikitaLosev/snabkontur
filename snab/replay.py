"""Повтор прогона без модели: python -m snab.replay runs/<прогон> [--case ID ...] [--repeat 1].

Система заново проходит записанные кейсы, а вместо Ollama ей отвечает ReplayClient: он
отдает выходы модели из trace.jsonl по порядку и сверяет промпт каждого вызова с записанным
по prompt_hash, а format, tools и options - по args.payload_hash. В трейсах КТ-4 payload_hash
еще нет: там смену параметров генерации видно только по describe() против meta.json. Токены промпта
тоже берутся из записи (args.prompt_tokens), поэтому GGUF модели и токенизатор не нужны, а
решение о переполнении окна то же, что в прогоне. Полученная строка predictions сравнивается
с записанной. Так видно, что прогон воспроизводится кодом без модели, а при расхождении - на
каком шаге и в каком ключе. trace.jsonl и predictions читаются и из сжатых .gz.
Эпизод, который в прогоне оборвал таймаут куска раннера, без модели не повторить: система
не вернула шагов, и записанных ответов нет. Такой кейс не повторяется, а получает свой итог.
Код выхода 1, если хоть один кейс разошелся, 2 - если кейса или повтора нет в прогоне или в
трейсе нет prompt_tokens, 3 - если расхождений нет, но часть кейсов не воспроизводится из-за
таймаута куска, 4 - если кейсы совпали, но describe() системы отличается от meta.json:
версия, схема, промпты или параметры генерации; ключ, которого нет в meta.json, тоже отличие.
"""

import argparse
import json
import logging
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from snab.contracts import REPO_ROOT
from snab.jsonl import read_jsonl
from snab.run import CaseReplay, file_sha256, read_cases
from snab.systems import SYSTEMS, System
from snab.systems.llm import payload_hash, sha256_text

logger = logging.getLogger(__name__)

TRACE_FILE = "trace.jsonl"
META_FILE = "meta.json"
# Вызов, который chat отклонил до клиента по окну контекста, в Ollama не уходил
NOT_SENT_ERROR = "context_overflow"
TIMEOUT_ERROR = "timeout"
# Ключи describe(), по которым код системы мог разойтись с прогоном
DESCRIBE_KEYS = ("system_version", "schema_sha256", "prompt_hashes", "temperature", "seed", "num_ctx", "num_predict")
DIVERGED_EXIT = 1
BAD_INPUT_EXIT = 2
UNREPLAYABLE_EXIT = 3
SYSTEM_CHANGED_EXIT = 4


class PromptDivergenceError(Exception):
    """Система отправила не тот промпт или лишний вызов: дальше записанные ответы не подходят."""


class ReplayClient:
    """Клиент с интерфейсом OllamaClient и счетчик токенов: записанные вызовы модели одного кейса и повтора.

    Система считает токены перед каждым вызовом, и count_tokens отдает записанный prompt_tokens
    очередного вызова, в том числе отклоненного по окну. chat отдает ответы только тех вызовов,
    что ушли в Ollama. Раннер превращает любое исключение системы в статус шага, поэтому первое
    расхождение сохраняется в divergence, а не только выбрасывается.
    """

    def __init__(self, llm_records: list[dict], digest: str | None) -> None:
        self.counted = deque(llm_records)
        self.pending = deque(record for record in llm_records if record["error"] != NOT_SENT_ERROR)
        self.digest = digest
        self.divergence = None

    def count_tokens(self, model: str, messages: list[dict], tool_schemas: list[dict] | None) -> int:
        """Записанный prompt_tokens очередного вызова, если промпт совпал с записью."""
        record = self.next_record(self.counted)
        if sha256_text(json.dumps(messages, ensure_ascii=False)) != record["prompt_hash"]:
            # Тот же текст при другом хэше значит, что испорчена сама запись трейса
            where = first_difference(json.loads(record["prompt"]), messages) or "prompt_hash при том же тексте"
            self.diverge(f"шаг {record['step']} ({record['name']}): промпт отличается в {where}")
        return record["args"]["prompt_tokens"]

    def chat(self, payload: dict, timeout_s: float) -> dict:
        """Следующий записанный ответ, если format, tools и options совпали с записью; таймаут повторяется."""
        record = self.next_record(self.pending)
        recorded_hash = record["args"].get("payload_hash")
        if recorded_hash is not None and payload_hash(payload) != recorded_hash:
            self.diverge(f"шаг {record['step']} ({record['name']}): format, tools или options отличаются от записи")
        if record["error"] == TIMEOUT_ERROR:
            raise TimeoutError(f"recorded timeout at step {record['step']}")
        return {
            "message": recorded_message(record["output"]),
            "prompt_eval_count": record["tokens_in"],
            "eval_count": record["tokens_out"],
            "ttft_ms": record["ttft_ms"],
        }

    def next_record(self, queue: deque) -> dict:
        """Следующая запись очереди; после расхождения и при пустой очереди система останавливается."""
        if self.divergence is not None:
            raise PromptDivergenceError(self.divergence)
        if not queue:
            self.diverge("лишний вызов модели: записанные вызовы кончились")
        return queue.popleft()

    def model_digest(self, model: str) -> str | None:
        """Digest модели из meta.json прогона."""
        return self.digest

    def diverge(self, message: str) -> None:
        """Запоминает первое расхождение и останавливает систему."""
        self.divergence = message
        raise PromptDivergenceError(message)


@dataclass(frozen=True)
class CaseCheck:
    """Итог повтора кейса: None в divergence и unreplayable - промпты и predictions совпали."""

    case_id: str
    repeat: int
    divergence: str | None
    unreplayable: str | None = None


def recorded_message(output: str | None) -> dict:
    """Выход модели из трейса -> сообщение /api/chat.

    llm_step пишет вызовы инструментов JSON-списком объектов с ключом function, а текстовый
    ответ как есть; текст вида "[ремни] ..." остается текстом.
    """
    try:
        calls = json.loads(output or "")
    except json.JSONDecodeError:
        calls = None
    if isinstance(calls, list) and calls and all(isinstance(call, dict) and "function" in call for call in calls):
        return {"role": "assistant", "content": "", "tool_calls": calls}
    return {"role": "assistant", "content": output or "", "tool_calls": None}


def first_difference(expected: object, actual: object, path: str = "") -> str | None:
    """Две JSON-структуры -> путь к первому различию вида gold.proposals[0].operations или None."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in [*expected, *(key for key in actual if key not in expected)]:
            key_path = f"{path}.{key}" if path else str(key)
            if key not in expected or key not in actual:
                return key_path
            found = first_difference(expected[key], actual[key], key_path)
            if found is not None:
                return found
        return None
    if isinstance(expected, list) and isinstance(actual, list):
        for index, (left, right) in enumerate(zip(expected, actual, strict=False)):
            found = first_difference(left, right, f"{path}[{index}]")
            if found is not None:
                return found
        return None if len(expected) == len(actual) else f"{path}[{min(len(expected), len(actual))}]"
    return None if expected == actual else path or "<корень>"


def predictions_path(run_dir: Path, meta: dict, repeat: int) -> Path:
    """Файл predictions повтора: суффикс -r<k> раннер ставит только при нескольких повторах."""
    return run_dir / ("predictions.jsonl" if meta["repeat"] == 1 else f"predictions-r{repeat}.jsonl")


def build_replay_system(meta: dict, client: ReplayClient) -> System:
    """Система прогона по meta.json; у B0 без модели клиента нет, у LLM токены считает client."""
    factory = SYSTEMS[meta["system"]]
    return factory() if meta["model"] is None else factory(client=client, count_tokens=client.count_tokens)


def find_runner_timeout(records: list[dict]) -> str | None:
    """Записи кейса -> итог для первого эпизода, оборванного таймаутом куска раннера, или None.

    Таймаут модели пишется вызовом llm с ошибкой и повторяется; у таймаута куска вызовов нет.
    """
    llm_parents = {record["parent_step"] for record in records if record["kind"] == "llm"}
    for record in records:
        if (
            record["kind"] == "system"
            and record["parent_step"] is None
            and record["error"] == TIMEOUT_ERROR
            and record["step"] not in llm_parents
        ):
            return f"эпизод {record['episode']}: в прогоне таймаут куска, без модели не воспроизводится"
    return None


def check_prompt_tokens(llm_records: list[dict]) -> None:
    """Без записанного prompt_tokens повтор пришлось бы считать токенизатором модели: такой трейс не годится."""
    for record in llm_records:
        if "prompt_tokens" not in record["args"]:
            raise ValueError(
                f"{record['case_id']} r{record['repeat']} step {record['step']}: no args.prompt_tokens in trace, "
                "replay without the model needs the recorded token count (traces written before KT-4 lack it)"
            )


def replay_case(case: dict, records: list[dict], recorded_row: dict, meta: dict, inline: bool = False) -> str | None:
    """Кейс и его записи трейса одного повтора -> описание первого расхождения или None.

    inline - раннер без потоков, как в браузерном живом режиме на Pyodide.
    """
    llm_records = [record for record in records if record["kind"] == "llm"]
    check_prompt_tokens(llm_records)
    client = ReplayClient(llm_records, meta.get("model_digest"))
    replay = CaseReplay(
        case, build_replay_system(meta, client), records[0]["run_id"], records[0]["repeat"], inline=inline
    )
    # Через JSON, как раннер пишет predictions: кортежи становятся списками
    row = json.loads(json.dumps(replay.run(), ensure_ascii=False))
    if client.divergence is not None:
        return client.divergence
    if client.counted:
        record = client.counted[0]
        return f"шаг {record['step']} ({record['name']}): записанный вызов модели не повторился"
    key = first_difference(recorded_row, row)
    return None if key is None else f"predictions отличаются в {key}"


def check_dataset(meta: dict) -> Path:
    """Путь набора прогона; измененный с тех пор набор объясняет расхождения, поэтому о нем предупреждаем."""
    dataset = REPO_ROOT / meta["dataset"]
    if file_sha256(dataset) != meta["dataset_sha256_lf"]:
        logger.warning("%s changed since the run: sha256 differs from meta.json", meta["dataset"])
    return dataset


def check_system(meta: dict) -> list[str]:
    """Ключи describe(), в которых код системы разошелся с meta.json прогона: путь к различию и значения."""
    described = build_replay_system(meta, ReplayClient([], meta.get("model_digest"))).describe()
    changes = []
    for key in DESCRIBE_KEYS:
        recorded, current = meta.get(key), described.get(key)
        where = first_difference(recorded, current, key)
        if where is None:
            continue
        # Хэши промптов вложены: путь к ключу понятнее пары словарей
        changes.append(where if isinstance(current, dict) else f"{where}: в meta.json {recorded}, в коде {current}")
    return changes


def check_case(case: dict, records: list[dict], recorded_row: dict, meta: dict) -> CaseCheck:
    """Кейс и его записи одного повтора -> итог: таймаут куска не повторяется, остальное повторяется."""
    repeat = records[0]["repeat"]
    unreplayable = find_runner_timeout(records)
    if unreplayable is not None:
        return CaseCheck(case["id"], repeat, None, unreplayable)
    return CaseCheck(case["id"], repeat, replay_case(case, records, recorded_row, meta))


def replay_run(run_dir: Path, case_ids: list[str] | None, repeat: int) -> tuple[list[CaseCheck], list[str]]:
    """Папка прогона, кейсы и номер повтора -> итог по каждому кейсу и расхождения describe() с meta.json."""
    meta = json.loads((run_dir / META_FILE).read_text(encoding="utf-8"))
    if not 1 <= repeat <= meta["repeat"]:
        raise ValueError(f"repeat {repeat} is out of 1..{meta['repeat']} for {run_dir}")
    wanted = case_ids or meta["selected_case_ids"]
    unknown = set(wanted) - set(meta["selected_case_ids"])
    if unknown:
        raise ValueError(f"cases not in run {run_dir}: {sorted(unknown)}")
    cases = {case["id"]: case for case in read_cases(check_dataset(meta))}
    system_changes = check_system(meta)
    rows = {row["id"]: row for row in read_jsonl(predictions_path(run_dir, meta, repeat))}
    records = [record for record in read_jsonl(run_dir / TRACE_FILE) if record["repeat"] == repeat]
    checks = [
        check_case(cases[case_id], [record for record in records if record["case_id"] == case_id], rows[case_id], meta)
        for case_id in wanted
    ]
    return checks, system_changes


def format_verdict(check: CaseCheck) -> str:
    """Итог кейса -> строка вывода CLI."""
    if check.unreplayable is not None:
        return check.unreplayable
    return "совпало" if check.divergence is None else f"расходится: {check.divergence}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Аргументы CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="папка прогона с trace.jsonl, meta.json и predictions (или .gz)")
    parser.add_argument("--case", nargs="+", dest="cases", help="ID кейсов, по умолчанию все кейсы прогона")
    parser.add_argument("--repeat", type=int, default=1, help="номер повтора при --repeat > 1 у прогона")
    return parser.parse_args(argv)


def exit_code(checks: list[CaseCheck], system_changes: list[str]) -> int:
    """Итоги кейсов и расхождения describe() -> код выхода CLI: расхождение кейса важнее остального."""
    if any(check.divergence is not None for check in checks):
        return DIVERGED_EXIT
    if system_changes:
        return SYSTEM_CHANGED_EXIT
    return UNREPLAYABLE_EXIT if any(check.unreplayable is not None for check in checks) else 0


def main(argv: list[str] | None = None) -> int:
    """Повтор кейсов и итог по каждому: совпало или первое расхождение."""
    logging.basicConfig(format="%(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        checks, system_changes = replay_run(args.run_dir, args.cases, args.repeat)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return BAD_INPUT_EXIT
    for check in checks:
        print(f"{check.case_id} r{check.repeat}: {format_verdict(check)}")
    for where in system_changes:
        print(f"система изменилась после прогона: {where}")
    return exit_code(checks, system_changes)


if __name__ == "__main__":
    sys.exit(main())
