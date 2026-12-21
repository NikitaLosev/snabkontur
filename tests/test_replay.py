"""Повтор прогона без модели: запись кейса на поддельном клиенте, повтор и поиск расхождений."""

import gzip
import hashlib
import json
import logging
from pathlib import Path

import pytest

from snab import tokens
from snab.replay import (
    SYSTEM_CHANGED_EXIT,
    UNREPLAYABLE_EXIT,
    first_difference,
    main,
    recorded_message,
    replay_case,
)
from snab.run import CaseReplay, file_sha256, write_jsonl
from snab.systems import SYSTEMS
from snab.systems.llm import MODEL, PROMPT_TOKEN_BUDGET

STATE = {
    "purchases": {"P-1": {"revision": 1, "fields": {"supplier": "Атлас", "title": "Ремни", "budget": "5000000.00"}}},
    "tasks": {},
}
NAMED_TEXT = "По P-1 бюджет 4 млн рублей."
# Без ID закупки в тексте S1 сначала ищет закупку инструментом
UNNAMED_TEXT = "По ремням у Атласа бюджет 4 млн рублей."
EMPTY_REPLY = json.dumps({"changes": [], "issues": []})
# Второй раунд развилки S1 без вызова инструмента: модель отвечает текстом
FOUND_REPLY = "закупка найдена"
META = {"model": MODEL, "model_digest": None}
FAKE_PROMPT_TOKENS = 100


@pytest.fixture(autouse=True)
def no_model_files(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Пустые папки вместо ~/.ollama и кэша токенизатора: повтор не должен читать GGUF."""
    empty = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(empty))
    monkeypatch.setattr(tokens, "OLLAMA_DIR", empty / ".ollama" / "models")
    monkeypatch.setattr(tokens, "CACHE_DIR", empty / ".cache")
    tokens.load_tokenizer.cache_clear()


def fake_count(model: str, messages: list[dict], tool_schemas: list[dict] | None) -> int:
    """Счетчик токенов прогона вместо токенизатора модели."""
    return FAKE_PROMPT_TOKENS


def budget_reply(event_id: str = "e1") -> str:
    """Ответ модели с новым бюджетом P-1 и дословной цитатой."""
    change = {
        "action": "set_field",
        "purchase_id": "P-1",
        "field": "budget",
        "value": "4000000.00",
        "status": "agreed",
        "evidence": [{"event_id": event_id, "quote": "бюджет 4 млн рублей"}],
    }
    return json.dumps({"changes": [change], "issues": []}, ensure_ascii=False)


SEARCH_CALL = {
    "role": "assistant",
    "content": "",
    "tool_calls": [{"function": {"name": "find_purchase", "arguments": {"query": "ремни Атлас"}}}],
}


def make_case(text: str) -> dict:
    """Кейс формата 0.1: одно сообщение и подтверждение предложения нового бюджета."""
    operation = {
        "op": "set_field",
        "purchase_id": "P-1",
        "field": "budget",
        "value": "4000000.00",
        "evidence": [{"event_id": "e1", "quote": "бюджет 4 млн рублей"}],
    }
    approve = {"id": "a1", "kind": "approve", "proposal_id": "p1", "expected_revision": {"P-1": 1}, "change_id": "c1"}
    return {
        "id": "SYN",
        "schema_version": "0.1",
        "dataset_version": "synthetic",
        "input": {
            "initial_state": STATE,
            "events": [{"id": "e1", "occurred_at": "2026-10-01T10:00:00+03:00", "text": text}],
            "user_actions": [approve],
        },
        "gold": {
            "proposals": [{"id": "p1", "based_on": {"P-1": 1}, "operations": [operation]}],
            "checks": [{"after": "a1", "expected_state": STATE}],
            "expected_issues": [],
            "forbidden_actions": [],
            "answers": [],
        },
    }


class FakeClient:
    """Отдает заготовленные ответы по очереди: строку контента, сообщение с tool_calls или исключение."""

    def __init__(self, replies: list) -> None:
        self.replies = list(replies)
        self.payloads = []

    def chat(self, payload: dict, timeout_s: float) -> dict:
        """Следующий ответ в формате /api/chat."""
        self.payloads.append(payload)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        message = reply if isinstance(reply, dict) else {"role": "assistant", "content": reply}
        return {"message": message, "prompt_eval_count": 100, "eval_count": 20, "ttft_ms": 5.0}

    def model_digest(self, model: str) -> str:
        """Фиксированный digest."""
        return "sha256:fake"


def record_case(
    case: dict, system_name: str, replies: list, repeat: int = 1, count_tokens=fake_count, client=None
) -> tuple[dict, list[dict]]:
    """Прогон кейса на поддельном клиенте -> строка predictions и трейс, как их пишет раннер."""
    system = SYSTEMS[system_name](client=client or FakeClient(replies), count_tokens=count_tokens)
    replay = CaseReplay(case, system, "run", repeat)
    row = replay.run()
    return json.loads(json.dumps(row, ensure_ascii=False)), json.loads(json.dumps(replay.tracer.records))


def llm_records(records: list[dict]) -> list[dict]:
    """Записи вызовов модели в порядке шагов."""
    return [record for record in records if record["kind"] == "llm"]


@pytest.mark.parametrize(
    ("system_name", "text", "replies"),
    [
        ("llm_single", NAMED_TEXT, [budget_reply()]),
        # Невалидный JSON и повтор: два вызова, второй промпт содержит первый ответ
        ("llm_single", NAMED_TEXT, ["не json", budget_reply()]),
        ("llm_single", NAMED_TEXT, [TimeoutError("ollama did not answer")]),
        ("agent", UNNAMED_TEXT, [SEARCH_CALL, FOUND_REPLY, budget_reply()]),
    ],
)
def test_replay_reproduces_recorded_case(system_name: str, text: str, replies: list) -> None:
    case = make_case(text)
    row, records = record_case(case, system_name, replies)
    assert replay_case(case, records, row, {**META, "system": system_name}) is None


def test_replay_matches_without_model_for_rules() -> None:
    case = make_case(NAMED_TEXT)
    replay = CaseReplay(case, SYSTEMS["rules"](), "run")
    row = json.loads(json.dumps(replay.run(), ensure_ascii=False))
    assert replay_case(case, replay.tracer.records, row, {"system": "rules", "model": None}) is None


def test_context_overflow_is_replayed_from_recorded_prompt_tokens() -> None:
    case = make_case(NAMED_TEXT)
    # Вызов, который chat отклонил по окну: в Ollama он не ушел, ответа нет
    row, records = record_case(case, "llm_single", [], count_tokens=lambda *args: PROMPT_TOKEN_BUDGET + 1)
    assert [record["error"] for record in llm_records(records)] == ["context_overflow"]
    assert replay_case(case, records, row, {**META, "system": "llm_single"}) is None


def test_lower_recorded_prompt_tokens_changes_overflow_decision() -> None:
    case = make_case(NAMED_TEXT)
    row, records = record_case(case, "llm_single", [], count_tokens=lambda *args: PROMPT_TOKEN_BUDGET + 1)
    llm_records(records)[0]["args"]["prompt_tokens"] = PROMPT_TOKEN_BUDGET
    # Под бюджетом система зовет модель, а записанного ответа у отклоненного вызова нет
    divergence = replay_case(case, records, row, {**META, "system": "llm_single"})
    assert divergence == "лишний вызов модели: записанные вызовы кончились"


def test_trace_without_prompt_tokens_is_rejected() -> None:
    case = make_case(NAMED_TEXT)
    row, records = record_case(case, "llm_single", [budget_reply()])
    del llm_records(records)[0]["args"]["prompt_tokens"]
    with pytest.raises(ValueError, match="no args.prompt_tokens in trace"):
        replay_case(case, records, row, {**META, "system": "llm_single"})


def test_recorded_payload_hash_is_checked() -> None:
    case = make_case(NAMED_TEXT)
    client = FakeClient([budget_reply()])
    row, records = record_case(case, "llm_single", [], client=client)
    payload = client.payloads[0]
    parts = {"format": payload["format"], "tools": None, "options": payload["options"]}
    call = llm_records(records)[0]
    expected = hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    assert call["args"]["payload_hash"] == expected
    assert replay_case(case, records, row, {**META, "system": "llm_single"}) is None
    call["args"]["payload_hash"] = "0" * 64
    divergence = replay_case(case, records, row, {**META, "system": "llm_single"})
    assert divergence == "шаг 2 (extract): format, tools или options отличаются от записи"


def test_tampered_model_output_changes_prediction() -> None:
    case = make_case(NAMED_TEXT)
    row, records = record_case(case, "llm_single", [budget_reply()])
    llm_records(records)[0]["output"] = EMPTY_REPLY
    # Записанное предложение бюджета одно, при повторе предложений нет
    divergence = replay_case(case, records, row, {**META, "system": "llm_single"})
    assert divergence == "predictions отличаются в gold.proposals[0]"


def test_changed_source_text_is_caught_at_prompt() -> None:
    row, records = record_case(make_case(NAMED_TEXT), "llm_single", [budget_reply()])
    changed = make_case("По P-1 бюджет 4 млн рублей, срок прежний.")
    # Шаг 1 - process_episode, шаг 2 - вызов модели; текст куска лежит в JSON сообщения пользователя
    divergence = replay_case(changed, records, row, {**META, "system": "llm_single"})
    assert divergence == "шаг 2 (extract): промпт отличается в [1].content"


def test_tampered_tool_call_is_caught_at_next_prompt() -> None:
    case = make_case(UNNAMED_TEXT)
    row, records = record_case(case, "agent", [SEARCH_CALL, FOUND_REPLY, budget_reply()])
    search = llm_records(records)[0]
    search["output"] = search["output"].replace("ремни Атлас", "болты")
    divergence = replay_case(case, records, row, {**META, "system": "agent"})
    assert divergence.startswith(f"шаг {llm_records(records)[1]['step']} (search): промпт отличается в [")
    assert divergence.endswith(".tool_calls[0].function.arguments.query")


@pytest.mark.parametrize(
    ("change_calls", "expected"),
    [
        (lambda calls: calls.clear(), "лишний вызов модели: записанные вызовы кончились"),
        (
            lambda calls: calls.append(dict(calls[0], step=99)),
            "шаг 99 (extract): записанный вызов модели не повторился",
        ),
    ],
)
def test_call_count_mismatch_is_reported(change_calls, expected: str) -> None:
    case = make_case(NAMED_TEXT)
    row, records = record_case(case, "llm_single", [budget_reply()])
    calls = llm_records(records)
    change_calls(calls)
    others = [record for record in records if record["kind"] != "llm"]
    assert replay_case(case, others + calls, row, {**META, "system": "llm_single"}) == expected


@pytest.mark.parametrize(
    ("expected", "actual", "path"),
    [
        ({"a": [1, {"b": 2}]}, {"a": [1, {"b": 2}]}, None),
        ({"a": [1, {"b": 2}]}, {"a": [1, {"b": 3}]}, "a[1].b"),
        ({"a": [1, 2]}, {"a": [1]}, "a[1]"),
        ({"a": 1}, {"a": 1, "z": 2}, "z"),
        ({"a": 1, "b": 2}, {"b": 2}, "a"),
        ([{"x": 1}], [{"x": 1}, {"x": 2}], "[1]"),
        (1, 2, "<корень>"),
    ],
)
def test_first_difference_points_at_first_key(expected: object, actual: object, path: str | None) -> None:
    assert first_difference(expected, actual) == path


@pytest.mark.parametrize(
    ("output", "content", "tool_calls"),
    [
        ('{"changes": []}', '{"changes": []}', None),
        ("нет нужды в поиске", "нет нужды в поиске", None),
        (None, "", None),
        ('[{"function": {"name": "find_purchase"}}]', "", [{"function": {"name": "find_purchase"}}]),
        ("[ремни] бюджет согласован", "[ремни] бюджет согласован", None),
        ("[1, 2]", "[1, 2]", None),
    ],
)
def test_recorded_output_becomes_chat_message(output: str | None, content: str, tool_calls: list | None) -> None:
    assert recorded_message(output) == {"role": "assistant", "content": content, "tool_calls": tool_calls}


def gzip_file(path: Path) -> None:
    """Файл -> соседний .gz, исходный удаляется: так прогоны лежат в git."""
    path.with_name(path.name + ".gz").write_bytes(gzip.compress(path.read_bytes()))
    path.unlink()


def write_run(run_dir: Path, case: dict, rows: list[dict], records: list[dict], **meta_override) -> None:
    """Папка прогона из одного кейса и повторов по строке rows; путь набора абсолютный."""
    dataset = run_dir / "cases.jsonl"
    write_jsonl(dataset, [case])
    # meta.json пишет раннер из describe() системы
    described = SYSTEMS["llm_single"](client=FakeClient([]), count_tokens=fake_count).describe()
    meta = {
        **described,
        "dataset": str(dataset),
        "dataset_sha256_lf": file_sha256(dataset),
        "selected_case_ids": [case["id"]],
        "repeat": len(rows),
        **meta_override,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    if len(rows) == 1:
        write_jsonl(run_dir / "predictions.jsonl", rows)
    for repeat, row in enumerate(rows, start=1):
        if len(rows) > 1:
            write_jsonl(run_dir / f"predictions-r{repeat}.jsonl", [row])
    write_jsonl(run_dir / "trace.jsonl", records)


@pytest.mark.parametrize(("tamper", "code", "verdict"), [(False, 0, "совпало"), (True, 1, "расходится")])
def test_cli_prints_verdict_and_exit_code(tmp_path: Path, capsys, tamper: bool, code: int, verdict: str) -> None:
    case = make_case(NAMED_TEXT)
    row, records = record_case(case, "llm_single", [budget_reply()])
    if tamper:
        llm_records(records)[0]["output"] = EMPTY_REPLY
    write_run(tmp_path, case, [row], records)
    assert main([str(tmp_path)]) == code
    assert capsys.readouterr().out.startswith(f"SYN r1: {verdict}")


@pytest.mark.parametrize(
    ("argv", "message"), [(["--case", "OTHER"], "cases not in run"), (["--repeat", "2"], "repeat 2 is out of 1..1")]
)
def test_cli_rejects_unknown_case_and_repeat(tmp_path: Path, capsys, argv: list[str], message: str) -> None:
    case = make_case(NAMED_TEXT)
    row, records = record_case(case, "llm_single", [budget_reply()])
    write_run(tmp_path, case, [row], records)
    assert main([str(tmp_path), *argv]) == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(("repeat", "code", "verdict"), [(1, 0, "совпало"), (2, 1, "расходится")])
def test_cli_replays_chosen_repeat(tmp_path: Path, capsys, caplog, repeat: int, code: int, verdict: str) -> None:
    case = make_case(NAMED_TEXT)
    row1, records1 = record_case(case, "llm_single", [budget_reply()], repeat=1)
    row2, records2 = record_case(case, "llm_single", [budget_reply()], repeat=2)
    llm_records(records2)[0]["output"] = EMPTY_REPLY
    write_run(tmp_path, case, [row1, row2], records1 + records2, dataset_sha256_lf="stale")
    with caplog.at_level(logging.WARNING, logger="snab.replay"):
        assert main([str(tmp_path), "--repeat", str(repeat)]) == code
    assert capsys.readouterr().out.startswith(f"SYN r{repeat}: {verdict}")
    assert "sha256 differs from meta.json" in caplog.text


def test_cli_reports_runner_timeout_separately(tmp_path: Path, capsys) -> None:
    case = make_case(NAMED_TEXT)
    row, records = record_case(case, "llm_single", [budget_reply()])
    # Таймаут куска раннера: система не вернула шагов, у корня нет вызовов модели
    root = records[0]
    root["error"] = "timeout"
    others = [record for record in records if record["parent_step"] != root["step"]]
    write_run(tmp_path, case, [row], others)
    assert main([str(tmp_path)]) == UNREPLAYABLE_EXIT
    out = capsys.readouterr().out
    assert out == f"SYN r1: эпизод {root['episode']}: в прогоне таймаут куска, без модели не воспроизводится\n"


def test_changed_prompt_hash_in_meta_gives_own_exit_code(tmp_path: Path, capsys) -> None:
    case = make_case(NAMED_TEXT)
    row, records = record_case(case, "llm_single", [budget_reply()])
    write_run(tmp_path, case, [row], records, prompt_hashes={"extract": "old"}, system_version="s1.1")
    assert main([str(tmp_path)]) == SYSTEM_CHANGED_EXIT
    out = capsys.readouterr().out
    assert out.startswith("SYN r1: совпало\n")
    assert "система изменилась после прогона: prompt_hashes.extract\n" in out


def test_meta_without_generation_option_reports_changed_system(tmp_path: Path, capsys) -> None:
    # meta.json КТ-4 записан до num_predict: отсутствие ключа тоже отличие кода от прогона
    case = make_case(NAMED_TEXT)
    row, records = record_case(case, "llm_single", [budget_reply()])
    write_run(tmp_path, case, [row], records, num_predict=None)
    assert main([str(tmp_path)]) == SYSTEM_CHANGED_EXIT
    assert capsys.readouterr().out == (
        "SYN r1: совпало\nсистема изменилась после прогона: num_predict: в meta.json None, в коде 1024\n"
    )


def test_divergence_outranks_changed_system(tmp_path: Path) -> None:
    case = make_case(NAMED_TEXT)
    row, records = record_case(case, "llm_single", [budget_reply()])
    llm_records(records)[0]["output"] = EMPTY_REPLY
    write_run(tmp_path, case, [row], records, prompt_hashes={"extract": "old"})
    assert main([str(tmp_path)]) == 1


def test_cli_reads_gzipped_trace_and_predictions(tmp_path: Path, capsys) -> None:
    case = make_case(NAMED_TEXT)
    row, records = record_case(case, "llm_single", [budget_reply()])
    write_run(tmp_path, case, [row], records)
    gzip_file(tmp_path / "trace.jsonl")
    gzip_file(tmp_path / "predictions.jsonl")
    assert main([str(tmp_path)]) == 0
    assert capsys.readouterr().out == "SYN r1: совпало\n"


def test_cli_rejects_trace_without_prompt_tokens(tmp_path: Path, capsys) -> None:
    case = make_case(NAMED_TEXT)
    row, records = record_case(case, "llm_single", [budget_reply()])
    del llm_records(records)[0]["args"]["prompt_tokens"]
    write_run(tmp_path, case, [row], records)
    assert main([str(tmp_path)]) == 2
    assert "no args.prompt_tokens in trace" in capsys.readouterr().err
