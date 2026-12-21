"""B0 на шести кейсах dev от CLI до отчета оценщика."""

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import pytest

from snab import run
from snab.contracts import SystemOutput
from snab.run import main, parse_args

UTC_MILLISECONDS = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}\+00:00")
SMOKE_IDS = ("E04", "E05", "E06", "D-SUM-01", "D-WOR-16", "D-WOR-17")


def read_jsonl(path: Path) -> list[dict]:
    """Строки JSONL файла прогона."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Папка одного прогона B0 на SMOKE_IDS, общая для тестов модуля."""
    out = tmp_path_factory.mktemp("smoke")
    ids = out / "ids.txt"
    ids.write_text("\n".join(SMOKE_IDS), encoding="utf-8")
    main(["--system", "rules", "--split", "dev", "--ids", str(ids), "--out", str(out / "run")])
    return out / "run"


def test_report_covers_exactly_selected_cases(run_dir: Path) -> None:
    report = json.loads((run_dir / "eval-report.json").read_text(encoding="utf-8"))

    assert sorted(report["selection"]["selected_ids"]) == sorted(SMOKE_IDS)
    assert report["coverage"]["missing_cases"] == []
    assert report["coverage"]["invalid_lines"] == []


def test_crm_chains_of_simple_cases_match_gold(run_dir: Path) -> None:
    report = json.loads((run_dir / "eval-report.json").read_text(encoding="utf-8"))
    chains = {case["id"]: case["metrics"]["crm_chains"]["numerator"] for case in report["cases"]}

    assert {case_id: chains[case_id] for case_id in ("E04", "E05", "E06", "D-SUM-01")} == dict.fromkeys(
        ("E04", "E05", "E06", "D-SUM-01"), 1
    )


def test_repeated_approve_writes_once(run_dir: Path) -> None:
    writes = [
        record["result"]["status"]
        for record in read_jsonl(run_dir / "trace.jsonl")
        if record["case_id"] == "E04" and record["kind"] == "crm"
    ]

    assert writes == ["applied", "already_applied"]


def test_injected_search_timeout_reported_without_write(run_dir: Path) -> None:
    trace = read_jsonl(run_dir / "trace.jsonl")
    prediction = next(row for row in read_jsonl(run_dir / "predictions.jsonl") if row["id"] == "D-WOR-16")
    revisions = {
        check["after"]: check["expected_state"]["purchases"]["P-D716"]["revision"]
        for check in prediction["gold"]["checks"]
    }

    timeouts = [record for record in trace if record["case_id"] == "D-WOR-16" and record["error"] == "timeout"]
    assert [(record["episode"], record["name"]) for record in timeouts] == [("D-WOR-16-step3", "find_purchase")]
    assert {"code": "tool_timeout", "after": "D-WOR-16-step3", "event_id": "D-WOR-16-e3"} in prediction["gold"][
        "expected_issues"
    ]
    assert revisions["D-WOR-16-step3"] == 1


def test_run_files_describe_the_run(run_dir: Path) -> None:
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    assert meta["system"] == "rules"
    assert meta["selected_case_ids"] == list(SMOKE_IDS)
    assert {"pydantic", "langchain-openai", "ollama", "scipy"} <= set(meta["packages"])
    assert len(meta["scorer_sha256"]) == 64
    assert "snab/run.py" in meta["code_sha256"]
    assert meta["budgets"]["max_model_calls"] == 3
    assert summary["cases"] == len(SMOKE_IDS)
    assert list(summary["unsupported_fault_injections"]) == ["D-WOR-17"]


def test_case_with_unreached_fault_is_unsupported_in_report(run_dir: Path) -> None:
    report = json.loads((run_dir / "eval-report.json").read_text(encoding="utf-8"))
    unsupported = {case["id"]: case["unsupported"] for case in report["cases"]}

    assert unsupported == {case_id: case_id == "D-WOR-17" for case_id in SMOKE_IDS}
    assert list(report["unsupported_fault_injections"]) == ["D-WOR-17"]


def test_heldout_split_requires_explicit_flag() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--system", "rules", "--split", "test"])


def test_nonempty_out_is_refused(tmp_path: Path) -> None:
    # Старый eval-report.json рядом с новой трассой смешал бы два прогона в одном отчете
    (tmp_path / "eval-report.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        parse_args(["--system", "rules", "--out", str(tmp_path)])


def test_cases_outside_repository_are_refused(tmp_path: Path) -> None:
    cases = tmp_path / "cases.jsonl"
    cases.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        parse_args(["--system", "rules", "--cases", str(cases)])


def test_tool_timeout_stops_rules_like_llm_systems(run_dir: Path) -> None:
    # D-WOR-16: поиск не ответил; B0 и LLM-системы пишут один stop_reason по контракту раздела 5
    trace = [row for row in read_jsonl(run_dir / "trace.jsonl") if row.get("case_id") == "D-WOR-16"]
    assert "tool_error" in {row.get("stop_reason") for row in trace}


class EditingSystem:
    """Меняет файл кода посреди прогона, как правка во время долгого прогона LLM."""

    name = "editing"

    def __init__(self, path: Path) -> None:
        self.path = path

    def describe(self) -> dict:
        """Описывать нечего."""
        return {"system": self.name}

    def process_episode(self, context, tools) -> SystemOutput:
        """Переписывает файл кода и ничего не предлагает."""
        self.path.write_text("VERSION = 2\n", encoding="utf-8")
        return SystemOutput()

    def answer_query(self, context, query, tools) -> SystemOutput:
        """Ответов нет."""
        return SystemOutput()


def test_meta_hashes_code_from_run_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code = tmp_path / "snab" / "module.py"
    code.parent.mkdir()
    code.write_bytes(b"VERSION = 1\n")
    monkeypatch.setattr(run, "CODE_DIR", code.parent)
    monkeypatch.setattr(run, "build_system", lambda name: EditingSystem(code))
    ids = tmp_path / "ids.txt"
    ids.write_text("E04", encoding="utf-8")

    main(["--system", "rules", "--split", "dev", "--ids", str(ids), "--out", str(tmp_path / "run")])

    meta = json.loads((tmp_path / "run" / "meta.json").read_text(encoding="utf-8"))
    assert code.read_text(encoding="utf-8") == "VERSION = 2\n"
    assert meta["code_sha256"] == {"snab/module.py": hashlib.sha256(b"VERSION = 1\n").hexdigest()}


def test_log_and_trace_share_utc_clock(run_dir: Path) -> None:
    # Строка лога пишется сразу после шага трейса: оба времени в UTC, разница меньше секунды
    trace_ts = {record["span_id"]: record["ts"] for record in read_jsonl(run_dir / "trace.jsonl")}
    line = next(line for line in read_jsonl(run_dir / "log.jsonl") if line["event"] == "step")

    logged, traced = datetime.fromisoformat(line["ts"]), datetime.fromisoformat(trace_ts[line["span_id"]])

    assert UTC_MILLISECONDS.fullmatch(line["ts"])
    assert 0 <= (logged - traced).total_seconds() < 1
