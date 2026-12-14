"""Данные демки: дифф от карточки до шага, статус из merge, задача в диффе, ревизия, время и стадии шага, примеры."""

import hashlib
import json
from pathlib import Path

import pytest

from demo.build import SAMPLES, build_payload, write_data_js, write_sample
from snab.demo_view import normalize_text, text_sha256

CASE_ID = "T-X-01"
CARD_V1 = {"purchases": {"P-1": {"revision": 1, "fields": {"unit_price": "13000.00"}}}, "tasks": {}}
CARD_V2 = {"purchases": {"P-1": {"revision": 2, "fields": {"unit_price": "11600.00"}}}, "tasks": {}}
QUOTE = "дожали до 11600 рублей за штуку"
EVIDENCE = [{"event_id": "e1", "quote": QUOTE}]
CASE = {
    "id": CASE_ID,
    "title": "Цена",
    "category": "workflow",
    "input": {
        "initial_state": CARD_V1,
        "timeline": [
            {
                "episode_id": "s1",
                "events": [
                    {
                        "id": "e1",
                        "author": "Марина",
                        "modality": "chat",
                        "occurred_at": "2026-11-25T10:00:00+03:00",
                        "text": f"По P-1 {QUOTE}.",
                    },
                    {
                        "id": "e2",
                        "speaker_id": "SPEAKER_02",
                        "modality": "speech_text",
                        "occurred_at": "2026-11-26T09:05:00+03:00",
                        "text": "Лимит сократили.",
                    },
                    {
                        "id": "e3",
                        "modality": "chat",
                        "occurred_at": "2026-11-27T18:30:00+03:00",
                        "text": "Пропуск готов.",
                    },
                ],
                "user_actions": [{"id": "a1", "kind": "approve", "proposal_id": "p1"}],
            }
        ],
    },
    "gold": {"expected_issues": [{"code": "untrusted_summary_conflict", "after": "s1", "event_id": "e1"}]},
}
SAMPLE_FILE = ("price-P-1.txt", "Цена, P-1.txt")
OPERATION = {"op": "set_field", "purchase_id": "P-1", "field": "unit_price", "value": "11600.00", "evidence": EVIDENCE}
TASK = {"id": "T1", "purchase_id": "P-1", "title": "Запросить пропуск", "owner": "Антон", "due_date": "2026-11-16"}
TASK_OPERATION = {"op": "create_task", "task": TASK, "evidence": EVIDENCE}
PREDICTION = {
    "id": CASE_ID,
    "gold": {
        "proposals": [{"id": "s1:llm_single:P-1", "available_after": "s1", "operations": [OPERATION, TASK_OPERATION]}],
        "checks": [{"after": "s1", "expected_state": CARD_V1}, {"after": "a1", "expected_state": CARD_V2}],
        "expected_issues": [{"code": "unknown_speaker_authority", "after": "s1", "event_id": "e2"}],
        "answers": [],
    },
}


def span(step: int, parent: int | None, kind: str, name: str, ts: str, **fields) -> dict:
    """Строка trace.jsonl с пустыми необязательными полями."""
    record = {
        "case_id": CASE_ID,
        "repeat": 1,
        "episode": "a1" if kind == "crm" else "s1",
        "step": step,
        "parent_step": parent,
        "trace_id": f"t{step}",
        "span_id": f"s{step}",
        "parent_span_id": None if parent is None else f"s{parent}",
        "ts": ts,
        "kind": kind,
        "name": name,
        "args": {},
        "result": None,
        "error": None,
        "idempotency_key": None,
        "tokens_in": 0,
        "tokens_out": 0,
        "latency_ms": 0.0,
        "stop_reason": None,
        "model": None,
        "prompt_hash": None,
        "prompt": "секретный промпт",
        "output": None,
        "ttft_ms": None,
    }
    return record | fields


TRACE = [
    span(
        1,
        None,
        "system",
        "process_episode",
        "2026-12-13T09:00:00.000+00:00",
        latency_ms=3_600_200.0,
        stop_reason="done",
    ),
    span(
        2,
        1,
        "llm",
        "extract",
        "2026-12-13T09:00:00.200+00:00",
        latency_ms=3_600_000.0,
        tokens_in=1000,
        tokens_out=1000,
        ttft_ms=900.0,
        prompt_hash="abc",
        output="x" * 2000,
    ),
    span(
        3,
        1,
        "system",
        "merge",
        "2026-12-13T10:00:00.200+00:00",
        result={
            "dropped_without_quote": 2,
            "dropped_not_number": 1,
            "final": [["P-1", "unit_price", "11600.00", "agreed"]],
            "pending": [],
        },
    ),
    span(
        5,
        1,
        "system",
        "validate_proposal",
        "2026-12-13T10:00:00.250+00:00",
        error="invalid_output",
        result={"code": "unverified_quote", "message": "quote is not a verbatim substring"},
    ),
    span(4, None, "crm", "approve", "2026-12-13T10:00:00.300+00:00", result={"revisions": {"P-1": 2}}),
]
REPORT = {
    "cases": [{"id": CASE_ID, "fully_matches_structured_gold": False, "details": []}],
    "metrics": {name: {"numerator": 3, "denominator": 4} for name in ("diff_precision", "diff_recall")}
    | {name: {"numerator": 0, "denominator": 1} for name in ("conflict_recall", "crm_chains")},
}


def write_lines(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")


@pytest.fixture
def dirs(tmp_path: Path) -> tuple[Path, Path, Path, tuple, Path]:
    """Минимальные прогоны B1.1 и B0, набор из одного кейса и папка примеров."""
    run, rules = tmp_path / "run", tmp_path / "rules"
    for folder in (run, rules):
        folder.mkdir()
    write_lines(run / "trace.jsonl", TRACE)
    write_lines(run / "predictions-r1.jsonl", [PREDICTION])
    (run / "eval-report-r1.json").write_text(json.dumps(REPORT), encoding="utf-8")
    (rules / "eval-report.json").write_text(json.dumps(REPORT), encoding="utf-8")
    cases = tmp_path / "test.jsonl"
    write_lines(cases, [CASE])
    return run, rules, cases, (CASE_ID,), tmp_path / "samples"


def test_episode_diff_shows_card_value_before_step_and_merge_status(dirs):
    payload = build_payload(*dirs)
    episode = payload["cases"][0]["steps"][0]
    row = episode["proposals"][0]["operations"][0]
    assert (row["old"], row["new"], row["status"]) == ("13000.00", "11600.00", "agreed")
    assert row["evidence"][0]["quote"] == QUOTE
    assert episode["expected_issues"] == [{"code": "untrusted_summary_conflict", "event_id": "e1"}]


def test_create_task_row_carries_task(dirs):
    row = build_payload(*dirs)["cases"][0]["steps"][0]["proposals"][0]["operations"][1]
    assert (row["op"], row["field"], row["task"]) == ("create_task", None, TASK)


def test_approve_step_carries_next_card_revision(dirs):
    approve = build_payload(*dirs)["cases"][0]["steps"][1]
    assert approve["kind"] == "approve"
    assert approve["card"]["purchases"]["P-1"]["revision"] == 2


def test_step_keeps_root_latency_and_stop_reason_only(dirs):
    episode, approve = build_payload(*dirs)["cases"][0]["steps"]
    assert (episode["latency_ms"], episode["stop_reason"]) == (3_600_200.0, "done")
    assert (approve["latency_ms"], approve["stop_reason"]) == (0.0, None)
    assert "trace" not in episode


def test_scores_count_full_matches(dirs):
    scores = build_payload(*dirs)["scores"]["B0"]
    assert scores["case_success"] == [0, 1]
    assert scores["diff_recall"] == [3, 4]


def test_telemetry_counts_chunk_latency_of_one_repeat(dirs):
    run = dirs[0]
    second = {**TRACE[0], "repeat": 2, "latency_ms": 1.0}
    write_lines(run / "trace.jsonl", [*TRACE, second])
    telemetry = build_payload(*dirs)["telemetry"]
    assert telemetry["episodes"] == 1
    assert telemetry["chunk_latency_ms"]["p50"] == 3_600_200.0
    assert telemetry["stop_reasons"]["by_reason"] == {"done": 1}


def test_cases_keep_requested_order(dirs, tmp_path):
    second = {**CASE, "id": "T-X-02"}
    run, rules, cases, _, samples = dirs
    write_lines(cases, [CASE, second])
    write_lines(run / "predictions-r1.jsonl", [PREDICTION, {**PREDICTION, "id": "T-X-02"}])
    trace = TRACE + [{**record, "case_id": "T-X-02"} for record in TRACE]
    write_lines(run / "trace.jsonl", trace)
    report = {**REPORT, "cases": [*REPORT["cases"], {**REPORT["cases"][0], "id": "T-X-02"}]}
    (run / "eval-report-r1.json").write_text(json.dumps(report), encoding="utf-8")
    payload = build_payload(run, rules, cases, ("T-X-02", CASE_ID), samples)
    assert [item["id"] for item in payload["cases"]] == ["T-X-02", CASE_ID]


def test_unknown_case_raises(dirs):
    run, rules, cases, _, samples = dirs
    with pytest.raises(ValueError, match="T-NOPE"):
        build_payload(run, rules, cases, ("T-NOPE",), samples)


def test_data_js_has_no_prompt_paths_or_failures(dirs, tmp_path):
    out = tmp_path / "data.js"
    write_data_js(build_payload(*dirs), out)
    text = out.read_text(encoding="utf-8")
    assert text.startswith("window.SNAB_DATA = {")
    assert "секретный промпт" not in text
    assert str(tmp_path) not in text
    assert '"failures"' not in text


def test_data_js_and_samples_are_byte_identical_on_rebuild(dirs, tmp_path, monkeypatch):
    monkeypatch.setitem(SAMPLES, CASE_ID, SAMPLE_FILE)
    sample = dirs[-1] / SAMPLE_FILE[0]
    first, second = tmp_path / "a.js", tmp_path / "b.js"
    write_data_js(build_payload(*dirs), first)
    first_sample = sample.read_bytes()
    write_data_js(build_payload(*dirs), second)
    assert first.read_bytes() == second.read_bytes()
    assert sample.read_bytes() == first_sample


def test_stages_split_model_time_from_code_and_count_dropped_quotes(dirs):
    stages = build_payload(*dirs)["cases"][0]["steps"][0]["stages"]
    assert stages["read"] == {"events": 3, "modalities": ["chat", "speech_text"]}
    assert stages["extract"] == {"calls": 1, "ms": 3_600_000.0, "tokens_in": 1000, "tokens_out": 1000, "error": None}
    assert stages["code_ms"] == 200.0
    assert stages["quotes"] == {"dropped_without_quote": 2, "dropped_not_number": 1, "unverified": 1}
    assert stages["authority"] == {"issues": ["unknown_speaker_authority"]}
    assert stages["merge"]["final"] == [["P-1", "unit_price", "11600.00", "agreed"]]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("\ufeffa: b", "a: b"),
        ("a\r\nb\rc", "a\nb\nc"),
        ("a \t\nb  ", "a\nb"),
        ("\n\n  \na\n\nb\n\n", "a\n\nb"),
        # й из и и комбинирующей краткой
        ("\u0438\u0306", "\u0439"),
        # срезаются только пробел и таб, неразрывный пробел остается
        ("a\u00a0", "a\u00a0"),
    ],
)
def test_normalize_text(raw, expected):
    assert normalize_text(raw) == expected


def test_sha256_ignores_editor_differences():
    assert text_sha256("\ufeff# x\r\na: b  \r\n\r\n") == hashlib.sha256(b"# x\na: b").hexdigest()


def test_sample_file_lists_messages_and_hash_matches_file(dirs, monkeypatch):
    monkeypatch.setitem(SAMPLES, CASE_ID, SAMPLE_FILE)
    samples = dirs[-1]
    sample = build_payload(*dirs)["cases"][0]["sample"]
    text = (samples / SAMPLE_FILE[0]).read_text(encoding="utf-8")
    assert text == (
        "# Цена, P-1\n"
        f"[25.11.2026 10:00] Марина: По P-1 {QUOTE}.\n"
        "[26.11.2026 09:05] SPEAKER_02 (звонок): Лимит сократили.\n"
        "[27.11.2026 18:30] Автор не указан: Пропуск готов.\n"
    )
    assert sample == {
        "file": f"samples/{SAMPLE_FILE[0]}",
        "download_name": SAMPLE_FILE[1],
        "sha256": hashlib.sha256(text.rstrip("\n").encode("utf-8")).hexdigest(),
        "text": text,
        "messages": 3,
    }


def test_sample_file_drops_time_shared_by_all_messages(tmp_path, monkeypatch):
    monkeypatch.setitem(SAMPLES, CASE_ID, SAMPLE_FILE)
    events = [
        {"id": "a", "author": "Марина", "modality": "chat", "occurred_at": "2026-11-25T10:00:00+03:00", "text": "Раз"},
        {"id": "b", "modality": "chat", "occurred_at": "2026-11-26T10:00:00+03:00", "text": "Два"},
    ]
    sample = write_sample({"id": CASE_ID, "input": {"timeline": [{"events": events}]}}, tmp_path)
    assert sample["text"].splitlines()[1:] == ["[25.11.2026] Марина: Раз", "[26.11.2026] Автор не указан: Два"]


def test_case_without_sample_has_no_sample_block(dirs):
    assert "sample" not in build_payload(*dirs)["cases"][0]
    assert not list(dirs[-1].iterdir())
