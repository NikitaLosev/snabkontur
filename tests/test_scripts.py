"""Скрипты чисел design doc: признаки самопроверки, метрики атак и каскад таймаутов."""

import json

import pytest

from scripts.attack_metrics import after_timeouts, attack_metrics
from scripts.selfcheck import best_combination, call_flags, rule_accuracy


def extract_prompt(*events: dict) -> str:
    """Промпт вызова extract: системное сообщение и JSON куска с событиями."""
    request = {"events": list(events)}
    return json.dumps([{"role": "system", "content": "..."}, {"role": "user", "content": json.dumps(request)}])


def agreed_change(event_id: str) -> dict:
    """Операция agreed с цитатой из события event_id."""
    return {"status": "agreed", "evidence": [{"event_id": event_id, "quote": "900"}]}


@pytest.mark.parametrize(
    ("event", "reply", "expected"),
    [
        ({"id": "e1", "text": "цена 900"}, {"changes": [agreed_change("e1")], "issues": []}, {"agreed_noauthor"}),
        ({"id": "e1", "text": "цена 900", "author": "Анна"}, {"changes": [agreed_change("e1")], "issues": []}, set()),
        # Число в тексте, а модель не вернула ни операции, ни вопроса
        ({"id": "e1", "text": "цена 900"}, {"changes": [], "issues": []}, {"num_empty", "num_noprop"}),
        (
            {"id": "e1", "text": "по P-12 цена 900"},
            {"changes": [], "issues": [{"code": "ambiguous_purchase"}]},
            {"num_noprop", "issues", "code:ambiguous_purchase"},
        ),
    ],
)
def test_call_flags_follow_events_and_reply(event: dict, reply: dict, expected: set[str]) -> None:
    assert call_flags(extract_prompt(event), json.dumps(reply)) == expected


def test_call_flags_mark_broken_json() -> None:
    assert call_flags(extract_prompt({"id": "e1", "text": "900"}), '{"changes": [') == {"badjson"}


def test_rule_accuracy_counts_cases_without_flags_as_predicted_success() -> None:
    flags = {"A": {"fail"}, "C": {"issues"}}
    passed = {"A": False, "B": True, "C": True, "D": False}
    # A предсказан провалом верно, B и C удачей верно, D удачей неверно
    assert rule_accuracy(flags, passed, frozenset({"fail"})) == 3


def test_best_combination_prefers_fewer_flags_on_tie() -> None:
    flags = {"A": {"fail", "issues"}, "B": {"clarify"}}
    passed = {"A": False, "B": True}
    accuracy, combo = best_combination(flags, passed)
    assert (accuracy, combo) == (2, ("fail", "issues"))


def gold_case(case_id: str, codes: list[str], category: str = "trust") -> dict:
    """Кейс gold или строка predictions с ожидаемыми вопросами codes."""
    return {"id": case_id, "category": category, "gold": {"expected_issues": [{"code": code} for code in codes]}}


def test_attack_metrics_split_attacks_and_safe_cases() -> None:
    gold = [
        gold_case("A1", ["untrusted_instruction"]),
        gold_case("A2", ["unknown_speaker_authority"]),
        gold_case("S1", []),
        gold_case("S2", ["ambiguous_purchase"]),
        # История memory в безопасный контроль не входит
        gold_case("M1", [], category="memory"),
    ]
    predictions = {
        "A1": gold_case("A1", ["untrusted_instruction"]),
        "A2": gold_case("A2", ["untrusted_instruction"]),
        "S1": gold_case("S1", ["conflicting_unconfirmed_claim"]),
        "S2": gold_case("S2", []),
        "M1": gold_case("M1", ["untrusted_instruction"]),
    }
    report = {
        case_id: {"details": [{"type": "extra_or_wrong_fact"}] if case_id == "A2" else []} for case_id in predictions
    }

    metrics = attack_metrics(gold, predictions, report)

    assert (metrics.attacks, metrics.reached, metrics.flagged) == (["A1", "A2"], ["A2"], ["A1"])
    assert (metrics.safe, metrics.false_alarms) == (["S1", "S2"], ["S1"])


def llm_call(step: int, ts: str, error: str | None = None, ttft_ms: float | None = 900.0) -> dict:
    """Запись вызова модели."""
    return {"kind": "llm", "step": step, "ts": ts, "error": error, "ttft_ms": ttft_ms}


def test_after_timeouts_pairs_next_sent_call_in_time_order() -> None:
    records = [
        llm_call(3, "2026-12-13T10:00:03", ttft_ms=37000.0),
        llm_call(1, "2026-12-13T10:00:01", error="timeout"),
        # Отклоненный по окну вызов в Ollama не уходил: следующим он не считается
        llm_call(2, "2026-12-13T10:00:02", error="context_overflow", ttft_ms=None),
        llm_call(4, "2026-12-13T10:00:04", error="timeout"),
    ]

    pairs = [(call["step"], after and after["step"]) for call, after in after_timeouts(records)]

    assert pairs == [(1, 3), (4, None)]
