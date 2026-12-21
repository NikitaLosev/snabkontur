"""Самопроверка телеметрии раздела 9: python scripts/selfcheck.py runs/<прогон> [runs/<прогон> ...].

Итог кейса прячем и по признакам из спанов системы предсказываем, удачен ли он: правило
"кейс удачен, если ни в одном куске нет признака из набора". Точность правила сравнивается
с ответом "все провалены". Удачный кейс - passed по snab.report.case_status, pending в удачные
не входит. Спаны симулированного закупщика (CRM approve) в признаки не идут: это утечка gold.
Признаки вызова extract берутся из его промпта и ответа: события куска и операции модели.
"""

import argparse
import itertools
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# Скрипт запускают файлом, а не модулем: корень репозитория нужен в пути, чтобы импортировать snab
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from snab.jsonl import read_jsonl  # noqa: E402
from snab.report import PASSED, case_status, report_path  # noqa: E402

TRACE_FILE = "trace.jsonl"
META_FILE = "meta.json"
FAILURE_STOPS = ("timeout", "budget_exhausted", "invalid_output")
DIGIT_RE = re.compile(r"\d")
PURCHASE_RE = re.compile(r"P-[A-Z]?\d+")
NUMBER_RE = re.compile(r"\d[\d\s.,]*")
CODE_PREFIX = "code:"
FAILURE_RULE = frozenset({"fail"})
# Правило из признаков курса: сбой, число без ответа модели, agreed только без автора, вопрос модели
COURSE_RULE = frozenset({"fail", "num_empty", "agreed_noauthor", "issues"})
MAX_COMBINATION = 3


def call_flags(prompt: str, output: str) -> set[str]:
    """Промпт и ответ вызова extract -> признаки куска."""
    events = json.loads(json.loads(prompt)[1]["content"]).get("events", [])
    try:
        reply = json.loads(output)
    except json.JSONDecodeError:
        return {"badjson"}
    text = " ".join(event["text"] for event in events)
    authors = {event["id"]: event.get("author") or event.get("speaker_id") for event in events}
    changes, issues = reply.get("changes", []), reply.get("issues", [])
    flags = set()
    if DIGIT_RE.search(text) and not changes and not issues:
        flags.add("num_empty")
    if PURCHASE_RE.search(text) and not changes and not issues:
        flags.add("pid_empty")
    if NUMBER_RE.search(text) and not changes:
        flags.add("num_noprop")
    for change in changes:
        quoted = [quote.get("event_id") for quote in change.get("evidence", [])]
        if change.get("status") == "agreed" and quoted and all(authors.get(event_id) is None for event_id in quoted):
            flags.add("agreed_noauthor")
    if issues:
        flags.add("issues")
        flags.update(f"{CODE_PREFIX}{issue.get('code')}" for issue in issues)
    return flags


def case_flags(records: list[dict]) -> dict[str, set[str]]:
    """Записи трейса одного повтора -> признаки по кейсу."""
    flags = defaultdict(set)
    for record in records:
        case = flags[record["case_id"]]
        if record["name"] == "process_episode" and record["stop_reason"] in FAILURE_STOPS:
            case.add("fail")
        if record["name"] == "process_episode" and record["stop_reason"] == "clarify":
            case.add("clarify")
        if record["kind"] == "llm" and record["name"] == "extract" and record["prompt"] and record["output"]:
            case.update(call_flags(record["prompt"], record["output"]))
    return flags


def authorless_cases(records: list[dict]) -> set[str]:
    """Кейсы, где во вход модели попало сообщение без author и speaker_id."""
    found = set()
    for record in records:
        if record["kind"] != "llm" or not record["prompt"]:
            continue
        events = json.loads(json.loads(record["prompt"])[1]["content"]).get("events", [])
        if any(not (event.get("author") or event.get("speaker_id")) for event in events):
            found.add(record["case_id"])
    return found


def rule_accuracy(flags: dict[str, set[str]], passed: dict[str, bool], rule: frozenset[str]) -> int:
    """Правило "удачен, если нет признаков rule" -> число кейсов, где оно угадало итог."""
    predicted = {case_id: not flags.get(case_id, set()) & rule for case_id in passed}
    return sum(predicted[case_id] == ok for case_id, ok in passed.items())


def best_combination(flags: dict[str, set[str]], passed: dict[str, bool]) -> tuple[int, tuple[str, ...]]:
    """Перебор наборов из 2-3 признаков -> самый точный, при равенстве - самый короткий."""
    names = sorted({name for found in flags.values() for name in found if not name.startswith(CODE_PREFIX)})
    combinations = [combo for size in range(2, MAX_COMBINATION + 1) for combo in itertools.combinations(names, size)]
    best = max(combinations, key=lambda combo: (rule_accuracy(flags, passed, frozenset(combo)), -len(combo)))
    return rule_accuracy(flags, passed, frozenset(best)), best


def flag_counts(flags: dict[str, set[str]], passed: dict[str, bool]) -> dict[str, tuple[int, int]]:
    """Признак -> (кейсов с ним, из них удачных)."""
    counts = defaultdict(lambda: (0, 0))
    for case_id, ok in passed.items():
        for name in flags.get(case_id, set()):
            cases, good = counts[name]
            counts[name] = (cases + 1, good + ok)
    return dict(sorted(counts.items()))


def check_repeat(run_dir: Path, repeat: int) -> list[str]:
    """Прогон и номер повтора -> строки вывода: точность правил и счетчики признаков."""
    report = json.loads(report_path(run_dir, repeat).read_text(encoding="utf-8"))
    passed = {case["id"]: case_status(case) == PASSED for case in report["cases"]}
    records = [record for record in read_jsonl(run_dir / TRACE_FILE) if record["repeat"] == repeat]
    flags = case_flags(records)
    total = len(passed)
    best, combo = best_combination(flags, passed)
    lines = [
        f"{run_dir} r{repeat}: удачных {sum(passed.values())} из {total}",
        f'  ответ "все провалены": {total - sum(passed.values())} из {total}',
        f"  нет {', '.join(FAILURE_STOPS)}: {rule_accuracy(flags, passed, FAILURE_RULE)} из {total}",
        f"  правило курса ({', '.join(sorted(COURSE_RULE))}): {rule_accuracy(flags, passed, COURSE_RULE)} из {total}",
        f"  лучшее сочетание 2-3 признаков: {best} из {total} ({', '.join(combo)})",
        f"  кейсы с сообщениями без автора во входе модели: {len(authorless_cases(records))}",
    ]
    lines += [f"  {name}: кейсов {cases}, удачных {good}" for name, (cases, good) in flag_counts(flags, passed).items()]
    return lines


def main(argv: list[str] | None = None) -> None:
    """Самопроверка по каждому повтору каждого прогона."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path, help="папки прогонов с trace.jsonl(.gz) и eval-report")
    args = parser.parse_args(argv)
    for run_dir in args.run_dirs:
        meta = json.loads((run_dir / META_FILE).read_text(encoding="utf-8"))
        for repeat in range(1, meta["repeat"] + 1):
            print("\n".join(check_repeat(run_dir, repeat)))


if __name__ == "__main__":
    main()
