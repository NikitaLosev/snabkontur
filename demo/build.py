"""Данные статической демки: python -m demo.build [--out demo/data.js].

Берет записанный прогон B1.1 на отложенном test (повтор 1), прогон B0 и кейсы eval/test.jsonl
и собирает demo/data.js: несколько кейсов по шагам (сообщения, дифф, вопросы, действие
закупщика, ревизия карточки), время, причина остановки и итог стадий каждого шага и сводные числа
прогонов. Входы кейсов выгружаются в demo/samples/*.txt: это примеры файлов, которые страница узнает
по хэшу нормализованного текста. Модель и Ollama не нужны. Вывод детерминирован: те же файлы дают
тот же data.js и те же примеры байт в байт.
Из прогона копируются только нужные поля: промпт, meta.json и пути в data.js не попадают.
"""

import argparse
import json
import logging
from pathlib import Path

from snab.dashboard import group_episodes, latency_slis, stop_slis
from snab.demo_view import (
    CALL_SUFFIX,
    NO_AUTHOR,
    merge_statuses,
    text_sha256,
    view_event,
    view_operations,
    view_read,
    view_stages,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = REPO_ROOT / "runs" / "kt4-test-llm_single"
RULES_DIR = REPO_ROOT / "runs" / "kt4-test-rules"
CASES_PATH = REPO_ROOT / "eval" / "test.jsonl"
OUT_PATH = REPO_ROOT / "demo" / "data.js"
REPEAT = 1
# Порядок = порядок плиток, первая выбрана по умолчанию: полная карточка и вопрос закупщику,
# отклонение и подтверждение, правка и откат; сводка кодом
CASE_IDS = ("T-WOR-14", "T-WOR-23", "T-CRM-02", "T-SUM-01")
# Примеры файлов: имя в demo/samples латиницей, имя при скачивании по-русски
SAMPLES = {
    "T-WOR-14": ("chat-and-call-P-T714.txt", "Чат и расшифровка звонка, P-T714.txt"),
    "T-WOR-23": ("price-notes-P-T723.txt", "Заметки по цене, P-T723.txt"),
    "T-CRM-02": ("delivery-message-P-T502.txt", "Сообщение о доставке, P-T502.txt"),
}
SCORED_METRICS = ("diff_precision", "diff_recall", "conflict_recall", "crm_chains")
JS_PREFIX = "window.SNAB_DATA = "


def read_jsonl(path: Path) -> list[dict]:
    """JSONL-файл -> список записей."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def index_by_id(records: list[dict]) -> dict[str, dict]:
    """Записи с полем id -> словарь по id."""
    return {record["id"]: record for record in records}


def sample_line(event: dict, with_time: bool) -> str:
    """Событие кейса -> строка файла "[ДД.ММ.ГГГГ ЧЧ:ММ] Автор: текст", без with_time только дата."""
    stamp = event["occurred_at"]
    when = f"{stamp[8:10]}.{stamp[5:7]}.{stamp[0:4]}" + (f" {stamp[11:16]}" if with_time else "")
    author = event.get("author") or event.get("speaker_id") or NO_AUTHOR
    suffix = CALL_SUFFIX if event["modality"] == "speech_text" else ""
    return f"[{when}] {author}{suffix}: {event['text']}"


def write_sample(case: dict, out_dir: Path) -> dict:
    """Кейс -> файл примера в out_dir с сообщениями timeline по порядку и его описание для страницы.

    Действия закупщика в файл не попадают: их страница берет из записи прогона.
    """
    file_name, download_name = SAMPLES[case["id"]]
    events = [event for episode in case["input"]["timeline"] for event in episode["events"]]
    # У всех сообщений кейса одно и то же время - это заглушка набора, в файле она выглядит подделкой
    with_time = len({event["occurred_at"][11:16] for event in events}) > 1
    lines = [sample_line(event, with_time) for event in events]
    text = "\n".join([f"# {download_name.removesuffix('.txt')}", *lines]) + "\n"
    (out_dir / file_name).write_text(text, encoding="utf-8")
    return {
        "file": f"samples/{file_name}",
        "download_name": download_name,
        "sha256": text_sha256(text),
        "text": text,
        "messages": len(events),
    }


def view_timing(records: list[dict]) -> dict:
    """Спаны одного шага -> время корня трейса и причина остановки."""
    root = next(record for record in records if record["parent_step"] is None)
    return {"latency_ms": root["latency_ms"], "stop_reason": root["stop_reason"]}


def group_spans(trace: list[dict], case_id: str) -> dict[str, list[dict]]:
    """Спаны кейса в повторе REPEAT -> по эпизоду в порядке шагов."""
    records = [item for item in trace if item["case_id"] == case_id and item["repeat"] == REPEAT]
    grouped: dict[str, list[dict]] = {}
    for record in sorted(records, key=lambda item: item["step"]):
        grouped.setdefault(record["episode"], []).append(record)
    return grouped


def checks_by_point(prediction: dict) -> dict[str, dict]:
    """Снимки CRM системы после каждого эпизода и действия -> по id точки timeline."""
    return {check["after"]: check["expected_state"] for check in prediction["gold"]["checks"]}


def issues_after(issues: list[dict], point: str) -> list[dict]:
    """Вопросы закупщику, появившиеся после точки timeline."""
    return [{"code": issue["code"], "event_id": issue.get("event_id")} for issue in issues if issue["after"] == point]


def view_episode(episode: dict, card_before: dict, card_after: dict, prediction: dict, case: dict, spans: list) -> dict:
    """Эпизод timeline -> сообщения, дифф, вопросы системы и разметки, карточка после, время шага."""
    point = episode["episode_id"]
    statuses = merge_statuses(spans)
    proposals = [item for item in prediction["gold"]["proposals"] if item["available_after"] == point]
    issues = issues_after(prediction["gold"]["expected_issues"], point)
    return {
        "kind": "episode",
        "id": point,
        "events": [view_event(event) for event in episode["events"]],
        "proposals": [
            {"id": item["id"], "operations": view_operations(item, card_before, statuses)} for item in proposals
        ],
        "issues": issues,
        "expected_issues": issues_after(case["gold"]["expected_issues"], point),
        "card": card_after,
        "stages": {"read": view_read(episode["events"])} | view_stages(spans, issues),
    } | view_timing(spans)


def view_action(action: dict, card_after: dict, prediction: dict, spans: list[dict]) -> dict:
    """Действие закупщика -> что сделал, ответ кодом на вопрос, карточка после, время шага."""
    answer = next((item["answer"] for item in prediction["gold"]["answers"] if item["query_id"] == action["id"]), None)
    return {
        "kind": action["kind"],
        "id": action["id"],
        "text": action.get("text"),
        "answer": answer,
        "card": card_after,
    } | view_timing(spans)


def view_steps(case: dict, prediction: dict, spans: dict[str, list[dict]]) -> list[dict]:
    """Timeline кейса -> шаги демки; эпизод без сообщений системе не передается и шагом не становится."""
    checks = checks_by_point(prediction)
    card = case["input"]["initial_state"]
    steps = []
    for episode in case["input"]["timeline"]:
        if episode["events"]:
            after = checks[episode["episode_id"]]
            steps.append(view_episode(episode, card, after, prediction, case, spans[episode["episode_id"]]))
            card = after
        for action in episode.get("user_actions", []):
            after = checks[action["id"]]
            steps.append(view_action(action, after, prediction, spans[action["id"]]))
            card = after
    return steps


def view_findings(report_case: dict) -> list[dict]:
    """Расхождения оценщика с разметкой -> тип, поле и значение или код вопроса."""
    findings = []
    for detail in report_case["details"]:
        fact, issue = detail.get("fact", {}), detail.get("issue", {})
        findings.append(
            {"type": detail["type"], "field": fact.get("field"), "value": fact.get("value"), "code": issue.get("code")}
        )
    return findings


def build_case(case: dict, prediction: dict, report_case: dict, trace: list[dict], samples_dir: Path) -> dict:
    """Кейс eval, предсказание, строка отчета и трейс -> кейс демки; у кейса с примером пишется файл."""
    sample = write_sample(case, samples_dir) if case["id"] in SAMPLES else None
    return {
        "id": case["id"],
        "title": case["title"],
        "category": case["category"],
        "passed": report_case["fully_matches_structured_gold"],
        "findings": view_findings(report_case),
        "authority_registry": case["input"].get("authority_registry"),
        "initial": case["input"]["initial_state"],
        "steps": view_steps(case, prediction, group_spans(trace, case["id"])),
    } | ({"sample": sample} if sample else {})


def score_run(report: dict) -> dict:
    """Отчет оценщика -> успех кейса и основные метрики дробями числитель/знаменатель."""
    cases = report["cases"]
    scores = {"case_success": [sum(item["fully_matches_structured_gold"] for item in cases), len(cases)]}
    for name in SCORED_METRICS:
        metric = report["metrics"][name]
        scores[name] = [metric["numerator"], metric["denominator"]]
    return scores


def summarize_telemetry(trace: list[dict]) -> dict:
    """Трейс повтора REPEAT -> эпизоды, E2E куска и причины остановки, как в таблице SLI design doc.

    summary.json сводит оба повтора, а во втором GPU делил судья, поэтому задержку считаем
    по записям одного повтора теми же функциями, что и дашборд.
    """
    episodes = group_episodes([record for record in trace if record["repeat"] == REPEAT])
    return {
        "cases": len({item.case for item in episodes}),
        "episodes": len(episodes),
        "chunk_latency_ms": latency_slis(episodes)["process_episode"],
        "stop_reasons": stop_slis(episodes),
    }


def select_cases(cases: dict[str, dict], case_ids: tuple[str, ...]) -> list[dict]:
    """Кейсы по списку id; неизвестный id - ошибка, а не пропуск."""
    missing = [case_id for case_id in case_ids if case_id not in cases]
    if missing:
        raise ValueError(f"cases not found in eval set: {', '.join(missing)}")
    return [cases[case_id] for case_id in case_ids]


def build_payload(
    run_dir: Path, rules_dir: Path, cases_path: Path, case_ids: tuple[str, ...], samples_dir: Path
) -> dict:
    """Файлы прогонов и набора -> данные демки; примеры файлов пишутся в samples_dir."""
    report = json.loads((run_dir / f"eval-report-r{REPEAT}.json").read_text(encoding="utf-8"))
    rules_report = json.loads((rules_dir / "eval-report.json").read_text(encoding="utf-8"))
    predictions = index_by_id(read_jsonl(run_dir / f"predictions-r{REPEAT}.jsonl"))
    report_cases = index_by_id(report["cases"])
    trace = read_jsonl(run_dir / "trace.jsonl")
    selected = select_cases(index_by_id(read_jsonl(cases_path)), case_ids)
    samples_dir.mkdir(exist_ok=True)
    return {
        "source": {"run": run_dir.name, "rules_run": rules_dir.name, "repeat": REPEAT},
        "telemetry": summarize_telemetry(trace),
        "scores": {"B1.1": score_run(report), "B0": score_run(rules_report)},
        "cases": [
            build_case(case, predictions[case["id"]], report_cases[case["id"]], trace, samples_dir) for case in selected
        ],
    }


def write_data_js(payload: dict, path: Path) -> None:
    """Данные демки -> JS-файл с глобальной переменной для index.html без сборщика."""
    text = JS_PREFIX + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ";\n"
    path.write_text(text, encoding="utf-8")
    logger.info("wrote %d cases, %d bytes to %s", len(payload["cases"]), len(text.encode()), path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=RUN_DIR, help="прогон B1.1 на test")
    parser.add_argument("--rules", type=Path, default=RULES_DIR, help="прогон B0 на test")
    parser.add_argument("--cases", type=Path, default=CASES_PATH, help="кейсы test")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    payload = build_payload(args.run, args.rules, args.cases, CASE_IDS, args.out.parent / "samples")
    write_data_js(payload, args.out)


if __name__ == "__main__":
    main()
