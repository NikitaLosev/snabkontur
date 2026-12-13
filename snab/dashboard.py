"""Дашборд SLI по телеметрии: python -m snab.dashboard runs/<a> [runs/<b> ...] --out runs/<name>/dashboard.html.

SLI считаются только по trace.jsonl прогона, а у незавершенного прогона, где trace.jsonl
еще нет, по log.jsonl; оба читаются и из сжатых .gz. Оценки качества из eval-report сюда не
входят. У прогона с несколькими повторами SLI считаются по каждому повтору и по всем вместе:
повторы могли идти в разных условиях, например второй - с судьей на той же GPU. Единица работы -
эпизод: корневой шаг process_episode (кусок источника) или answer_query (контрольный
вопрос) и его дочерние записи. Записи CRM от действий закупщика и duplicate_source -
шаги стенда, а не системы, в эпизоды не входят.

P50 и P95 задержки process_episode совпадают с episode_latency_ms из summary.json того же
прогона: раннер берет ту же latency_ms корневого шага по всем повторам и тот же перцентиль.
answer_query в summary не входит, здесь он отдельной строкой.

Рядом с HTML пишется dashboard.json с теми же числами.
"""

import argparse
import html
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from snab.cost import cloud_cost_rub, local_cost_rub
from snab.jsonl import find_jsonl, read_jsonl, read_text
from snab.logs import with_ids
from snab.run import percentile
from snab.systems.llm import relevance
from snab.tools import PURCHASE_ID

UNIT_NAMES = ("process_episode", "answer_query")
ESCALATION_REASONS = ("clarify",)
FAILURE_REASONS = ("budget_exhausted", "timeout", "invalid_output", "tool_error")
HIT_TOOLS = ("find_purchase", "read_evidence")
# Сбои записи в CRM; approve not_found - закупщик не нашел предложение, это не сбой CRM
CRM_FAILURES = ("conflict", "write_failed")
APPROVE_NAMES = ("approve", "edit_then_approve")
NOT_FOUND = "not_found"
TIMEOUT = "timeout"
TRACE_FILE = "trace.jsonl"
LOG_FILE = "log.jsonl"
# Позиция эпизода в кейсе: длинные истории memory доходят до 41 эпизода
POSITION_BUCKETS = ((1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 20), (21, None))
# Границы гистограммы задержки: правила отвечают за доли миллисекунды, LLM - за десятки секунд
LATENCY_EDGES_MS = (1, 10, 100, 1_000, 5_000, 10_000, 30_000, 60_000)
STEPS_CAP = 10
SLOWEST_SHOWN = 5
NO_DATA = "нет данных"
NO_TOOL_CALLS = "нет вызовов инструментов"
NO_CRM_CALLS = "нет операций CRM"
# Строка log.jsonl несет только поля из snab.logs.LOGGED_FIELDS
LOG_DEFAULTS = {"args": {}, "result": None, "prompt": None}
DEFINITIONS = {
    "episode": "корневой шаг process_episode или answer_query и его дочерние записи; один эпизод - один trace_id",
    "e2e_latency": "latency_ms корневого шага: время вызова системы под дедлайном раннера",
    "ttft": (
        "ttft_ms вызова модели: время до первого токена ответа; считается только по вызовам, где первый токен пришел"
    ),
    "ttft_no_first_token": (
        "вызовы модели без первого токена до дедлайна: ttft_ms пуст и error timeout / все вызовы модели; "
        "в распределение TTFT они не входят, поэтому его хвост занижен на эту долю"
    ),
    "percentile": "ближайший ранг, как snab.run.percentile и summary.json",
    "cost": "local_cost_rub по latency_ms и cloud_cost_rub по токенам из snab/cost.py, сумма вызовов модели",
    "escalation": "эпизоды со stop_reason clarify: вопрос закупщику",
    "failure": "эпизоды со stop_reason budget_exhausted, timeout, invalid_output или tool_error",
    "tool_errors": "записи kind=tool с непустым error / все записи kind=tool",
    "crm_errors": (
        "ошибки операций CRM: записи kind=crm с error conflict или write_failed / все записи kind=crm "
        "(действия закупщика approve, edit_then_approve, reject, undo, manual_edit, rebuild_summary)"
    ),
    "approve_not_found": (
        "закупщик не нашел предложение: approve и edit_then_approve с error not_found / все approve и "
        "edit_then_approve; это промах извлечения, а не сбой CRM, поэтому в ошибки CRM не входит"
    ),
    "by_repeat": "те же SLI по записям одного повтора; столбец все повторы - по записям всех повторов вместе",
    "steps": "дочерние записи эпизода + корневой шаг; на кейс - сумма по эпизодам кейса и повтора",
    "input_by_position": (
        "по номеру эпизода в кейсе: среднее максимального tokens_in вызовов модели эпизода "
        "и максимального estimated_tokens сборщика контекста"
    ),
    "trimming": (
        "срабатывания правила вытеснения: эпизоды, где хотя бы в одном вызове модели cards_omitted "
        "не пуст или quotes_dropped > 0 / эпизоды с вызовами модели, у которых есть context"
    ),
    "irrelevant_context": (
        "доля шагов с нерелевантным фрагментом в контексте: вызовы модели по куску, где среди cards_shown "
        "есть закупка, не упомянутая в куске, / вызовы по куску, который упоминает хотя бы одну закупку. "
        "Текст куска - тексты events первого сообщения user. Закупка упомянута, как ее ранжирует сборщик "
        "контекста snab.systems.llm.trim_request: номер P-... есть в тексте или relevance карточки по тексту "
        "больше нуля, то есть слово любого текстового поля карточки, включая поставщика, совпало со словом "
        "текста. Вызовы answer не входят: вопрос закупщика относится к текущему состоянию и по тексту "
        "не говорит, какая карточка лишняя"
    ),
    "no_reference": (
        "без явной ссылки на закупку: вызовы по куску, в котором нет ни номера закупки, ни слова карточки, "
        "/ все вызовы по куску с context; в долю нерелевантных они не входят, потому что по тексту "
        "не видно, какая карточка нужна"
    ),
    "tool_hits": (
        "вызовы find_purchase и read_evidence с ok и непустым candidates или fragments / вызовы с "
        "записанным result; ambiguous и not_found - промах"
    ),
}


@dataclass(frozen=True)
class Episode:
    case: tuple[str, int]
    position: int
    trace_id: str
    episode: str | None
    name: str
    latency_ms: float
    stop_reason: str
    children: tuple[dict, ...]


def read_log(path: Path) -> list[dict]:
    """log.jsonl -> шаги; итог эпизода из строки episode_end переносится в его корневой шаг.

    Корневой шаг пишется в лог при старте эпизода с latency_ms 0, итог - отдельной строкой
    с тем же span_id. Эпизод без итоговой строки еще идет и остается без stop_reason.
    """
    by_span = {}
    for line in read_text(path).splitlines():
        entry = json.loads(line)
        if entry["event"] == "episode_end":
            by_span[entry["span_id"]].update(latency_ms=entry["latency_ms"], stop_reason=entry["stop_reason"])
        else:
            by_span[entry["span_id"]] = {**LOG_DEFAULTS, **entry}
    return list(by_span.values())


def read_records(run_dir: Path) -> tuple[list[dict], str]:
    """Папка прогона -> записи телеметрии и имя файла, из которого они прочитаны; .gz тоже подходит."""
    trace = find_jsonl(run_dir / TRACE_FILE)
    if trace is not None:
        return [with_ids(record) for record in read_jsonl(trace)], trace.name
    log = find_jsonl(run_dir / LOG_FILE)
    if log is not None:
        return read_log(log), log.name
    raise ValueError(f"{run_dir}: нет ни trace.jsonl, ни log.jsonl, ни их .gz")


def group_episodes(records: list[dict]) -> list[Episode]:
    """Записи -> завершенные эпизоды в порядке записи с номером эпизода внутри кейса и повтора."""
    children = defaultdict(list)
    for record in records:
        if record["parent_span_id"] is not None:
            children[record["parent_span_id"]].append(record)
    positions = Counter()
    episodes = []
    for record in records:
        is_unit = record["kind"] == "system" and record["name"] in UNIT_NAMES and record["parent_span_id"] is None
        if not is_unit or record["stop_reason"] is None:
            continue
        case = (record["case_id"], record["repeat"])
        positions[case] += 1
        episodes.append(
            Episode(
                case=case,
                position=positions[case],
                trace_id=record["trace_id"],
                episode=record["episode"],
                name=record["name"],
                latency_ms=record["latency_ms"],
                stop_reason=record["stop_reason"],
                children=tuple(children[record["span_id"]]),
            )
        )
    return episodes


def make_ratio(numerator: int, denominator: int) -> dict:
    """Доля с числителем и знаменателем; без знаменателя значения нет."""
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": round(numerator / denominator, 4) if denominator else None,
    }


def describe_spread(values: list[float]) -> dict:
    """Значения -> число, среднее, P50, P95 и максимум."""
    return {
        "n": len(values),
        "mean": round(sum(values) / len(values), 4) if values else None,
        "p50": percentile(values, 0.5),
        "p95": percentile(values, 0.95),
        "max": max(values, default=None),
    }


def llm_calls(episode: Episode) -> list[dict]:
    """Вызовы модели эпизода."""
    return [record for record in episode.children if record["kind"] == "llm"]


def contexts(episode: Episode) -> list[dict]:
    """Метаданные сборщика контекста вызовов модели эпизода, где они записаны."""
    return [record["args"]["context"] for record in llm_calls(episode) if "context" in record["args"]]


def episode_cost(episode: Episode) -> tuple[float, float]:
    """Эпизод -> рубли локальной конфигурации и тех же токенов в облаке."""
    calls = llm_calls(episode)
    local = sum(local_cost_rub(record["latency_ms"]) for record in calls)
    cloud = sum(cloud_cost_rub(record["tokens_in"], record["tokens_out"]) for record in calls)
    return local, cloud


def latency_slis(episodes: list[Episode]) -> dict:
    """E2E задержка по виду корневого шага."""
    return {name: describe_spread([item.latency_ms for item in episodes if item.name == name]) for name in UNIT_NAMES}


def cost_slis(episodes: list[Episode]) -> dict:
    """Стоимость на эпизод и на кейс, локально и в облачном эквиваленте."""
    costs = [episode_cost(item) for item in episodes]
    by_case = defaultdict(lambda: [0.0, 0.0])
    for item, (local, cloud) in zip(episodes, costs, strict=True):
        by_case[item.case][0] += local
        by_case[item.case][1] += cloud
    result = {}
    for index, kind in enumerate(("local", "cloud")):
        per_episode = [cost[index] for cost in costs]
        result[kind] = {
            "total": round(sum(per_episode), 4),
            "per_episode": describe_spread(per_episode),
            "per_case": describe_spread([cost[index] for cost in by_case.values()]),
        }
    return result


def stop_slis(episodes: list[Episode]) -> dict:
    """Доли эскалаций и отказов среди эпизодов и счетчик всех stop_reason."""
    reasons = Counter(item.stop_reason for item in episodes)
    return {
        "escalation": make_ratio(sum(reasons[reason] for reason in ESCALATION_REASONS), len(episodes)),
        "failure": make_ratio(sum(reasons[reason] for reason in FAILURE_REASONS), len(episodes)),
        "by_reason": dict(reasons.most_common()),
    }


def tool_error_slis(records: list[dict]) -> dict:
    """Доля вызовов инструментов с ошибкой и коды ошибок."""
    tools = [record for record in records if record["kind"] == "tool"]
    failed = [record["error"] for record in tools if record["error"]]
    return {"share": make_ratio(len(failed), len(tools)), "by_error": dict(Counter(failed).most_common())}


def crm_slis(records: list[dict]) -> dict:
    """Доля ошибок операций CRM и отдельно доля approve, не нашедших предложение."""
    operations = [record for record in records if record["kind"] == "crm"]
    failed = sum(record["error"] in CRM_FAILURES for record in operations)
    approvals = [record for record in operations if record["name"] in APPROVE_NAMES]
    unmatched = sum(record["error"] == NOT_FOUND for record in approvals)
    by_error = Counter(f"{record['name']} {record['error']}" for record in operations if record["error"])
    return {
        "errors": make_ratio(failed, len(operations)),
        "approve_not_found": make_ratio(unmatched, len(approvals)),
        "by_error": dict(by_error.most_common()),
    }


def ttft_slis(records: list[dict]) -> tuple[dict, dict]:
    """Распределение TTFT по вызовам с первым токеном и доля вызовов без первого токена до дедлайна."""
    calls = [record for record in records if record["kind"] == "llm"]
    ttft = [record["ttft_ms"] for record in calls if record["ttft_ms"] is not None]
    missing = sum(record["ttft_ms"] is None and record["error"] == TIMEOUT for record in calls)
    return describe_spread(ttft), make_ratio(missing, len(calls))


def step_slis(episodes: list[Episode]) -> dict:
    """Шаги и вызовы модели на эпизод, шаги на кейс."""
    by_case = Counter()
    for item in episodes:
        by_case[item.case] += len(item.children) + 1
    return {
        "per_episode": describe_spread([len(item.children) + 1 for item in episodes]),
        "llm_calls_per_episode": describe_spread([len(llm_calls(item)) for item in episodes]),
        "per_case": describe_spread(list(by_case.values())),
    }


def position_label(low: int, high: int | None) -> str:
    """Корзина номеров эпизода -> подпись."""
    if high is None:
        return f"{low}+"
    return str(low) if low == high else f"{low}-{high}"


def input_by_position(episodes: list[Episode]) -> list[dict]:
    """Средний размер входа модели по номеру эпизода в кейсе: видно, растет ли контекст с историей."""
    rows = []
    for low, high in POSITION_BUCKETS:
        bucket = [item for item in episodes if item.position >= low and (high is None or item.position <= high)]
        tokens = [max(record["tokens_in"] for record in llm_calls(item)) for item in bucket if llm_calls(item)]
        estimated = [
            max(context["estimated_tokens"] for context in contexts(item)) for item in bucket if contexts(item)
        ]
        if not tokens:
            continue
        rows.append(
            {
                "position": position_label(low, high),
                "episodes": len(tokens),
                "tokens_in_mean": round(sum(tokens) / len(tokens), 1),
                "estimated_tokens_mean": round(sum(estimated) / len(estimated), 1) if estimated else None,
            }
        )
    return rows


def is_trimmed(context: dict) -> bool:
    """Сборщик контекста вытеснил карточки или цитаты."""
    return bool(context["cards_omitted"]) or context["quotes_dropped"] > 0


def user_payload(prompt: str) -> dict:
    """Промпт вызова модели -> JSON первого сообщения user: events или question и cards."""
    first_user = next(message for message in json.loads(prompt) if message["role"] == "user")
    return json.loads(first_user["content"])


def events_text(payload: dict) -> str:
    """Тексты events вызова модели; у вызова answer events нет."""
    return " ".join(event["text"] for event in payload.get("events", []))


def mentioned_purchases(text: str, cards: dict[str, dict]) -> set[str]:
    """Закупки, о которых говорит текст: номер или relevance > 0, как у сборщика контекста."""
    relevant = {purchase_id for purchase_id, fields in cards.items() if relevance(fields, text) > 0}
    return set(PURCHASE_ID.findall(text)) | relevant


def chunk_mentions(record: dict) -> tuple[set[str], list[str]]:
    """Вызов модели по куску -> упомянутые куском закупки и карточки в контексте."""
    payload = user_payload(record["prompt"])
    return mentioned_purchases(events_text(payload), payload["cards"]), record["args"]["context"]["cards_shown"]


def context_relevance(calls: list[dict]) -> tuple[dict, dict]:
    """Вызовы по куску -> доля с неупомянутой карточкой среди кусков со ссылкой и доля кусков без ссылки.

    Упоминание решается как в trim_request: номер P-... в тексте куска или relevance > 0. Кусок
    без единого упоминания не говорит, какая карточка нужна, поэтому он не входит в знаменатель
    первой доли и считается отдельно.
    """
    mentions = [chunk_mentions(record) for record in calls]
    referenced = [(mentioned, shown) for mentioned, shown in mentions if mentioned]
    irrelevant = sum(any(purchase_id not in mentioned for purchase_id in shown) for mentioned, shown in referenced)
    return make_ratio(irrelevant, len(referenced)), make_ratio(len(calls) - len(referenced), len(calls))


def is_hit(record: dict) -> bool:
    """Вызов инструмента нашел закупку или источники."""
    result = record["result"]
    return result["ok"] and bool(result["data"].get("candidates") or result["data"].get("fragments"))


def memory_slis(episodes: list[Episode], records: list[dict]) -> dict:
    """Метрики состояния памяти: рост входа, вытеснение, нерелевантные карточки, попадания инструментов."""
    with_context = [item for item in episodes if contexts(item)]
    traced_calls = [
        record
        for item in episodes
        for record in llm_calls(item)
        if "context" in record["args"] and record["prompt"] is not None and events_text(user_payload(record["prompt"]))
    ]
    hits = {}
    for name in HIT_TOOLS:
        calls = [record for record in records if record["kind"] == "tool" and record["name"] == name]
        answered = [record for record in calls if record["result"] is not None]
        hits[name] = make_ratio(sum(is_hit(record) for record in answered), len(answered))
    called = [record for item in episodes for record in llm_calls(item)]
    estimated = [context["estimated_tokens"] for item in episodes for context in contexts(item)]
    irrelevant, no_reference = context_relevance(traced_calls)
    return {
        "input_by_position": input_by_position(episodes),
        "tokens_in_max": max((record["tokens_in"] for record in called), default=None),
        "estimated_tokens_max": max(estimated, default=None),
        "trimming": make_ratio(
            sum(any(is_trimmed(c) for c in contexts(item)) for item in with_context), len(with_context)
        ),
        "irrelevant_context": irrelevant,
        "no_reference": no_reference,
        "tool_hits": hits,
    }


def latency_bins(values: list[float]) -> list[dict]:
    """Задержки -> столбцы гистограммы по LATENCY_EDGES_MS."""
    counts = [0] * (len(LATENCY_EDGES_MS) + 1)
    for value in values:
        counts[sum(value >= edge for edge in LATENCY_EDGES_MS)] += 1
    edges = [0, *LATENCY_EDGES_MS]
    labels = [f"{fmt_ms(low)}-{fmt_ms(high)}" for low, high in zip(edges, edges[1:], strict=False)]
    labels.append(f"≥{fmt_ms(LATENCY_EDGES_MS[-1])}")
    # Под столбцом только нижняя граница: полные интервалы не помещаются по ширине телефона
    ticks = [*(fmt_ms(edge) for edge in edges[:-1]), labels[-1]]
    return [
        {"label": label, "tick": tick, "count": count} for label, tick, count in zip(labels, ticks, counts, strict=True)
    ]


def step_bins(values: list[int]) -> list[dict]:
    """Шаги на эпизод -> столбцы по одному значению, хвост от STEPS_CAP в последнем."""
    top = min(max(values, default=1), STEPS_CAP)
    counts = Counter(min(value, STEPS_CAP) for value in values)
    return [
        {"label": label, "tick": label, "count": counts[steps]}
        for steps in range(1, top + 1)
        for label in [f"≥{steps}" if steps == STEPS_CAP else str(steps)]
    ]


def slowest(episodes: list[Episode]) -> list[dict]:
    """Самые долгие эпизоды с trace_id: по нему шаг ищется в trace.jsonl и Phoenix."""
    ordered = sorted(episodes, key=lambda item: item.latency_ms, reverse=True)[:SLOWEST_SHOWN]
    return [
        {
            "trace_id": item.trace_id,
            "case_id": item.case[0],
            "repeat": item.case[1],
            "episode": item.episode,
            "name": item.name,
            "latency_ms": item.latency_ms,
            "steps": len(item.children) + 1,
            "stop_reason": item.stop_reason,
        }
        for item in ordered
    ]


def telemetry_slis(records: list[dict]) -> dict:
    """Записи телеметрии -> все SLI, гистограммы и хвост."""
    episodes = group_episodes(records)
    ttft, no_first_token = ttft_slis(records)
    return {
        "records": len(records),
        "cases": len({item.case for item in episodes}),
        "episodes": len(episodes),
        "ttft_ms": ttft,
        "ttft_no_first_token": no_first_token,
        "latency_ms": latency_slis(episodes),
        "cost_rub": cost_slis(episodes),
        "stop_reasons": stop_slis(episodes),
        "tool_errors": tool_error_slis(records),
        "crm": crm_slis(records),
        "steps": step_slis(episodes),
        "memory": memory_slis(episodes, records),
        "histograms": {
            name: latency_bins([item.latency_ms for item in episodes if item.name == name]) for name in UNIT_NAMES
        }
        | {"steps_per_episode": step_bins([len(item.children) + 1 for item in episodes])},
        "slowest": slowest(episodes),
    }


def run_slis(run_dir: Path) -> dict:
    """Папка прогона -> SLI по всем повторам вместе и по каждому повтору."""
    records, source = read_records(run_dir)
    repeats = sorted({record["repeat"] for record in records})
    by_repeat = [
        {"repeat": repeat, **telemetry_slis([record for record in records if record["repeat"] == repeat])}
        for repeat in repeats
    ]
    return {"name": run_dir.name, "source": source, **telemetry_slis(records), "by_repeat": by_repeat}


def build_dashboard(run_dirs: list[Path]) -> dict:
    """Прогоны -> dashboard.json: определения и SLI каждого прогона."""
    return {"definitions": DEFINITIONS, "runs": [run_slis(run_dir) for run_dir in run_dirs]}


def fmt_ms(value: float | None) -> str:
    """Миллисекунды для подписи: от секунды - в секундах."""
    if value is None:
        return NO_DATA
    # Сравнение после округления до сотых: 999.996 мс иначе выйдет подписью "1000.00 мс"
    if round(value, 2) >= 1000:
        return f"{value / 1000:g} с" if value % 1000 == 0 else f"{value / 1000:.1f} с"
    return f"{value:g} мс" if float(value).is_integer() else f"{value:.2f} мс"


def fmt_number(value: float | None, digits: int = 1) -> str:
    """Число для плитки; неопределенное - нет данных."""
    return NO_DATA if value is None else f"{value:.{digits}f}"


def fmt_ratio(metric: dict, empty: str = NO_DATA) -> str:
    """Доля в процентах с числителем и знаменателем."""
    if metric["value"] is None:
        return empty
    return f"{metric['value']:.1%} ({metric['numerator']}/{metric['denominator']})"


def render_tile(label: str, value: str, note: str = "") -> str:
    """Плитка с одним значением."""
    note_html = f'<div class="note">{html.escape(note)}</div>' if note else ""
    return (
        f'<div class="tile"><div class="label">{html.escape(label)}</div><b>{html.escape(value)}</b>{note_html}</div>'
    )


def render_table(header: list[str], rows: list[list[str]]) -> str:
    """HTML-таблица с прокруткой по ширине на телефоне."""
    head = "".join(f"<th>{html.escape(cell)}</th>" for cell in header)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def svg_bars(title: str, bins: list[dict]) -> str:
    """Гистограмма столбцами SVG; число над столбцом, интервал и число в подсказке."""
    total = sum(item["count"] for item in bins)
    if not total:
        return f"<figure><figcaption>{html.escape(title)}</figcaption><p class='note'>{NO_DATA}</p></figure>"
    # Ширина как у экрана телефона: шрифт подписей не уменьшается при масштабировании
    width, height, top, bottom = 360, 150, 16, 24
    slot = width / len(bins)
    peak = max(item["count"] for item in bins)
    marks = []
    for index, item in enumerate(bins):
        bar = (height - top - bottom) * item["count"] / peak
        x = index * slot + 2
        center = x + slot / 2 - 2
        y = height - bottom - bar
        marks.append(
            f"<g><title>{html.escape(item['label'])}: {item['count']}</title>"
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{slot - 4:.1f}" height="{bar:.1f}" rx="4" class="bar"/>'
            f'<text x="{center:.1f}" y="{y - 4:.1f}" class="value">{item["count"] or ""}</text>'
            f'<text x="{center:.1f}" y="{height - bottom + 14:.1f}" class="tick">{html.escape(item["tick"])}</text></g>'
        )
    return (
        f"<figure><figcaption>{html.escape(title)}, n={total}</figcaption>"
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">'
        f'<line x1="0" x2="{width}" y1="{height - bottom}" y2="{height - bottom}" class="axis"/>'
        f"{''.join(marks)}</svg></figure>"
    )


def spread_row(label: str, metric: dict, fmt: Callable[[float | None], str] = fmt_ms) -> list[str]:
    """Строка таблицы распределения."""
    return [label, str(metric["n"]), fmt(metric["mean"]), fmt(metric["p50"]), fmt(metric["p95"]), fmt(metric["max"])]


def format_rub(value: float | None) -> str:
    """Рубли с точностью до сотой копейки."""
    return fmt_number(value, 4)


def format_steps(value: float | None) -> str:
    """Число шагов."""
    return fmt_number(value, 2)


def fmt_pair(metric: dict) -> str:
    """P50 / P95 распределения задержки."""
    return f"{fmt_ms(metric['p50'])} / {fmt_ms(metric['p95'])}"


REPEAT_ROWS = (
    ("Эпизодов", lambda run: str(run["episodes"])),
    ("TTFT P50 / P95", lambda run: fmt_pair(run["ttft_ms"])),
    ("Нет первого токена до дедлайна", lambda run: fmt_ratio(run["ttft_no_first_token"])),
    ("E2E process_episode P50 / P95", lambda run: fmt_pair(run["latency_ms"]["process_episode"])),
    ("E2E process_episode max", lambda run: fmt_ms(run["latency_ms"]["process_episode"]["max"])),
    ("E2E answer_query P50 / P95", lambda run: fmt_pair(run["latency_ms"]["answer_query"])),
    ("Эскалации (clarify)", lambda run: fmt_ratio(run["stop_reasons"]["escalation"])),
    ("Отказы", lambda run: fmt_ratio(run["stop_reasons"]["failure"])),
    ("Ошибки операций CRM", lambda run: fmt_ratio(run["crm"]["errors"])),
    ("Закупщик не нашел предложение", lambda run: fmt_ratio(run["crm"]["approve_not_found"])),
    ("Руб. на эпизод, локально", lambda run: format_rub(run["cost_rub"]["local"]["per_episode"]["mean"])),
)


def repeats_table(run: dict) -> str:
    """Ключевые SLI по каждому повтору и по всем вместе; при одном повторе таблицы нет."""
    if len(run["by_repeat"]) < 2:
        return ""
    header = ["SLI", *(f"повтор {item['repeat']}" for item in run["by_repeat"]), "все повторы"]
    rows = [[label, *(value(item) for item in run["by_repeat"]), value(run)] for label, value in REPEAT_ROWS]
    return f"<h3>По повторам</h3>{render_table(header, rows)}"


def run_section(run: dict) -> str:
    """Секция одного прогона."""
    latency, cost, stop, memory = run["latency_ms"], run["cost_rub"], run["stop_reasons"], run["memory"]
    tiles = [
        render_tile(
            "TTFT P50 / P95",
            fmt_pair(run["ttft_ms"]),
            f"без первого токена до дедлайна: {fmt_ratio(run['ttft_no_first_token'])}",
        ),
        render_tile(
            "E2E process_episode P50 / P95",
            f"{fmt_ms(latency['process_episode']['p50'])} / {fmt_ms(latency['process_episode']['p95'])}",
        ),
        render_tile(
            "E2E answer_query P50 / P95",
            f"{fmt_ms(latency['answer_query']['p50'])} / {fmt_ms(latency['answer_query']['p95'])}",
        ),
        render_tile("Эскалации (clarify)", fmt_ratio(stop["escalation"])),
        render_tile("Отказы", fmt_ratio(stop["failure"]), "budget_exhausted, timeout, invalid_output, tool_error"),
        render_tile("Ошибки инструментов", fmt_ratio(run["tool_errors"]["share"], NO_TOOL_CALLS)),
        render_tile("Ошибки операций CRM", fmt_ratio(run["crm"]["errors"], NO_CRM_CALLS), "conflict, write_failed"),
        render_tile(
            "Закупщик не нашел предложение",
            fmt_ratio(run["crm"]["approve_not_found"], NO_CRM_CALLS),
            "approve not_found",
        ),
        render_tile("Шагов на эпизод", format_steps(run["steps"]["per_episode"]["mean"]), "среднее"),
        render_tile("Руб. на эпизод, локально", format_rub(cost["local"]["per_episode"]["mean"]), "среднее"),
        render_tile(
            "Руб. на эпизод, облако", format_rub(cost["cloud"]["per_episode"]["mean"]), "те же токены, GigaChat Pro"
        ),
    ]
    distributions = render_table(
        ["Величина", "n", "среднее", "P50", "P95", "max"],
        [
            spread_row("TTFT", run["ttft_ms"]),
            spread_row("E2E process_episode", latency["process_episode"]),
            spread_row("E2E answer_query", latency["answer_query"]),
            spread_row("Шагов на эпизод", run["steps"]["per_episode"], format_steps),
            spread_row("Вызовов модели на эпизод", run["steps"]["llm_calls_per_episode"], format_steps),
            spread_row("Шагов на кейс", run["steps"]["per_case"], format_steps),
            spread_row("Руб. на эпизод, локально", cost["local"]["per_episode"], format_rub),
            spread_row("Руб. на кейс, локально", cost["local"]["per_case"], format_rub),
            spread_row("Руб. на эпизод, облако", cost["cloud"]["per_episode"], format_rub),
            spread_row("Руб. на кейс, облако", cost["cloud"]["per_case"], format_rub),
        ],
    )
    memory_rows = [
        ["Срабатывания правила вытеснения", fmt_ratio(memory["trimming"])],
        ["Доля шагов с нерелевантным фрагментом в контексте", fmt_ratio(memory["irrelevant_context"])],
        ["Шаги без явной ссылки на закупку", fmt_ratio(memory["no_reference"])],
        *[[f"Попадания {name}", fmt_ratio(metric)] for name, metric in memory["tool_hits"].items()],
        ["Максимум tokens_in на вызов", fmt_number(memory["tokens_in_max"], 0)],
        ["Максимум estimated_tokens", fmt_number(memory["estimated_tokens_max"], 0)],
    ]
    growth = render_table(
        ["Эпизод в кейсе", "эпизодов", "tokens_in, среднее", "estimated_tokens, среднее"],
        [
            [
                row["position"],
                str(row["episodes"]),
                fmt_number(row["tokens_in_mean"]),
                fmt_number(row["estimated_tokens_mean"]),
            ]
            for row in memory["input_by_position"]
        ],
    )
    reasons = ", ".join(f"{reason}: {count}" for reason, count in stop["by_reason"].items()) or NO_DATA
    errors = ", ".join(f"{code}: {count}" for code, count in run["tool_errors"]["by_error"].items()) or "нет"
    crm_errors = ", ".join(f"{code}: {count}" for code, count in run["crm"]["by_error"].items()) or "нет"
    tail = render_table(
        ["trace_id", "кейс", "эпизод", "шаг", "E2E", "шагов", "stop_reason"],
        [
            [
                item["trace_id"],
                f"{item['case_id']} r{item['repeat']}",
                str(item["episode"]),
                item["name"],
                fmt_ms(item["latency_ms"]),
                str(item["steps"]),
                item["stop_reason"],
            ]
            for item in run["slowest"]
        ],
    )
    charts = "".join(
        [
            svg_bars("E2E process_episode, подпись - нижняя граница столбца", run["histograms"]["process_episode"]),
            svg_bars("E2E answer_query, подпись - нижняя граница столбца", run["histograms"]["answer_query"]),
            svg_bars("Шагов на эпизод", run["histograms"]["steps_per_episode"]),
        ]
    )
    return (
        f"<section><h2>{html.escape(run['name'])}</h2>"
        f"<p class='note'>{html.escape(run['source'])}: {run['records']} записей, {run['cases']} кейсов с повторами, "
        f"{run['episodes']} эпизодов</p>"
        f"<div class='tiles'>{''.join(tiles)}</div>"
        f"{repeats_table(run)}"
        f"<h3>Распределения</h3>{distributions}"
        f"<p class='note'>stop_reason: {html.escape(reasons)}. Коды ошибок инструментов: {html.escape(errors)}. "
        f"Ошибки операций CRM по действиям: {html.escape(crm_errors)}</p>"
        f"<h3>Гистограммы</h3><div class='charts'>{charts}</div>"
        f"<h3>Память</h3>{render_table(['SLI', 'значение'], memory_rows)}"
        f"<h4>Вход модели по номеру эпизода в кейсе</h4>{growth}"
        f"<h3>Хвост: самые долгие эпизоды</h3>{tail}</section>"
    )


STYLE = """
:root { --surface: #ffffff; --page: #f9f9f9; --ink: #191919; --ink-2: #666666; --bar: #257de0; --line: #e0e0e0; }
@media (prefers-color-scheme: dark) {
  :root { --surface: #191919; --page: #0b0b0b; --ink: #efefef; --ink-2: #9c9c9c; --bar: #338ced; --line: #383838; }
}
body { margin: 0; background: var(--page); color: var(--ink); font: 15px/1.45 system-ui, sans-serif; }
main { max-width: 960px; margin: 0 auto; padding: 16px; }
section, details { background: var(--surface); border-radius: 8px; padding: 16px; margin: 16px 0; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 8px; }
.tile { border: 1px solid var(--line); border-radius: 6px; padding: 8px; }
.tile b { font-size: 17px; }
.label, .note, figcaption { color: var(--ink-2); font-size: 13px; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid var(--line); white-space: nowrap; }
/* Подпись строки переносится, чтобы числа справа были видны без прокрутки */
td:first-child { white-space: normal; min-width: 120px; }
.charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 8px; }
figure { margin: 0; }
svg { width: 100%; height: auto; }
.bar { fill: var(--bar); }
.axis { stroke: var(--line); }
.value, .tick { fill: var(--ink-2); font-size: 10px; text-anchor: middle; }
dt { font-weight: 600; margin-top: 8px; }
dd { margin: 0; color: var(--ink-2); }
"""


def render_html(dashboard: dict) -> str:
    """dashboard.json -> автономная HTML-страница без внешних скриптов."""
    sections = "".join(run_section(run) for run in dashboard["runs"])
    definitions = "".join(
        f"<dt>{html.escape(name)}</dt><dd>{html.escape(text)}</dd>" for name, text in dashboard["definitions"].items()
    )
    names = ", ".join(run["name"] for run in dashboard["runs"])
    return (
        '<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>SLI: {html.escape(names)}</title><style>{STYLE}</style></head><body><main>"
        f"<h1>SLI по телеметрии</h1><p class='note'>Прогоны: {html.escape(names)}. "
        "Числа только из trace.jsonl или log.jsonl, без оценок качества.</p>"
        f"{sections}<details><summary>Определения</summary><dl>{definitions}</dl></details>"
        "</main></body></html>"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Аргументы CLI."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="папки прогонов snab.run")
    parser.add_argument("--out", type=Path, required=True, help="путь к dashboard.html")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Чтение телеметрии прогонов, dashboard.json и dashboard.html."""
    args = parse_args(argv)
    try:
        dashboard = build_dashboard(args.runs)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.out.with_name("dashboard.json")
    json_path.write_text(json.dumps(dashboard, ensure_ascii=False, indent=2), encoding="utf-8")
    args.out.write_text(render_html(dashboard), encoding="utf-8")
    print(f"{args.out}, {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
