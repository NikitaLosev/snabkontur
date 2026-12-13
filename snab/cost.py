"""Стоимость шага в рублях по формулам раздела 3 design doc.

Локальная модель: доля ноутбука под нагрузкой (амортизация) и электричество за время вызова.
Для сравнения с облаком - те же токены по тарифу GigaChat Pro: в облаке каждый вызов
тарифицирует весь вход, кэш префикса Ollama там не помогает.
"""

# Верхняя оценка цены ноутбука, 36 месяцев службы, 164,3 рабочих часа в месяц (раздел 3)
LAPTOP_PRICE_RUB = 100_000
LAPTOP_MONTHS = 36
WORK_HOURS_PER_MONTH = 164.3
# Средняя мощность MacBook Pro 14 M1 Pro под нагрузкой и бытовой тариф Москвы с 01.10.2026
POWER_KW = 0.0495
TARIFF_RUB_PER_KWH = 8.90
LOCAL_RUB_PER_HOUR = LAPTOP_PRICE_RUB / LAPTOP_MONTHS / WORK_HOURS_PER_MONTH + POWER_KW * TARIFF_RUB_PER_KWH
# GigaChat Pro с НДС, тарифы для юрлиц от 19.11.2026
CLOUD_RUB_PER_1K_TOKENS = 0.50
SECONDS_PER_HOUR = 3600
MS_PER_SECOND = 1000


def local_cost_rub(latency_ms: float) -> float:
    """Время вызова модели -> рубли локальной конфигурации: амортизация и электричество."""
    return latency_ms / MS_PER_SECOND / SECONDS_PER_HOUR * LOCAL_RUB_PER_HOUR


def cloud_cost_rub(tokens_in: int, tokens_out: int) -> float:
    """Токены вызова -> рубли того же вызова в облаке по тарифу GigaChat Pro."""
    return (tokens_in + tokens_out) / 1000 * CLOUD_RUB_PER_1K_TOKENS
