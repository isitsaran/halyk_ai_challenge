"""
Конвертация сумм леджера в USD по историческому курсу на дату транзакции.

Договоры в датасете (проверено по всем упоминаниям "курс" во всех документах)
не содержат зафиксированного числового курса конвертации — только формулировку
"по курсу Кредитора, действующему на дату зачисления". Это означает, что конвертация
должна идти по историческому курсу на конкретную дату, а не по единому фиксированному
числу и не "на глаз" от LLM.

Стратегия:
1. Пробуем получить реальный исторический курс через бесплатный API (frankfurter.app,
   данные ЕЦБ, без ключа). Результат кэшируется по дате, чтобы не дёргать API повторно.
2. Если сеть недоступна (например, в песочнице с ограничением egress) — используем
   FALLBACK_RATES как явно помеченное приближение и логируем это для каждой такой
   транзакции, чтобы это было видно и проверяемо, а не спрятано.

ВАЖНО: FALLBACK_RATES — приближённые средние по 2025 году, не собранные из
конкретного авторитетного источника на момент написания. Перед финальной сдачей
замени на актуальные значения или убедись, что живой API реально отвечает
в вашей рабочей среде (не в песочнице с ограниченной сетью).

=== ИЗМЕНЕНИЯ (миграция на Groq) ===
Сама логика конвертации (курс на дату, положительная/отрицательная сумма, USD как
identity) — проверена и багов не найдено, оставлена как есть; это то, что уже
гарантирует, что LLM получает верную математику ДО промпта (п.5 задачи).

Единственное изменение — производительность: исходная версия читала и писала
.cache/fx_rates_cache.json на ДИСК на каждой отдельной транзакции внутри цикла
(десятки лишних файловых I/O на один сценарий). Теперь кэш загружается один раз
в начале convert_ledger_to_usd() и сохраняется один раз в конце. Это не меняет
результат конвертации ни на цент — только устраняет лишний I/O, который иначе
складывается с новым троттлингом (GROQ_DELAY_SECONDS в pipeline.py) в заметное
время выполнения на 12 сценариях.
"""
import os
import json
import logging

logger = logging.getLogger(__name__)

CACHE_PATH = os.path.join(".cache", "fx_rates_cache.json")

# Приближённые fallback-курсы (валюта -> USD), использовать только если живой API
# недоступен. ЗАМЕНИТЕ на проверенные значения перед сдачей, если полагаетесь на fallback.
FALLBACK_RATES = {
    "EUR": 1.08,
    "USD": 1.0,
}


def _load_cache() -> dict:
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_cache(cache: dict):
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def _fetch_live_rate(currency: str, date: str):
    """Один живой запрос к frankfurter.app. Возвращает rate или None при любой ошибке."""
    try:
        import requests
        resp = requests.get(
            f"https://api.frankfurter.app/{date}",
            params={"from": currency, "to": "USD"},
            timeout=5,
        )
        resp.raise_for_status()
        return resp.json()["rates"]["USD"]
    except Exception as e:
        logger.warning(f"Живой курс {currency}->USD на {date} недоступен ({e}), беру fallback.")
        return None


def get_rate_to_usd(currency: str, date: str, cache: dict = None) -> tuple:
    """
    Возвращает (rate, source) где rate конвертирует 1 единицу currency в USD,
    а source — "live" или "fallback" (для аудита/логов).

    Если cache передан явно (dict) — читает/пишет в него без обращения к диску
    (используется convert_ledger_to_usd для батч-конвертации). Если не передан —
    ведёт себя как раньше: читает и сохраняет .cache/fx_rates_cache.json сама
    (сохранено для обратной совместимости, если функция вызывается отдельно).
    """
    currency = currency.upper()
    if currency == "USD":
        return 1.0, "identity"

    owns_cache = cache is None
    if owns_cache:
        cache = _load_cache()

    cache_key = f"{currency}_{date}"
    if cache_key in cache:
        return cache[cache_key]["rate"], cache[cache_key]["source"]

    rate = _fetch_live_rate(currency, date)
    source = "live"
    if rate is None:
        rate = FALLBACK_RATES.get(currency)
        source = "fallback"
        if rate is None:
            raise ValueError(f"Нет fallback-курса для валюты {currency} — добавь в FALLBACK_RATES.")

    cache[cache_key] = {"rate": rate, "source": source}
    if owns_cache:
        _save_cache(cache)
    return rate, source


def convert_ledger_to_usd(df):
    """
    Добавляет к DataFrame колонки:
      - amount_usd: сумма, приведённая к USD
      - fx_rate: применённый курс (1.0 для уже-USD)
      - fx_source: "identity" / "live" / "fallback"
    Не изменяет исходную колонку amount — сохраняет полный аудиторский след.
    """
    df = df.copy()
    cache = _load_cache()  # один диск-read на весь батч, а не на каждую строку

    rates, sources = [], []
    for _, row in df.iterrows():
        rate, source = get_rate_to_usd(row["currency"], row["date"], cache=cache)
        rates.append(rate)
        sources.append(source)

    _save_cache(cache)  # один диск-write на весь батч

    df["fx_rate"] = rates
    df["fx_source"] = sources
    df["amount_usd"] = (df["amount"] * df["fx_rate"]).round(2)

    non_identity = df[df["fx_source"] != "identity"]
    if not non_identity.empty:
        fallback_count = (non_identity["fx_source"] == "fallback").sum()
        logger.info(
            f"Конвертировано {len(non_identity)} не-USD транзакций "
            f"(из них по fallback-курсу, не по живому API: {fallback_count})."
        )
    return df
