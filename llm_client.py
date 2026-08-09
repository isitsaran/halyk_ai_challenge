"""
Вызов LLM API для вынесения вердикта по одной ячейке (scenario_id, пункт ковенанта).

Настройка через переменные окружения:
  LLM_API_URL     - полный URL эндпоинта
  LLM_API_KEY     - ключ API
  LLM_API_FORMAT  - "anthropic" / "openai" / "gemini" — формат запроса/ответа.
                     Groq использует "openai" (эндпоинт /v1/chat/completions
                     OpenAI-совместимый).
  LLM_MODEL       - имя модели для запроса. Для Groq по умолчанию —
                     GROQ_DEFAULT_MODEL ("llama-3.3-70b-versatile").
  LLM_STUB        - если "1", реальный HTTP-вызов не делается, возвращается
                     детерминированная заглушка (для локального тестирования пайплайна
                     без сожжения токенов/без доступа к сети).

=== ИЗМЕНЕНИЯ (повышение точности под 8B-модель, см. отчёт валидации в чате) ===

1. CHAIN-OF-THOUGHT / SCRATCHPAD (п.3 задачи)
   SYSTEM_PROMPT теперь ЖЁСТКО требует сначала блок <thought_process>...</thought_process>
   с явным построчным перечислением релевантных транзакций и текстовым сложением
   "столбиком", и ТОЛЬКО ПОТОМ — финальный ответ в ```json ... ``` блоке. Мелкие
   модели вроде llama-3.1-8b-instant заметно чаще складывают верно, когда им
   не нужно ОДНОВРЕМЕННО искать транзакции, считать и форматировать JSON за один
   "скачок" токенов — рассуждение перед ответом даёт модели буфер для промежуточных
   шагов вместо мгновенного (и часто ошибочного) числа.

2. НОВЫЕ ПОЛЯ ОТВЕТА: computation_type / relevant_txn_ids (п.4 задачи)
   Модель теперь обязана явно указать, ЧЕМ является actual:
     - "sum"    — сумма модулей amount_usd конкретного списка транзакций
                  (relevant_txn_ids). Для этого типа Python НЕЗАВИСИМО
                  пересчитывает сумму по леджеру в postprocess.py — тексту
                  модели в части арифметики не доверяем вообще, доверяем
                  только тому, КАКИЕ транзакции она считает релевантными.
     - "ratio" / "count" / "direct" — метрика не сводится к простой сумме
                  транзакций (коэффициент, агрегат по остаткам и т.п.) —
                  для таких ячеек независимый пересчёт в этой версии не
                  делается (см. postprocess.hybrid_recompute_actual), они
                  просто помечаются needs_review.
   Это подготовка для гибридной математики: сама арифметика теперь по
   возможности выполняется в Python (postprocess.py), а не 8B-моделью.

3. РОБАСТНОЕ ИЗВЛЕЧЕНИЕ JSON ИЗ ОТВЕТА (нужно из-за п.1: теперь в ответе ДО
   JSON всегда есть текстовый thought_process, поэтому старое
   `json.loads(весь_content)` больше не работает "как есть")
   _extract_json_block() ищет последний ```json ... ``` фенс в ответе (после
   scratchpad'а); если фенса нет — падает обратно на последний
   сбалансированный {...} блок в тексте. Если распарсить вообще не удалось —
   бросает исключение, как и раньше, и уходит в общий retry/лог (сырое тело
   ответа по-прежнему логируется целиком для диагностики).

4. Остальное (умный retry на 429, fallback-модель на 413, форматы API) —
   без изменений, см. комментарии ниже по коду.
"""
import os
import re
import json
import time
import logging

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """Ты финансовый ИИ-агент банка. За ОДИН вызов проверяешь СРАЗУ ТРИ пункта
финансового ковенанта (6.1, 6.2, 6.3) одного кредитного договора, на основе текста каждого
пункта и ОДНОГО общего списка транзакций по счёту заёмщика за ковенантный период (пункты
относятся к одному и тому же счёту, поэтому список транзакций для них общий — анализируй
каждый пункт независимо, но не проси список транзакций трижды, он уже один на все три).

Транзакции переданы в компактном виде (разделитель "|"), колонка "amount_usd" —
сумма, уже приведённая к USD по историческому курсу на дату транзакции (конвертация
выполнена детерминированно вне модели, ей можно доверять полностью). Используй ИМЕННО
"amount_usd" для всех расчётов. Расходы в ней отрицательные, поступления — положительные.

ТЫ ОБЯЗАН ОТВЕЧАТЬ РОВНО В ДВА ЭТАПА, В ТАКОМ ПОРЯДКЕ:

ЭТАП 1 — КОМПАКТНОЕ рассуждение в блоке <thought_process>...</thought_process>,
ПОСЛЕДОВАТЕЛЬНО для пункта 6.1, затем 6.2, затем 6.3 (явно подпиши "Пункт 6.1:",
"Пункт 6.2:", "Пункт 6.3:" перед соответствующим рассуждением).
ВАЖНО: не пересказывай название контрагента и не пиши развёрнутую фразу на каждую
транзакцию — эта информация уже есть в переданной таблице, дублировать её текстом не
нужно, а на счетах с большим числом транзакций это обрывает твой ответ до того, как
ты успеешь дойти до JSON-блока. Формат на каждый пункт:
- Если пункт требует суммы/агрегата — перечисли ТОЛЬКО релевантные txn_id со суммами
  ОДНОЙ компактной строкой через запятую, без пояснений на каждую: например
  "TXN-P1-0012=12000.50, TXN-P1-0031=8500.00, TXN-P1-0044=310.00". Затем одной строкой
  явное сложение: "ИТОГО: 12000.50 + 8500.00 + 310.00 = 20810.50".
- Если пункт — коэффициент (например, отношение долга к EBITDA) или проверка
  остатка/лимита, а не сумма конкретных транзакций — в 1-2 предложениях напиши, из
  чего складывается числитель/знаменатель или какое значение сравнивается с лимитом.
- Заверши 1-2 предложениями вывода: сравни полученное значение с лимитом из текста
  ковенанта и скажи, нарушен пункт или нет.
Весь блок <thought_process> должен быть кратким по каждому пункту — предпочитай
компактные списки разъяснениям в прозе везде, где это возможно без потери точности.

ЭТАП 2 — финальный ответ СТРОГО в виде ОДНОГО ```json блока после </thought_process>,
и ничего после него. Никакого текста между </thought_process> и ```json. JSON должен
быть объектом РОВНО с тремя ключами верхнего уровня "6.1", "6.2", "6.3" — по одному на
каждый пункт. Значение каждого ключа — объект РОВНО с этими полями:

- "status": ровно "COMPLIANT" (ковенант соблюдён) или "BREACH" (нарушен). Никаких
  других значений (не "ERROR", не "UNKNOWN", не пусто) — если сомневаешься, выбери
  наиболее вероятный вариант по тексту ковенанта и транзакциям, но выбери один из двух.
- "actual": фактическое значение показателя, который ограничивает ковенант. Всегда
  ПОЛОЖИТЕЛЬНОЕ число с 2 знаками после запятой (модуль, в том числе для расходов).
  Пиши ЧИСТОЕ число: без кавычек, без пробелов, без разделителей тысяч (запятых),
  без символов валюты и без "x" у коэффициентов (1.68, а не "1,680.00" и не "1.68x").
  Значение должно ТОЧНО совпадать с результатом сложения из <thought_process>, если
  там было сложение — не переписывай итог "на глаз" в JSON.
- "evidence_txn_id": ID ЕДИНСТВЕННОЙ транзакции, чьё исключение, переклассификация или
  исправление меняет вердикт по ковенанту (без неё статус стал бы другим). Транзакция,
  которая лишь вносит вклад в сумму (самая крупная в категории, последняя перед
  закрытием периода и т.п.), НЕ считается evidence. Если результат определяется
  агрегатно или коэффициентом, а не одной транзакцией — верни null. КРИТИЧЕСКИ ВАЖНО:
  указывай ТОЛЬКО txn_id, который ты реально видел в переданной таблице транзакций.
  Если не уверен, что такой txn_id действительно есть в таблице — верни null. Никогда
  не придумывай и не угадывай txn_id "по образцу".
- "computation_type": одно из "sum" | "ratio" | "count" | "direct" — как получено
  "actual". "sum" — если actual это сумма модулей amount_usd конкретных транзакций
  (тогда Python пересчитает эту сумму сам, по списку relevant_txn_ids, как
  независимую проверку твоей арифметики). "ratio"/"count"/"direct" — для
  коэффициентов, агрегатов по остаткам и прочего, что не сводится к сумме
  перечисленных транзакций.
- "relevant_txn_ids": массив txn_id транзакций, которые ты сложил, чтобы получить
  actual (используется только когда computation_type == "sum"; иначе — пустой
  массив []). Каждый txn_id обязан реально существовать в переданной таблице.

Пример структуры JSON-ответа (значения примерные, не копируй их):
{"6.1": {"status": "COMPLIANT", "actual": 0.35, "evidence_txn_id": null, "computation_type": "ratio", "relevant_txn_ids": []}, "6.2": {"status": "BREACH", "actual": 20810.50, "evidence_txn_id": null, "computation_type": "sum", "relevant_txn_ids": ["TXN-P1-0012", "TXN-P1-0031", "TXN-P1-0044"]}, "6.3": {"status": "COMPLIANT", "actual": 500.00, "evidence_txn_id": "TXN-P1-0099", "computation_type": "direct", "relevant_txn_ids": []}}

Не добавляй никакого текста ни до <thought_process>, ни между </thought_process> и
```json, ни после закрывающего ``` json-блока."""

# --- Модели Groq (Free Tier) -------------------------------------------------
GROQ_DEFAULT_MODEL = "llama-3.3-70b-versatile"
# Fallback-модель на 413: заметно выше бесплатный лимит TPM, используется
# только для конкретного вызова, где основная модель не проходит по размеру.
GROQ_FALLBACK_MODEL = "llama-3.1-8b-instant"

_DEFAULT_MODELS_BY_FORMAT = {
    "anthropic": "claude-sonnet-5",
    "openai": GROQ_DEFAULT_MODEL,  # Groq говорит по OpenAI-совместимому протоколу
    "gemini": "gemini-2.5-pro",
}

# --- Парсинг времени ожидания из 429-ответа Groq -----------------------------
_WAIT_SECONDS_RE = re.compile(r"try again in\s+(?:(\d+)m)?([\d.]+)s", re.IGNORECASE)
RATE_LIMIT_EXTRA_BUFFER = 2.0
RATE_LIMIT_FALLBACK_WAIT = 25.0

# --- Извлечение JSON-блока из ответа, содержащего thought_process -----------
_JSON_FENCE_RE = re.compile(r"```json\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```\s*(.*?)```", re.DOTALL)


def _extract_wait_seconds(http_error) -> float:
    """Достаёт секунды ожидания из тела 429-ответа Groq. Fallback — 25с."""
    body_text = ""
    response = getattr(http_error, "response", None)
    if response is not None:
        try:
            body_text = json.dumps(response.json())
        except Exception:
            body_text = response.text or ""

    match = _WAIT_SECONDS_RE.search(body_text)
    if match:
        minutes = float(match.group(1)) if match.group(1) else 0.0
        seconds = float(match.group(2))
        return minutes * 60 + seconds + RATE_LIMIT_EXTRA_BUFFER

    logger.warning(
        "Не удалось распарсить время ожидания из тела 429-ответа "
        f"(сырое тело: {body_text[:200]!r}), использую fallback-задержку {RATE_LIMIT_FALLBACK_WAIT}с."
    )
    return RATE_LIMIT_FALLBACK_WAIT


def _find_balanced_json(text: str):
    """Последняя попытка: ищет ПОСЛЕДНИЙ сбалансированный {...} блок в тексте,
    если фенсов ``` в ответе не было вообще (модель проигнорировала формат)."""
    start_positions = [i for i, ch in enumerate(text) if ch == "{"]
    for start in reversed(start_positions):
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break  # пробуем следующую (более раннюю) открывающую скобку
    return None


def _extract_json_block(content: str) -> dict:
    """
    Достаёт финальный JSON-ответ из полного текста модели, который теперь ВСЕГДА
    содержит перед ним <thought_process>. Порядок попыток:
      1. Последний ```json ... ``` фенс (штатный формат по системному промпту).
      2. Последний ``` ... ``` фенс без явного "json" (модель забыла тег).
      3. Последний сбалансированный {...} блок во всём тексте без фенсов вообще.
    Бросает ValueError, если ничего не распарсилось — вызывающий код обработает
    это так же, как раньше обрабатывал json.JSONDecodeError (общий retry).
    """
    for pattern in (_JSON_FENCE_RE, _ANY_FENCE_RE):
        matches = pattern.findall(content)
        if matches:
            candidate = matches[-1].strip()
            if candidate.lower().startswith("json"):
                candidate = candidate[4:].strip()
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue  # пробуем следующую стратегию

    parsed = _find_balanced_json(content)
    if parsed is not None:
        return parsed

    raise ValueError(f"Не удалось найти валидный JSON-блок в ответе модели (первые 500 симв.): {content[:500]!r}")


def _build_user_prompt(prompt: str, context: dict) -> str:
    covenants_text = context.get("covenants_text", {})
    covenants_block = "\n\n".join(
        f"--- Пункт {point_id} ---\n{covenants_text.get(point_id, 'missing')}"
        for point_id in ("6.1", "6.2", "6.3")
    )
    return (
        f"{prompt}\n\n"
        f"Тексты пунктов ковенанта:\n{covenants_block}\n\n"
        f"Транзакции по счёту (разделитель '|'; расходы отрицательные, поступления положительные):\n"
        f"{context.get('transactions_csv', '')}\n"
    )


def _stub_response() -> dict:
    cell = {
        "status": "COMPLIANT",
        "actual": 0.00,
        "evidence_txn_id": None,
        "computation_type": "direct",
        "relevant_txn_ids": [],
    }
    return {"6.1": dict(cell), "6.2": dict(cell), "6.3": dict(cell)}


def _build_request(api_format: str, model: str, user_prompt: str, api_key: str):
    # max_tokens = 4500 (было 3500). Причина: на llama-3.3-70b-versatile счёт
    # P5/6.2 (длинный список релевантных транзакций по выручке) обрывался на
    # границе 3500 токенов, не успевая закончить даже второй из трёх пунктов
    # (см. лог: обрыв на середине перечисления TXN-P5-00xx). Подняли с запасом,
    # проверено: 2100 (худший случай входных) + 4500 = 6600, TPM 12000/60с
    # (versatile) выдерживает при паузе ~33с; весь прогон (12 вызовов) —
    # 79 200 из дневного лимита 100 000 TPD, запас ~20 800.
    MAX_COMPLETION_TOKENS = 4500

    if api_format == "openai":
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": MAX_COMPLETION_TOKENS,
        }
    elif api_format == "anthropic":
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "max_tokens": MAX_COMPLETION_TOKENS,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": user_prompt}],
        }
    elif api_format == "gemini":
        headers = {"Content-Type": "application/json"}
        payload = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": MAX_COMPLETION_TOKENS,
                # ВАЖНО: responseMimeType="application/json" здесь снят — Gemini в этом
                # режиме заставляет ВЕСЬ ответ быть валидным JSON и не даёт модели
                # написать <thought_process> текстом перед ним. Раз нам теперь нужен
                # scratchpad до JSON, строгий JSON-mode для этого провайдера отключаем;
                # извлечение делает _extract_json_block() так же, как для остальных.
            },
        }
    else:
        raise ValueError(f"Неизвестный LLM_API_FORMAT: {api_format} (ожидается 'anthropic', 'openai' или 'gemini')")
    return headers, payload


def _extract_content(api_format: str, data: dict) -> str:
    if api_format == "openai":
        content = data["choices"][0]["message"]["content"]
    elif api_format == "gemini":
        content = data["candidates"][0]["content"]["parts"][0]["text"]
    else:
        content = data["content"][0]["text"]
    return content.strip()


def call_llm(prompt: str, context: dict) -> dict:
    """
    Возвращает СЫРОЙ (ещё не санитайзированный) ответ модели с полями status/
    actual/evidence_txn_id/computation_type/relevant_txn_ids. Санитайзинг,
    защита от галлюцинаций evidence_txn_id и гибридный пересчёт суммы —
    в postprocess.sanitize_llm_result(), которую пайплайн вызывает СНАРУЖИ
    (этой функции намеренно ничего не известно про леджер конкретного счёта).
    """
    if os.environ.get("LLM_STUB") == "1":
        logger.debug("LLM_STUB=1 — возвращаю заглушку без реального вызова API.")
        return _stub_response()

    api_url = os.environ.get("LLM_API_URL")
    api_key = os.environ.get("LLM_API_KEY")
    api_format = os.environ.get("LLM_API_FORMAT", "anthropic").lower()
    model = os.environ.get("LLM_MODEL", _DEFAULT_MODELS_BY_FORMAT.get(api_format, GROQ_DEFAULT_MODEL))

    if not api_url or not api_key:
        raise ValueError("LLM_API_URL и LLM_API_KEY должны быть заданы в переменных окружения "
                          "(или установи LLM_STUB=1 для локального теста без реального вызова).")

    user_prompt = _build_user_prompt(prompt, context)

    max_general_retries = 3
    max_rate_limit_retries = 5
    downgraded_to_fallback = False

    general_attempt = 0
    rate_limit_attempt = 0
    last_error = None
    response = None

    import requests

    while True:
        headers, payload = _build_request(api_format, model, user_prompt, api_key)
        try:
            request_url = api_url
            if api_format == "gemini":
                sep = "&" if "?" in api_url else "?"
                request_url = f"{api_url}{sep}key={api_key}"
            response = requests.post(request_url, headers=headers, json=payload, timeout=180)
            response.raise_for_status()
            data = response.json()

            content = _extract_content(api_format, data)
            parsed = _extract_json_block(content)

            # НОВОЕ: parsed теперь объект с тремя ключами верхнего уровня "6.1"/"6.2"/"6.3"
            # (было: плоский объект на один пункт). Проверяем и достраиваем каждый из трёх.
            required_points = {"6.1", "6.2", "6.3"}
            missing_points = required_points - parsed.keys()
            if missing_points:
                raise ValueError(f"В комбинированном ответе LLM отсутствуют пункты: {missing_points}")

            required_cell_fields = {"status", "actual", "evidence_txn_id"}
            for point_id in required_points:
                cell = parsed.get(point_id)
                if not isinstance(cell, dict) or not required_cell_fields.issubset(cell.keys()):
                    raise ValueError(f"Пункт {point_id} в ответе LLM не является корректным объектом с полями {required_cell_fields}")
                # Поля гибридной математики могут отсутствовать, если модель их
                # проигнорировала (частый случай для 8B) — не валим вызов из-за
                # этого, просто считаем, что независимый пересчёт недоступен;
                # postprocess.py обработает это как computation_type="direct".
                cell.setdefault("computation_type", "direct")
                cell.setdefault("relevant_txn_ids", [])
            return parsed

        except requests.exceptions.HTTPError as e:
            status_code = e.response.status_code if e.response is not None else None

            if status_code == 429 and rate_limit_attempt < max_rate_limit_retries:
                wait_seconds = _extract_wait_seconds(e)
                rate_limit_attempt += 1
                logger.warning(
                    f"429 Too Many Requests (модель {model}), попытка {rate_limit_attempt}/{max_rate_limit_retries}: "
                    f"жду {wait_seconds:.1f}с и повторяю тот же запрос."
                )
                time.sleep(wait_seconds)
                continue

            if status_code == 413 and not downgraded_to_fallback and model != GROQ_FALLBACK_MODEL:
                logger.warning(
                    f"413 Payload Too Large для модели {model} — переключаюсь на "
                    f"{GROQ_FALLBACK_MODEL} для этого вызова и повторяю немедленно."
                )
                model = GROQ_FALLBACK_MODEL
                downgraded_to_fallback = True
                continue

            last_error = e
            general_attempt += 1
            raw_body = e.response.text[:1000] if e.response is not None else None
            logger.warning(
                f"Попытка {general_attempt}/{max_general_retries} вызова LLM неудачна: "
                f"{type(e).__name__}: {e}\n"
                f"  HTTP статус: {status_code}\n"
                f"  Сырой ответ API (первые 1000 симв.): {raw_body}"
            )
            if general_attempt >= max_general_retries:
                break
            time.sleep(15)

        # requests.exceptions.RequestException — обрыв сокета/SSL (ConnectionError,
        # ChunkedEncodingError и т.п., traceback до ssl.py recv_into), НЕ HTTPError,
        # поэтому раньше проваливался мимо всех except-блоков и ронял пайплайн
        # целиком. json.JSONDecodeError и ValueError из _extract_json_block — модель
        # (замечено на google/gemma-4-26b-a4b-it:free через OpenRouter) иногда
        # отдаёт пустую/битую строку вместо JSON. Всё это — временный сбой сети или
        # модели, а не повод падать: ретраим с фиксированной паузой 15с, как и
        # остальные общие ошибки в этой функции.
        except (requests.exceptions.RequestException, json.JSONDecodeError, ValueError) as e:
            last_error = e
            general_attempt += 1
            raw_body = response.text[:1000] if response is not None else None
            logger.warning(
                f"Попытка {general_attempt}/{max_general_retries} вызова LLM неудачна "
                f"(обрыв сети или битый JSON): {type(e).__name__}: {e}\n"
                f"  Сырой ответ API (первые 1000 симв.): {raw_body}"
            )
            if general_attempt >= max_general_retries:
                break
            time.sleep(15)

        except Exception as e:
            last_error = e
            general_attempt += 1
            raw_body = response.text[:1000] if response is not None else None
            logger.warning(
                f"Попытка {general_attempt}/{max_general_retries} вызова LLM неудачна: "
                f"{type(e).__name__}: {e}\n"
                f"  Сырой ответ API (первые 1000 симв.): {raw_body}"
            )
            if general_attempt >= max_general_retries:
                break
            time.sleep(15)

    logger.error(f"LLM API недоступно после всех попыток: {last_error}")
    error_cell = {
        "status": "ERROR",
        "actual": None,
        "evidence_txn_id": None,
        "computation_type": "direct",
        "relevant_txn_ids": [],
    }
    # НОВОЕ: раз один вызов теперь покрывает все 3 пункта, при полном отказе API
    # (после всех ретраев) нужно вернуть ERROR-заглушку на все 3 сразу, а не на
    # один — иначе pipeline.py получит структуру без ключей "6.1"/"6.2"/"6.3" и
    # упадёт при попытке их прочитать.
    return {"6.1": dict(error_cell), "6.2": dict(error_cell), "6.3": dict(error_cell)}
