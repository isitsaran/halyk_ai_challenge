# halyk_ai_challenge
# Agentic Bank Pipeline — полный гайд по запуску у себя

## 0. Структура, которая должна получиться

```
agentic_bank_pipeline/
├── agentic-bank-public/        <- сюда положи папку с датасетом хакатона
│   ├── master_ledger_2025.csv
│   ├── documents/
│   └── submission_template.json
├── ingest.py
├── doc_index.py
├── mapping.py
├── covenant_extract.py
├── fx_convert.py
├── llm_client.py
├── pipeline.py
├── validate.py
├── main.py
└── requirements.txt
```

Все `.py`-файлы в этом zip — уже финальная согласованная версия (без разнобоя
из старых архивов). Просто распакуй zip, и рядом с папкой `agentic_bank_pipeline/`
положи (или внутрь неё) папку `agentic-bank-public` с вашими данными хакатона.

## 1. Установка окружения

Нужен Python 3.9+. Проверь:
```bash
python3 --version
```

Установи зависимости:
```bash
cd agentic_bank_pipeline
python3 -m venv venv
source venv/bin/activate        # на Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Если в PDF датасета попадутся сканы без текстового слоя (маловероятно, но на
всякий случай), понадобится ещё:
```bash
pip install pytesseract Pillow
# и системный пакет tesseract-ocr (например: sudo apt install tesseract-ocr tesseract-ocr-rus)
```
Без этого пайплайн всё равно отработает — просто такие страницы останутся пустыми.

## 2. Шаг 1 — сухой прогон БЕЗ реального вызова API

Это самое важное перед тратой квоты/денег: проверяем, что сам пайплайн (парсинг PDF,
выбор актуального договора, извлечение ковенантов, конвертация валют, сборка JSON)
доходит до конца и структура файла верна.

```bash
LLM_STUB=1 python3 main.py \
  --data-dir agentic-bank-public \
  --output submission_dry_run.json \
  --team "ВашаКоманда" \
  --contact-email you@example.com \
  --model gemini-2.5-pro \
  --debug
```

`LLM_STUB=1` заставляет `llm_client.py` не делать реальный HTTP-запрос, а вернуть
заглушку — так вы проверяете инфраструктуру бесплатно.

**Что должно быть в конце вывода:**
```
--- Сводка валидации ---
Валидных ячеек: 36
Невалидных ячеек: 0
```
Если видишь именно это — инфраструктура работает, можно переходить к реальному API.
Если нет — читай лог целиком (там DEBUG-уровень покажет, на каком шаге и почему
что-то пошло не так) и присылай мне вывод.

## 3. Шаг 2 — реальный запуск с Gemini API

```bash
export LLM_API_URL="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"
export LLM_API_KEY="твой_реальный_ключ"
export LLM_API_FORMAT="gemini"
export LLM_MODEL="gemini-2.5-pro"

python3 main.py \
  --data-dir agentic-bank-public \
  --output submission.json \
  --team "ВашаКоманда" \
  --contact-email you@example.com \
  --model gemini-2.5-pro \
  --debug
```

Важно: **не** передавай `LLM_STUB=1` в этот раз — иначе снова получишь заглушку.

### Про ключ
Если этот ключ уже где-то "засветился" в переписке/чате — перевыпусти его в
Google AI Studio перед использованием в реальном прогоне, и никогда не клади
его в код — только в переменную окружения (как в примере выше).

## 4. Диагностика, если что-то упало

`llm_client.py` при ошибке печатает в лог **сырой HTTP-статус и тело ответа API** —
именно по этому и различаем, где проблема:

| Что видишь в логе | Значит |
|---|---|
| `HTTP статус: 401` или `403`, текст про ключ/доступ | Проблема на стороне API — неверный ключ, нет доступа к модели, не активирован биллинг |
| `HTTP статус: 429` | Квота/rate limit — не баг, просто нужно подождать или снизить частоту вызовов |
| `HTTP статус: 200`, но `KeyError`/`JSONDecodeError` при разборе | Проблема в бэкенде — формат ответа Gemini не совпал с тем, что ожидает код. Пришли мне сырое тело ответа (оно будет в логе), поправлю парсинг |
| `ConnectionError` / `Timeout` | Сеть/файрвол на твоей стороне, не API и не бэкенд |
| Скрипт зависает без вывода надолго | Скорее всего просто много PDF парсится в первый раз (текст кэшируется в `.cache/docs_cache.json` — второй запуск будет быстрым) |

## 5. Проверка итогового файла

```bash
python3 -c "
import json
sub = json.load(open('submission.json'))
tmpl = json.load(open('agentic-bank-public/submission_template.json'))
assert set(sub.keys()) == set(tmpl.keys())
assert set(sub['answers'].keys()) == set(tmpl['answers'].keys())
for sc in tmpl['answers']:
    assert set(sub['answers'][sc].keys()) == set(tmpl['answers'][sc].keys())
print('Структура submission.json совпадает с шаблоном — OK')
"
```

## 6. Про валюту (EUR-транзакции)

Конвертация в USD теперь встроена в код (`fx_convert.py`), а не отдаётся на откуп
модели — LLM получает уже готовую колонку `amount_usd`. По умолчанию модуль
пытается взять живой исторический курс через бесплатный API (`frankfurter.app`,
данные ЕЦБ, без ключа); если сеть недоступна — использует приближённый fallback-курс
из `FALLBACK_RATES` внутри `fx_convert.py` и явно логирует, что курс — не живой.
**Перед финальной сдачей проверь `FALLBACK_RATES` в `fx_convert.py` — сейчас там
приближённое значение для EUR, замени на точное, если `frankfurter.app` у вас
не отвечает (в моей тестовой среде он был недоступен из-за сетевых ограничений
песочницы — у вас на обычном компьютере скорее всего заработает нормально).**

доменам вроде GitHub/PyPI), `generativelanguage.googleapis.com` туда не входит.
Поэтому шаг 3 (реальный запуск) — тот, который нужно прогнать у тебя.
