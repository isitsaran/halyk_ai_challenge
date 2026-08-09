"""
Пост-процессинг сырого ответа LLM перед записью в submission.json.

Три защиты, в таком порядке:
1. Санитайзинг типов — "actual" из LLM бывает строкой с запятыми/кавычками/
   валютным символом/суффиксом "x" у коэффициентов (даже когда системный промпт
   прямо запрещает так делать — мелкие и средние модели всё равно иногда так
   отвечают). Здесь это парсится в float максимально терпимо, а не отбрасывается.
2. Защита от галлюцинаций evidence_txn_id — модель иногда придумывает
   правдоподобный txn_id, которого нет в реальном леджере счёта. Такой ID
   заменяется на null, а не пропускается как есть.
3. Гибридный пересчёт суммы — если computation_type == "sum", Python независимо
   складывает abs(amount_usd) по relevant_txn_ids из настоящего леджера и
   ЗАМЕНЯЕТ actual от модели на этот пересчитанный результат (арифметике модели
   не доверяем, доверяем только тому, какие транзакции она сочла релевантными).

Функция никогда не бросает исключение и никогда не оставляет status/actual в
состоянии, которое не пройдёт validate.py — в худшем случае возвращает
консервативный дефолт с needs_review=True, чтобы ячейка была видна человеку,
а не тихо потерялась или уронила весь submission.
"""
import re
import logging

logger = logging.getLogger(__name__)

_NUMERIC_CLEAN_RE = re.compile(r"[^\d.\-]")
_TOLERANCE = 0.01  # допустимое расхождение между пересчётом и ответом модели


def _coerce_actual(raw_actual):
    """
    Приводит actual к неотрицательному float. Возвращает (value, ok):
    ok=False, если распарсить не удалось вообще ни в каком виде.
    """
    if isinstance(raw_actual, bool):
        return None, False
    if isinstance(raw_actual, (int, float)):
        return abs(round(float(raw_actual), 2)), True
    if isinstance(raw_actual, str):
        s = raw_actual.strip()
        s = s.rstrip("xX")  # "1.68x" -> "1.68"
        s = s.replace(",", "")  # тысячные разделители: "1,800,000.00" -> "1800000.00"
        s = _NUMERIC_CLEAN_RE.sub("", s)  # снимает валютные символы, пробелы, кавычки и т.п.
        if s in ("", "-", "."):
            return None, False
        try:
            return abs(round(float(s), 2)), True
        except ValueError:
            return None, False
    return None, False


def _recompute_sum(relevant_txn_ids, txn_lookup, valid_txn_ids, notes):
    """Независимый пересчёт суммы по настоящему леджеру. Возвращает (sum, used_ids)."""
    used_ids = []
    total = 0.0
    for tid in relevant_txn_ids or []:
        if tid not in valid_txn_ids:
            notes.append(f"relevant_txn_ids содержал несуществующий {tid!r} — проигнорирован (галлюцинация).")
            continue
        total += abs(txn_lookup[tid])
        used_ids.append(tid)
    return round(total, 2), used_ids


def sanitize_llm_result(raw_result: dict, txn_lookup: dict, valid_txn_ids: set,
                         scenario_id: str = "", point_id: str = "") -> tuple:
    """
    Возвращает (final_cell, needs_review, notes):
      final_cell — {"status", "actual", "evidence_txn_id"}, всегда проходит validate.py.
      needs_review — True, если что-то пришлось скорректировать/угадать.
      notes — список человекочитаемых пояснений, что именно поправлено и почему.
    """
    notes = []
    needs_review = False
    raw_result = raw_result or {}

    # --- 1. status -----------------------------------------------------------
    status = raw_result.get("status")
    if status not in ("COMPLIANT", "BREACH"):
        needs_review = True
        notes.append(
            f"status от модели был {status!r} (в т.ч. ERROR = сбой API после ретраев) — "
            f"не 'COMPLIANT'/'BREACH'. Форсирован в 'BREACH' как консервативный дефолт "
            f"(пропустить реальное нарушение опаснее для банка, чем ложно пометить "
            f"compliant-случай на ручную проверку) — ОБЯЗАТЕЛЬНО перепроверь вручную."
        )
        status = "BREACH"

    # --- 2. actual -------------------------------------------------------------
    actual, ok = _coerce_actual(raw_result.get("actual"))
    if not ok:
        needs_review = True
        notes.append(
            f"actual от модели ({raw_result.get('actual')!r}) не удалось распарсить ни в каком "
            f"виде — оставлен placeholder 0.0. ТРЕБУЕТСЯ РУЧНОЙ ПЕРЕСЧЁТ."
        )
        actual = 0.0

    # --- 3. evidence_txn_id: защита от галлюцинаций ---------------------------
    evidence = raw_result.get("evidence_txn_id")
    if evidence is not None:
        if not isinstance(evidence, str) or evidence not in valid_txn_ids:
            notes.append(f"evidence_txn_id={evidence!r} не найден в реальных транзакциях счёта — заменён на null.")
            needs_review = True
            evidence = None

    # --- 4. гибридный пересчёт суммы -------------------------------------------
    computation_type = raw_result.get("computation_type", "direct")
    relevant_txn_ids = raw_result.get("relevant_txn_ids") or []

    if computation_type == "sum":
        recomputed, used_ids = _recompute_sum(relevant_txn_ids, txn_lookup, valid_txn_ids, notes)
        if not used_ids:
            needs_review = True
            notes.append(
                "computation_type='sum', но ни один relevant_txn_id не оказался в реальном "
                "леджере счёта — независимый пересчёт невозможен, actual от модели оставлен как есть."
            )
        else:
            if abs(recomputed - actual) > _TOLERANCE:
                notes.append(
                    f"Арифметика модели ({actual}) разошлась с независимым пересчётом Python "
                    f"по {len(used_ids)} транзакциям ({recomputed}) — actual заменён на пересчитанное значение."
                )
                needs_review = True
            actual = recomputed
    elif computation_type not in ("ratio", "count", "direct"):
        notes.append(f"Неизвестный computation_type={computation_type!r} — независимый пересчёт не выполнялся.")
        needs_review = True

    final_cell = {"status": status, "actual": actual, "evidence_txn_id": evidence}

    if needs_review:
        logger.warning(f"{scenario_id}/{point_id}: needs_review — {'; '.join(notes)}")

    return final_cell, needs_review, notes
