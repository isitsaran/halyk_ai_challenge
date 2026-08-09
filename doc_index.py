"""
Индексация документов: определение типа, отсев черновиков и устаревших редакций,
извлечение даты договора для выбора актуальной версии.

Все маркеры и ключевые слова ниже проверены на реальных PDF датасета:
- "ДОГОВОР БАНКОВСКОГО ЗАЙМА" — реальная формулировка кредитного договора в датасете
  (не "КРЕДИТНЫЙ ДОГОВОР", которого в файлах нет).
- "ПРЕДВАРИТЕЛЬН" НЕ используется как маркер черновика: эта подстрока встречается в
  обычной юридической формулировке "...при разумном предварительном уведомлении...",
  не имеющей отношения к статусу документа. Использование этой подстроки как маркера
  ложно отбрасывает 100% реальных договоров — проверено эмпирически.
- "НЕДЕЙСТВУЮЩАЯ РЕДАКЦИЯ" — реальная маркировка устаревшей версии договора в датасете.
"""
import re
import logging

logger = logging.getLogger(__name__)

# Только точные, недвусмысленные фразы — не корни слов, которые могут встретиться
# в обычном юридическом тексте.
DRAFT_MARKERS = [
    "ПРОЕКТ —",
    "НЕ ЯВЛЯЕТСЯ ОКОНЧАТЕЛЬНОЙ ПОЗИЦИЕЙ",
    "ЧЕРНОВИК",
]

SUPERSEDED_MARKERS = [
    "НЕДЕЙСТВУЮЩАЯ РЕДАКЦИЯ",
    "ЗАМЕНЕНА И ИЗЛОЖЕНА В НОВОЙ РЕДАКЦИИ",
    "НЕ ПРИМЕНЯЕТСЯ",
]

CREDIT_AGREEMENT_KEYWORDS = [
    "ДОГОВОР БАНКОВСКОГО ЗАЙМА",
    "КРЕДИТНЫЙ ДОГОВОР",
    "LOAN AGREEMENT",
    "CREDIT AGREEMENT",
]

ACCOUNT_PATTERN = re.compile(r"ACC-\d{4}")
# "...от 1 января 2025 года" / "...от 12 марта 2024 года"
DATE_PATTERN = re.compile(
    r"от\s+(\d{1,2})\s+([а-яА-Я]+)\s+(\d{4})\s+года"
)
MONTHS_RU = {
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4, "мая": 5, "июня": 6,
    "июля": 7, "августа": 8, "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
}


def determine_doc_type(text: str) -> str:
    text_upper = text.upper()
    has_keyword = any(kw in text_upper for kw in CREDIT_AGREEMENT_KEYWORDS)
    # Структурный признак-подстраховка: если явное ключевое слово не нашлось,
    # но в тексте есть раздел про финансовые ковенанты — тоже считаем договором.
    has_structural_marker = "ФИНАНСОВЫЕ КОВЕНАНТЫ" in text_upper or "ПУНКТ 6.1" in text_upper
    if has_keyword or has_structural_marker:
        return "credit_agreement"
    if "АУДИТ" in text_upper or "AUDIT REPORT" in text_upper:
        return "audit_report"
    if "KYC" in text_upper or "ЗНАЙ СВОЕГО КЛИЕНТА" in text_upper:
        return "kyc"
    return "other"


def is_draft(text: str) -> bool:
    text_upper = text.upper()
    return any(marker in text_upper for marker in DRAFT_MARKERS)


def is_superseded(text: str) -> bool:
    text_upper = text.upper()
    return any(marker in text_upper for marker in SUPERSEDED_MARKERS)


def extract_agreement_date(text: str):
    """Возвращает (год, месяц, день) для сортировки версий договора, либо None."""
    match = DATE_PATTERN.search(text)
    if not match:
        return None
    day, month_name, year = match.groups()
    month = MONTHS_RU.get(month_name.lower())
    if month is None:
        return (int(year), 0, int(day))
    return (int(year), month, int(day))


def index_documents(docs_text: dict) -> dict:
    """
    Возвращает {account_id: {"credit_agreement": [...], "audit_report": [...],
                              "kyc": [...], "other": [...]}}.
    Каждый элемент списка: {"filename", "text", "is_draft", "is_superseded", "date"}.
    Черновики и устаревшие редакции НЕ выбрасываются здесь — они помечаются флагами,
    чтобы дальше можно было явно залогировать, что именно было отфильтровано и почему,
    вместо тихого исчезновения документов.
    """
    logger.info("Индексация документов...")
    index = {}
    stats = {"no_account": 0, "indexed": 0, "draft": 0, "superseded": 0}

    for filename, text in docs_text.items():
        found_accounts = ACCOUNT_PATTERN.findall(text)
        if not found_accounts:
            stats["no_account"] += 1
            continue

        doc_type = determine_doc_type(text)
        draft_flag = is_draft(text)
        superseded_flag = is_superseded(text)
        date = extract_agreement_date(text)

        if draft_flag:
            stats["draft"] += 1
        if superseded_flag:
            stats["superseded"] += 1

        entry = {
            "filename": filename,
            "text": text,
            "is_draft": draft_flag,
            "is_superseded": superseded_flag,
            "date": date,
        }

        for acc in set(found_accounts):
            if acc not in index:
                index[acc] = {"credit_agreement": [], "audit_report": [], "kyc": [], "other": []}
            index[acc][doc_type].append(entry)

        stats["indexed"] += 1

    logger.info(f"doc_index stats: {stats}")
    return index


def select_current_agreement(agreements: list, account_id: str):
    """
    Из списка договоров одного счёта выбирает единственный актуальный:
    - отбрасывает черновики и явно помеченные устаревшие редакции;
    - если осталось несколько — берёт с максимальной извлечённой датой;
    - если дата не извлеклась ни у одного — логирует предупреждение и берёт
      первый по алфавиту имени файла (детерминированно, не случайно).
    Возвращает (agreement_dict или None, warning_message или None).
    """
    valid = [a for a in agreements if not a["is_draft"] and not a["is_superseded"]]
    if not valid:
        return None, f"Для {account_id} нет ни одного действующего договора после фильтрации черновиков/устаревших редакций."

    dated = [a for a in valid if a["date"] is not None]
    if dated:
        best = max(dated, key=lambda a: a["date"])
        if len(dated) < len(valid):
            logger.warning(f"{account_id}: у {len(valid) - len(dated)} документов не извлеклась дата, они проигнорированы при выборе.")
        return best, None

    logger.warning(f"{account_id}: дата не извлеклась ни у одного договора ({[a['filename'] for a in valid]}), берём первый по имени файла.")
    return sorted(valid, key=lambda a: a["filename"])[0], None
