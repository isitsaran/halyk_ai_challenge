"""
Загрузка леджера и извлечение текста PDF с кэшированием.
Эта часть не менялась с первой версии — уже проверена на реальных данных.
"""
import os
import json
import logging
import pandas as pd
import pdfplumber

logger = logging.getLogger(__name__)

CACHE_DIR = ".cache"
os.makedirs(CACHE_DIR, exist_ok=True)


def load_ledger(csv_path: str) -> pd.DataFrame:
    logger.info(f"Загрузка леджера из {csv_path}")
    return pd.read_csv(csv_path)


def extract_text_from_pdf(pdf_path: str) -> str:
    """Извлекает текст из PDF. Если текстовый слой пуст — пробует OCR (если доступен)."""
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
                else:
                    try:
                        import pytesseract
                        img = page.to_image(resolution=200).original
                        text += pytesseract.image_to_string(img, lang="rus+eng") + "\n"
                    except Exception as ocr_err:
                        logger.warning(f"OCR недоступен/не сработал для {pdf_path}: {ocr_err}")
    except Exception as e:
        logger.error(f"Ошибка парсинга {pdf_path}: {e}")
    return text.strip()


def process_documents(docs_dir: str, force_refresh: bool = False) -> dict:
    """Парсит все PDF/TXT в папке, кэширует результат в .cache/docs_cache.json."""
    cache_path = os.path.join(CACHE_DIR, "docs_cache.json")
    if os.path.exists(cache_path) and not force_refresh:
        logger.info("Загрузка текстов документов из кэша...")
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    logger.info("Извлечение текста из документов (может занять время)...")
    docs_text = {}
    for filename in sorted(os.listdir(docs_dir)):
        if filename.endswith(".pdf") or filename.endswith(".txt"):
            file_path = os.path.join(docs_dir, filename)
            if filename.endswith(".txt"):
                with open(file_path, "r", encoding="utf-8") as f:
                    docs_text[filename] = f.read()
            else:
                docs_text[filename] = extract_text_from_pdf(file_path)

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(docs_text, f, ensure_ascii=False, indent=2)

    return docs_text
