import argparse
import logging

from pipeline import run_pipeline


def setup_logging(level):
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(module)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # --debug должен показывать подробности НАШЕГО кода, а не внутренности
    # сторонних библиотек (pdfplumber/pdfminer печатают DEBUG-лог на каждый
    # объект/символ внутри PDF — на 200 файлах это тысячи строк в секунду,
    # из-за чего терминал выглядит "зависшим", хотя на деле просто не
    # успевает отрисовывать вывод). Прижимаем их к WARNING всегда.
    for noisy_logger in ("pdfminer", "pdfplumber", "PIL", "pdfinterp", "psparser", "pdfdocument", "pdfpage"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Agentic Bank Hackathon Pipeline")
    parser.add_argument("--data-dir", type=str, default="agentic-bank-public",
                         help="Путь к папке с исходными данными")
    parser.add_argument("--output", type=str, default="submission.json",
                         help="Путь к выходному JSON")
    parser.add_argument("--team", type=str, default="", help="Название команды")
    parser.add_argument("--contact-email", type=str, default="", help="Контактный email")
    parser.add_argument("--model", type=str, default="", help="Имя используемой модели")
    parser.add_argument("--debug", action="store_true", help="Расширенное логирование")
    args = parser.parse_args()

    setup_logging(logging.DEBUG if args.debug else logging.INFO)

    logging.info("Запуск пайплайна...")
    submission = run_pipeline(args.data_dir, args.output)

    # team/contact_email/model можно было передать и через validate внутри run_pipeline,
    # но CLI-параметры имеют приоритет, если заданы явно:
    if args.team or args.contact_email or args.model:
        import json
        with open(args.output, "r", encoding="utf-8") as f:
            data = json.load(f)
        if args.team:
            data["team"] = args.team
        if args.contact_email:
            data["contact_email"] = args.contact_email
        if args.model:
            data["model"] = args.model
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    logging.info("Готово!")
