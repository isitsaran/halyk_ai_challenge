"""
Валидация итогового submission по отношению к submission_template.json и сохранение.
Ошибка в одной ячейке не должна ронять сохранение остальных.
"""
import json
import logging

logger = logging.getLogger(__name__)


def validate_and_save(submission_data: dict, template_path: str, output_path: str,
                       team: str = "", contact_email: str = "", model: str = ""):
    with open(template_path, "r", encoding="utf-8") as f:
        template = json.load(f)

    valid_count = 0
    invalid_count = 0
    errors = []

    for scenario_id, covenants in template["answers"].items():
        if scenario_id not in submission_data.get("answers", {}):
            invalid_count += len(covenants)
            errors.append(f"{scenario_id}: сценарий отсутствует в ответе целиком ({len(covenants)} ячеек).")
            continue

        for cov_id in covenants.keys():
            sub_cov = submission_data["answers"][scenario_id].get(cov_id)
            if sub_cov is None:
                invalid_count += 1
                errors.append(f"{scenario_id}/{cov_id}: ячейка отсутствует.")
                continue

            try:
                status = sub_cov.get("status")
                if status not in ("COMPLIANT", "BREACH"):
                    raise ValueError(f"status={status!r} (ожидается COMPLIANT/BREACH)")

                actual = sub_cov.get("actual")
                if not isinstance(actual, (int, float)) or isinstance(actual, bool):
                    raise ValueError(f"actual={actual!r} не является числом")
                if actual < 0:
                    raise ValueError(f"actual={actual} отрицательное (должно быть положительным)")
                sub_cov["actual"] = round(float(actual), 2)

                # evidence_txn_id: строка или null — не блокирующая ошибка, но логируем тип
                evidence = sub_cov.get("evidence_txn_id")
                if evidence is not None and not isinstance(evidence, str):
                    raise ValueError(f"evidence_txn_id={evidence!r} должен быть строкой или null")

                valid_count += 1
            except Exception as e:
                invalid_count += 1
                errors.append(f"{scenario_id}/{cov_id}: {e}")
                # ячейку оставляем как есть — не прерываем обработку остальных

    submission_data["team"] = team or submission_data.get("team", "")
    submission_data["contact_email"] = contact_email or submission_data.get("contact_email", "")
    submission_data["model"] = model or submission_data.get("model", "")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(submission_data, f, indent=2, ensure_ascii=False)

    logger.info(f"Файл {output_path} сохранён.")
    print("\n--- Сводка валидации ---")
    print(f"Валидных ячеек: {valid_count}")
    print(f"Невалидных ячеек: {invalid_count}")
    if errors:
        print("Проблемы:")
        for err in errors:
            print(f"  - {err}")
