"""
Связь account_id <-> scenario_id через префикс txn_id в леджере.
Проверено на реальных данных: все 12 сценариев (P1..P10, B1, B4) маппятся верно.
"""
import re
import logging

logger = logging.getLogger(__name__)


def build_mapping(ledger_df) -> dict:
    logger.info("Построение маппинга сценариев...")
    mapping = {}
    scenario_pattern = re.compile(r"TXN-(P\d+|B\d+)-\d+")

    for _, row in ledger_df.iterrows():
        txn_id = str(row["txn_id"])
        match = scenario_pattern.search(txn_id)
        if match:
            scenario_id = match.group(1)
            account_id = row["account_id"]
            if scenario_id not in mapping:
                mapping[scenario_id] = account_id
            elif mapping[scenario_id] != account_id:
                logger.warning(f"Конфликт account_id для сценария {scenario_id}: {mapping[scenario_id]} vs {account_id}")

    logger.info(f"Успешно замаплено {len(mapping)} сценариев.")
    return mapping
