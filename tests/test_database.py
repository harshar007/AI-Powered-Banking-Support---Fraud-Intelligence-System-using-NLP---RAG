"""Automated tests for the normalized SQLite database layer."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.database import (
    DatabaseError,
    backup_database,
    fetch_audit_logs,
    fetch_related_transactions,
    fetch_tickets,
    fetch_transactions,
    get_connection,
    get_database_summary,
    ingest_raw_datasets,
    log_query_interaction,
)


def test_ingest_and_normalized_schema(tmp_path: Path) -> None:
    db_file = tmp_path / "test_banking.db"
    counts = ingest_raw_datasets(db_path=db_file, force_reload=True)
    assert counts["support_tickets"] == 200
    assert counts["transactions"] == 2000

    with get_connection(db_file) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {
            "customers",
            "channels",
            "support_tickets",
            "accounts",
            "merchants",
            "transactions",
            "query_audit_logs",
        }.issubset(tables)

        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
        assert "idx_tickets_category" in indexes
        assert "idx_tx_fraud" in indexes

    summary = get_database_summary(db_file)
    assert summary["tickets_count"] == 200
    assert summary["transactions_count"] == 2000
    assert summary["fraud_count"] == 244


def test_pagination_filters_and_backup(tmp_path: Path) -> None:
    db_file = tmp_path / "test_banking.db"
    ingest_raw_datasets(db_path=db_file, force_reload=True)

    df_page, total = fetch_tickets(
        db_path=db_file, category="Fraud/Unauthorized", limit=10, offset=0
    )
    assert total == 50
    assert len(df_page) == 10
    assert set(df_page["category"]) == {"Fraud/Unauthorized"}

    tx_fraud, total_fraud = fetch_transactions(db_path=db_file, fraud_only=True, limit=15, offset=0)
    assert total_fraud == 244
    assert len(tx_fraud) == 15
    assert set(tx_fraud["fraud_label"]) == {1}

    rel = fetch_related_transactions(db_path=db_file, amount_inr=41000.0, limit=3)
    assert len(rel) <= 3

    log_id = log_query_interaction(
        query_text="I see a transaction of ₹10,000 I didn't make",
        predicted_intent="Fraud/Unauthorized",
        intent_confidence=0.95,
        predicted_sentiment="Urgent",
        urgency_score=0.92,
        risk_level="High",
        suggested_action="Block card immediately",
        retrieval_score=0.65,
        response_text="Card blocked and dispute raised.",
        db_path=db_file,
    )
    assert log_id >= 1
    logs = fetch_audit_logs(db_path=db_file, limit=5)
    assert len(logs) == 1

    backup_dir = tmp_path / "backups"
    backup_path = backup_database(db_path=db_file, backups_dir=backup_dir)
    assert backup_path.exists()
    assert backup_path.stat().st_size > 0


def test_backup_missing_db_raises(tmp_path: Path) -> None:
    with pytest.raises(DatabaseError):
        backup_database(db_path=tmp_path / "nonexistent.db", backups_dir=tmp_path / "backups")
