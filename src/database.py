"""Normalized SQLite database layer with indexing, querying, and backup support."""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from src.config import BACKUPS_DIR, DB_PATH, TICKETS_CSV, TRANSACTIONS_CSV

logger = logging.getLogger(__name__)


class DatabaseError(RuntimeError):
    """Raised when a SQLite database operation fails."""


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with foreign keys enabled and safe commit/rollback."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        if conn is not None:
            conn.rollback()
        logger.exception("SQLite operation failed on %s", db_path)
        raise DatabaseError(f"Database operation failed: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()


def initialize_schema(db_path: Path = DB_PATH) -> None:
    """Create normalized tables (3NF) and indexes if they do not exist."""
    schema_sql = """
    CREATE TABLE IF NOT EXISTS customers (
        customer_id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS channels (
        channel_id INTEGER PRIMARY KEY AUTOINCREMENT,
        channel_name TEXT NOT NULL UNIQUE
    );

    CREATE TABLE IF NOT EXISTS support_tickets (
        ticket_id TEXT PRIMARY KEY,
        customer_id TEXT NOT NULL,
        channel_id INTEGER NOT NULL,
        date_created TEXT NOT NULL,
        category TEXT NOT NULL,
        sub_category TEXT NOT NULL,
        query_text TEXT NOT NULL,
        sentiment TEXT NOT NULL,
        risk_level TEXT NOT NULL,
        resolution_text TEXT NOT NULL,
        resolution_time_minutes INTEGER NOT NULL,
        resolved_by TEXT NOT NULL,
        customer_satisfaction INTEGER NOT NULL,
        escalated TEXT NOT NULL,
        FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
        FOREIGN KEY (channel_id) REFERENCES channels(channel_id)
    );

    CREATE TABLE IF NOT EXISTS accounts (
        account_id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS merchants (
        merchant_id INTEGER PRIMARY KEY AUTOINCREMENT,
        merchant_name TEXT NOT NULL,
        merchant_category TEXT NOT NULL,
        UNIQUE (merchant_name, merchant_category)
    );

    CREATE TABLE IF NOT EXISTS transactions (
        transaction_id TEXT PRIMARY KEY,
        account_id TEXT NOT NULL,
        merchant_id INTEGER NOT NULL,
        timestamp TEXT NOT NULL,
        amount_inr REAL NOT NULL,
        transaction_type TEXT NOT NULL,
        city TEXT NOT NULL,
        hour_of_day INTEGER NOT NULL,
        day_of_week TEXT NOT NULL,
        is_international INTEGER NOT NULL,
        velocity_flag INTEGER NOT NULL,
        geo_anomaly_flag INTEGER NOT NULL,
        high_amount_flag INTEGER NOT NULL,
        fraud_label INTEGER NOT NULL,
        fraud_reason TEXT,
        FOREIGN KEY (account_id) REFERENCES accounts(account_id),
        FOREIGN KEY (merchant_id) REFERENCES merchants(merchant_id)
    );

    CREATE TABLE IF NOT EXISTS query_audit_logs (
        log_id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        query_text TEXT NOT NULL,
        predicted_intent TEXT NOT NULL,
        intent_confidence REAL NOT NULL,
        predicted_sentiment TEXT NOT NULL,
        urgency_score REAL NOT NULL,
        risk_level TEXT NOT NULL,
        suggested_action TEXT NOT NULL,
        retrieval_score REAL NOT NULL,
        response_text TEXT NOT NULL
    );

    CREATE INDEX IF NOT EXISTS idx_tickets_category ON support_tickets(category);
    CREATE INDEX IF NOT EXISTS idx_tickets_risk ON support_tickets(risk_level);
    CREATE INDEX IF NOT EXISTS idx_tickets_customer ON support_tickets(customer_id);
    CREATE INDEX IF NOT EXISTS idx_tickets_date ON support_tickets(date_created);

    CREATE INDEX IF NOT EXISTS idx_tx_account ON transactions(account_id);
    CREATE INDEX IF NOT EXISTS idx_tx_fraud ON transactions(fraud_label);
    CREATE INDEX IF NOT EXISTS idx_tx_timestamp ON transactions(timestamp);
    CREATE INDEX IF NOT EXISTS idx_tx_type ON transactions(transaction_type);
    CREATE INDEX IF NOT EXISTS idx_tx_amount ON transactions(amount_inr);

    CREATE INDEX IF NOT EXISTS idx_audit_created ON query_audit_logs(created_at);
    CREATE INDEX IF NOT EXISTS idx_audit_intent ON query_audit_logs(predicted_intent);
    CREATE INDEX IF NOT EXISTS idx_audit_risk ON query_audit_logs(risk_level);
    """
    with get_connection(db_path) as conn:
        conn.executescript(schema_sql)


def _flag_to_int(val: Any) -> int:
    """Convert Yes/No or boolean flag into 1/0 integer."""
    if isinstance(val, (int, float)):
        return int(bool(val))
    return 1 if str(val).strip().lower() in {"yes", "1", "true"} else 0


def ingest_raw_datasets(
    db_path: Path = DB_PATH,
    tickets_csv: Path = TICKETS_CSV,
    transactions_csv: Path = TRANSACTIONS_CSV,
    force_reload: bool = False,
) -> dict[str, int]:
    """Load CSV datasets into normalized SQLite tables idempotently."""
    initialize_schema(db_path)
    tickets_df = pd.read_csv(tickets_csv)
    tx_df = pd.read_csv(transactions_csv)
    now_iso = datetime.now(timezone.utc).isoformat()

    with get_connection(db_path) as conn:
        existing_tickets = conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0]
        existing_tx = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]

        if force_reload:
            conn.execute("DELETE FROM support_tickets")
            conn.execute("DELETE FROM customers")
            conn.execute("DELETE FROM channels")
            conn.execute("DELETE FROM transactions")
            conn.execute("DELETE FROM merchants")
            conn.execute("DELETE FROM accounts")
            existing_tickets = 0
            existing_tx = 0

        if existing_tickets == 0:
            customer_rows = [(cid, now_iso) for cid in tickets_df["customer_id"].unique()]
            conn.executemany(
                "INSERT OR IGNORE INTO customers(customer_id, created_at) VALUES (?, ?)",
                customer_rows,
            )

            channel_rows = [(ch,) for ch in tickets_df["channel"].unique()]
            conn.executemany(
                "INSERT OR IGNORE INTO channels(channel_name) VALUES (?)",
                channel_rows,
            )

            channel_map = {
                row["channel_name"]: row["channel_id"]
                for row in conn.execute("SELECT channel_id, channel_name FROM channels").fetchall()
            }

            ticket_rows = [
                (
                    row["ticket_id"],
                    row["customer_id"],
                    channel_map[row["channel"]],
                    str(row["date_created"]),
                    str(row["category"]),
                    str(row["sub_category"]),
                    str(row["query_text"]),
                    str(row["sentiment"]),
                    str(row["risk_level"]),
                    str(row["resolution_text"]),
                    int(row["resolution_time_minutes"]),
                    str(row["resolved_by"]),
                    int(row["customer_satisfaction"]),
                    str(row["escalated"]),
                )
                for _, row in tickets_df.iterrows()
            ]
            conn.executemany(
                """
                INSERT OR REPLACE INTO support_tickets (
                    ticket_id, customer_id, channel_id, date_created,
                    category, sub_category, query_text, sentiment,
                    risk_level, resolution_text, resolution_time_minutes,
                    resolved_by, customer_satisfaction, escalated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ticket_rows,
            )

        if existing_tx == 0:
            account_rows = [(aid, now_iso) for aid in tx_df["account_id"].unique()]
            conn.executemany(
                "INSERT OR IGNORE INTO accounts(account_id, created_at) VALUES (?, ?)",
                account_rows,
            )

            merchant_pairs = (
                tx_df[["merchant_name", "merchant_category"]].drop_duplicates().values.tolist()
            )
            conn.executemany(
                "INSERT OR IGNORE INTO merchants(merchant_name, merchant_category) VALUES (?, ?)",
                [(str(m), str(c)) for m, c in merchant_pairs],
            )

            merchant_map = {
                (row["merchant_name"], row["merchant_category"]): row["merchant_id"]
                for row in conn.execute(
                    "SELECT merchant_id, merchant_name, merchant_category FROM merchants"
                ).fetchall()
            }

            tx_rows = [
                (
                    str(row["transaction_id"]),
                    str(row["account_id"]),
                    merchant_map[(str(row["merchant_name"]), str(row["merchant_category"]))],
                    str(row["timestamp"]),
                    float(row["amount_inr"]),
                    str(row["transaction_type"]),
                    str(row["city"]),
                    int(row["hour_of_day"]),
                    str(row["day_of_week"]),
                    _flag_to_int(row["is_international"]),
                    _flag_to_int(row["velocity_flag"]),
                    _flag_to_int(row["geo_anomaly_flag"]),
                    _flag_to_int(row["high_amount_flag"]),
                    int(row["fraud_label"]),
                    None if pd.isna(row["fraud_reason"]) else str(row["fraud_reason"]),
                )
                for _, row in tx_df.iterrows()
            ]
            conn.executemany(
                """
                INSERT OR REPLACE INTO transactions (
                    transaction_id, account_id, merchant_id, timestamp,
                    amount_inr, transaction_type, city, hour_of_day, day_of_week,
                    is_international, velocity_flag, geo_anomaly_flag,
                    high_amount_flag, fraud_label, fraud_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                tx_rows,
            )

        ticket_count = conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0]
        tx_count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        return {"support_tickets": ticket_count, "transactions": tx_count}


def fetch_tickets(
    db_path: Path = DB_PATH,
    category: str | None = None,
    risk_level: str | None = None,
    search_text: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[pd.DataFrame, int]:
    """Return paginated joined support tickets and total matching row count."""
    where_clauses: list[str] = []
    params: list[Any] = []

    if category and category != "All":
        where_clauses.append("t.category = ?")
        params.append(category)
    if risk_level and risk_level != "All":
        where_clauses.append("t.risk_level = ?")
        params.append(risk_level)
    if search_text:
        where_clauses.append("(t.query_text LIKE ? OR t.resolution_text LIKE ? OR t.ticket_id LIKE ?)")
        pattern = f"%{search_text}%"
        params.extend([pattern, pattern, pattern])

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    with get_connection(db_path) as conn:
        total = conn.execute(
            f"SELECT COUNT(*) FROM support_tickets t {where_sql}", params
        ).fetchone()[0]
        query = f"""
            SELECT
                t.ticket_id,
                t.date_created,
                t.customer_id,
                c.channel_name AS channel,
                t.category,
                t.sub_category,
                t.query_text,
                t.sentiment,
                t.risk_level,
                t.resolution_text,
                t.resolution_time_minutes,
                t.resolved_by,
                t.customer_satisfaction,
                t.escalated
            FROM support_tickets t
            JOIN channels c ON t.channel_id = c.channel_id
            {where_sql}
            ORDER BY t.date_created DESC, t.ticket_id ASC
            LIMIT ? OFFSET ?
        """
        df = pd.read_sql_query(query, conn, params=[*params, limit, offset])
    return df, int(total)


def fetch_transactions(
    db_path: Path = DB_PATH,
    fraud_only: bool | None = None,
    transaction_type: str | None = None,
    account_id: str | None = None,
    min_amount: float = 0.0,
    limit: int = 50,
    offset: int = 0,
) -> tuple[pd.DataFrame, int]:
    """Return paginated joined transactions and total matching row count."""
    where_clauses = ["tx.amount_inr >= ?"]
    params: list[Any] = [float(min_amount)]

    if fraud_only is True:
        where_clauses.append("tx.fraud_label = 1")
    elif fraud_only is False:
        where_clauses.append("tx.fraud_label = 0")

    if transaction_type and transaction_type != "All":
        where_clauses.append("tx.transaction_type = ?")
        params.append(transaction_type)

    if account_id:
        where_clauses.append("tx.account_id = ?")
        params.append(account_id.strip())

    where_sql = f"WHERE {' AND '.join(where_clauses)}"

    with get_connection(db_path) as conn:
        total = conn.execute(
            f"SELECT COUNT(*) FROM transactions tx {where_sql}", params
        ).fetchone()[0]
        query = f"""
            SELECT
                tx.transaction_id,
                tx.account_id,
                tx.timestamp,
                tx.amount_inr,
                m.merchant_name,
                m.merchant_category,
                tx.transaction_type,
                tx.city,
                tx.hour_of_day,
                tx.day_of_week,
                CASE WHEN tx.is_international = 1 THEN 'Yes' ELSE 'No' END AS is_international,
                CASE WHEN tx.velocity_flag = 1 THEN 'Yes' ELSE 'No' END AS velocity_flag,
                CASE WHEN tx.geo_anomaly_flag = 1 THEN 'Yes' ELSE 'No' END AS geo_anomaly_flag,
                CASE WHEN tx.high_amount_flag = 1 THEN 'Yes' ELSE 'No' END AS high_amount_flag,
                tx.fraud_label,
                tx.fraud_reason
            FROM transactions tx
            JOIN merchants m ON tx.merchant_id = m.merchant_id
            {where_sql}
            ORDER BY tx.timestamp DESC, tx.transaction_id ASC
            LIMIT ? OFFSET ?
        """
        df = pd.read_sql_query(query, conn, params=[*params, limit, offset])
    return df, int(total)


def fetch_related_transactions(
    db_path: Path = DB_PATH,
    account_id: str | None = None,
    amount_inr: float | None = None,
    limit: int = 5,
) -> pd.DataFrame:
    """Fetch suspicious or matching transactions by account or approximate amount."""
    with get_connection(db_path) as conn:
        if account_id:
            df = pd.read_sql_query(
                """
                SELECT tx.transaction_id, tx.account_id, tx.timestamp, tx.amount_inr,
                       m.merchant_name, m.merchant_category, tx.transaction_type,
                       tx.city, tx.fraud_label, tx.fraud_reason
                FROM transactions tx
                JOIN merchants m ON tx.merchant_id = m.merchant_id
                WHERE tx.account_id = ?
                ORDER BY tx.fraud_label DESC, tx.timestamp DESC
                LIMIT ?
                """,
                conn,
                params=[account_id.strip(), limit],
            )
            if not df.empty:
                return df

        if amount_inr is not None and amount_inr > 0:
            low, high = amount_inr * 0.75, amount_inr * 1.25
            df = pd.read_sql_query(
                """
                SELECT tx.transaction_id, tx.account_id, tx.timestamp, tx.amount_inr,
                       m.merchant_name, m.merchant_category, tx.transaction_type,
                       tx.city, tx.fraud_label, tx.fraud_reason
                FROM transactions tx
                JOIN merchants m ON tx.merchant_id = m.merchant_id
                WHERE tx.fraud_label = 1 AND tx.amount_inr BETWEEN ? AND ?
                ORDER BY ABS(tx.amount_inr - ?) ASC
                LIMIT ?
                """,
                conn,
                params=[low, high, amount_inr, limit],
            )
            if not df.empty:
                return df

        return pd.read_sql_query(
            """
            SELECT tx.transaction_id, tx.account_id, tx.timestamp, tx.amount_inr,
                   m.merchant_name, m.merchant_category, tx.transaction_type,
                   tx.city, tx.fraud_label, tx.fraud_reason
            FROM transactions tx
            JOIN merchants m ON tx.merchant_id = m.merchant_id
            WHERE tx.fraud_label = 1
            ORDER BY tx.amount_inr DESC
            LIMIT ?
            """,
            conn,
            params=[limit],
        )


def log_query_interaction(
    query_text: str,
    predicted_intent: str,
    intent_confidence: float,
    predicted_sentiment: str,
    urgency_score: float,
    risk_level: str,
    suggested_action: str,
    retrieval_score: float,
    response_text: str,
    db_path: Path = DB_PATH,
) -> int:
    """Persist an AI triage query and output to query_audit_logs."""
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO query_audit_logs (
                created_at, query_text, predicted_intent, intent_confidence,
                predicted_sentiment, urgency_score, risk_level, suggested_action,
                retrieval_score, response_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_iso,
                query_text,
                predicted_intent,
                float(intent_confidence),
                predicted_sentiment,
                float(urgency_score),
                risk_level,
                suggested_action,
                float(retrieval_score),
                response_text,
            ),
        )
        return int(cursor.lastrowid)


def fetch_audit_logs(db_path: Path = DB_PATH, limit: int = 25) -> pd.DataFrame:
    """Fetch recent query audit logs."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT log_id, created_at, query_text, predicted_intent,
                   ROUND(intent_confidence, 3) AS intent_confidence,
                   predicted_sentiment, ROUND(urgency_score, 2) AS urgency_score,
                   risk_level, suggested_action, ROUND(retrieval_score, 3) AS retrieval_score
            FROM query_audit_logs
            ORDER BY log_id DESC
            LIMIT ?
            """,
            conn,
            params=[limit],
        )


def get_database_summary(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Return high-level summary statistics from the normalized SQLite database."""
    with get_connection(db_path) as conn:
        tickets_count = conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0]
        tx_count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        fraud_count = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE fraud_label = 1"
        ).fetchone()[0]
        audit_count = conn.execute("SELECT COUNT(*) FROM query_audit_logs").fetchone()[0]
        avg_res_time = conn.execute(
            "SELECT COALESCE(AVG(resolution_time_minutes), 0) FROM support_tickets"
        ).fetchone()[0]
    return {
        "tickets_count": int(tickets_count),
        "transactions_count": int(tx_count),
        "fraud_count": int(fraud_count),
        "fraud_rate": round(fraud_count / tx_count, 4) if tx_count else 0.0,
        "audit_logs_count": int(audit_count),
        "avg_resolution_minutes": round(float(avg_res_time), 2),
    }


def backup_database(
    db_path: Path = DB_PATH,
    backups_dir: Path = BACKUPS_DIR,
) -> Path:
    """Create a consistent hot backup of the SQLite database."""
    if not db_path.exists():
        raise DatabaseError(f"Source database does not exist: {db_path}")
    backups_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = backups_dir / f"banking_support_{stamp}.db"
    src_conn: sqlite3.Connection | None = None
    dst_conn: sqlite3.Connection | None = None
    try:
        src_conn = sqlite3.connect(str(db_path))
        dst_conn = sqlite3.connect(str(backup_path))
        src_conn.backup(dst_conn)
        return backup_path
    except sqlite3.Error as exc:
        logger.exception("Failed to create SQLite backup")
        raise DatabaseError(f"Backup failed: {exc}") from exc
    finally:
        if dst_conn is not None:
            dst_conn.close()
        if src_conn is not None:
            src_conn.close()
