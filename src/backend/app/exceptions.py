
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = PROJECT_ROOT / "data" / "operational" / "exceptions.db"

ALLOWED_DECISIONS = {"Approved", "Rejected", "Edited"}

COLUMNS = [
    "exception_id",
    "category",
    "order_id",
    "store_id",
    "sku_id",
    "detected_at",
    "status",
    "assigned_to",
    "approval_applicable",
    "approver",
    "approval_decision",
    "approved_at",
    "resolution",
    "resolved_at",
]


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_exception_store(datasets):
    """Create the operational table and seed it from the frozen CSV."""

    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS exceptions (
                exception_id TEXT PRIMARY KEY,
                category TEXT,
                order_id TEXT,
                store_id TEXT,
                sku_id TEXT,
                detected_at TEXT,
                status TEXT,
                assigned_to TEXT,
                approval_applicable INTEGER NOT NULL,
                approver TEXT,
                approval_decision TEXT,
                approved_at TEXT,
                resolution TEXT,
                resolved_at TEXT,
                updated_at TEXT
            )
        """)

        source = datasets["exceptions"]

        for _, row in source.iterrows():
            record = row.to_dict()

            values = []
            for column in COLUMNS:
                value = record[column]

                if pd.isna(value):
                    value = None
                elif column == "approval_applicable":
                    value = int(str(value).lower() == "true")

                values.append(value)

            connection.execute(
                """
                INSERT OR IGNORE INTO exceptions (
                    exception_id, category, order_id, store_id,
                    sku_id, detected_at, status, assigned_to,
                    approval_applicable, approver, approval_decision,
                    approved_at, resolution, resolved_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                values,
            )


def list_exceptions(
    category=None,
    status=None,
    store_id=None,
    order_id=None,
):
    """List exceptions with optional filters."""

    query = "SELECT * FROM exceptions WHERE 1=1"
    parameters = []

    filters = {
        "category": category,
        "status": status,
        "store_id": store_id,
        "order_id": order_id,
    }

    for column, value in filters.items():
        if value:
            query += f" AND LOWER({column}) = LOWER(?)"
            parameters.append(value)

    query += " ORDER BY detected_at DESC"

    with get_connection() as connection:
        rows = connection.execute(query, parameters).fetchall()

    results = []

    for row in rows:
        record = dict(row)
        record["approval_applicable"] = bool(
            record["approval_applicable"]
        )
        results.append(record)

    return results


def get_exception(exception_id):
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM exceptions WHERE exception_id = ?",
            (exception_id,),
        ).fetchone()

    if row is None:
        raise ValueError("Exception not found")

    record = dict(row)
    record["approval_applicable"] = bool(
        record["approval_applicable"]
    )
    return record


def assign_exception(exception_id, assigned_to):
    """Assign an exception without changing its workflow status."""

    if not assigned_to or not assigned_to.strip():
        raise ValueError("assigned_to cannot be empty")

    get_exception(exception_id)

    with get_connection() as connection:
        connection.execute(
            """
            UPDATE exceptions
            SET assigned_to = ?, updated_at = ?
            WHERE exception_id = ?
            """,
            (
                assigned_to.strip(),
                datetime.now(timezone.utc).isoformat(),
                exception_id,
            ),
        )

    return get_exception(exception_id)


def record_approval(exception_id, decision, approver):
    """Record an approval decision for an exception."""

    if decision not in ALLOWED_DECISIONS:
        raise ValueError(
            "Decision must be Approved, Rejected or Edited"
        )

    if not approver or not approver.strip():
        raise ValueError("Approver cannot be empty")

    exception = get_exception(exception_id)

    if not exception["approval_applicable"]:
        raise ValueError("This exception does not require approval")

    if exception["status"] == "Resolved/Closed":
        raise ValueError("Closed exceptions cannot be re-approved")

    new_status = (
        "Under Investigation"
        if exception["status"] == "Pending Approval"
        else exception["status"]
    )

    with get_connection() as connection:
        connection.execute(
            """
            UPDATE exceptions
            SET approver = ?,
                approval_decision = ?,
                approved_at = ?,
                status = ?,
                updated_at = ?
            WHERE exception_id = ?
            """,
            (
                approver.strip(),
                decision,
                datetime.now(timezone.utc).isoformat(),
                new_status,
                datetime.now(timezone.utc).isoformat(),
                exception_id,
            ),
        )

    return get_exception(exception_id)


def resolve_exception(exception_id, resolution):
    """Close an exception after required approval is recorded."""

    if not resolution or not resolution.strip():
        raise ValueError("Resolution details cannot be empty")

    exception = get_exception(exception_id)

    if exception["status"] == "Resolved/Closed":
        raise ValueError("Exception is already closed")

    if (
        exception["approval_applicable"]
        and exception["approval_decision"] not in ALLOWED_DECISIONS
    ):
        raise ValueError(
            "An approval decision is required before resolution"
        )

    with get_connection() as connection:
        connection.execute(
            """
            UPDATE exceptions
            SET resolution = ?,
                resolved_at = ?,
                status = 'Resolved/Closed',
                updated_at = ?
            WHERE exception_id = ?
            """,
            (
                resolution.strip(),
                datetime.now(timezone.utc).isoformat(),
                datetime.now(timezone.utc).isoformat(),
                exception_id,
            ),
        )

    return get_exception(exception_id)
