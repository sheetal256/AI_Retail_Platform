"""SQLite persistence for alert thresholds, alert acknowledgements, and PO drafts."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.config import Settings


class LocalDatabase:
    """Lightweight SQLite store replacing MySQL for zero-config local execution."""

    def __init__(self, db_path: Path, settings: Settings | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings = settings or Settings()
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS alert_settings (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    low_cover_days REAL NOT NULL,
                    excess_cover_days REAL NOT NULL,
                    demand_change_pct REAL NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alert_states (
                    alert_key TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS po_drafts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    po_number TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    lead_time_days REAL NOT NULL,
                    safety_days REAL NOT NULL,
                    target_cover_days REAL NOT NULL,
                    manager_notes TEXT NOT NULL,
                    items_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS supplier_quotes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    product_id TEXT NOT NULL,
                    supplier_name TEXT NOT NULL,
                    unit_cost REAL NOT NULL,
                    lead_time_days REAL NOT NULL,
                    moq INTEGER NOT NULL,
                    on_time_rate_pct REAL NOT NULL,
                    notes TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT NOT NULL UNIQUE,
                    full_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                """
            )
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """
                INSERT OR IGNORE INTO alert_settings
                (id, low_cover_days, excess_cover_days, demand_change_pct, updated_at)
                VALUES (1, ?, ?, ?, ?)
                """,
                (
                    self.settings.default_low_cover_days,
                    self.settings.default_excess_cover_days,
                    self.settings.default_demand_change_pct,
                    now,
                ),
            )

    def get_alert_settings(self) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT low_cover_days, excess_cover_days, demand_change_pct, updated_at "
                "FROM alert_settings WHERE id = 1"
            ).fetchone()
            return dict(row)

    def update_alert_settings(
        self,
        low_cover_days: float,
        excess_cover_days: float,
        demand_change_pct: float,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE alert_settings
                SET low_cover_days = ?, excess_cover_days = ?, demand_change_pct = ?, updated_at = ?
                WHERE id = 1
                """,
                (low_cover_days, excess_cover_days, demand_change_pct, now),
            )
        return self.get_alert_settings()

    def get_alert_states(self) -> dict[str, str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT alert_key, status FROM alert_states").fetchall()
            return {r["alert_key"]: r["status"] for r in rows}

    def set_alert_state(self, alert_key: str, status: str) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            if status == "active":
                conn.execute("DELETE FROM alert_states WHERE alert_key = ?", (alert_key,))
            else:
                conn.execute(
                    """
                    INSERT INTO alert_states (alert_key, status, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(alert_key) DO UPDATE SET status = excluded.status, updated_at = excluded.updated_at
                    """,
                    (alert_key, status, now),
                )
        return {"alert_key": alert_key, "status": status, "updated_at": now}

    def create_po_draft(
        self,
        items: list[dict[str, Any]],
        lead_time_days: float,
        safety_days: float,
        target_cover_days: float,
        manager_notes: str = "",
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        po_number = f"PO-DRAFT-{now.strftime('%Y%m%d-%H%M%S-%f')[:19]}"
        iso = now.isoformat()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO po_drafts
                (po_number, status, created_at, updated_at, lead_time_days, safety_days, target_cover_days, manager_notes, items_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    po_number,
                    "DRAFT (Pending Manager Approval)",
                    iso,
                    iso,
                    lead_time_days,
                    safety_days,
                    target_cover_days,
                    manager_notes,
                    json.dumps(items),
                ),
            )
            po_id = cur.lastrowid
        return self.get_po_draft(po_id)

    def list_po_drafts(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM po_drafts ORDER BY id DESC").fetchall()
            return [self._decode_po_row(r) for r in rows]

    def get_po_draft(self, po_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM po_drafts WHERE id = ?", (po_id,)).fetchone()
            return self._decode_po_row(row) if row else None

    def update_po_status(self, po_id: int, status: str, manager_notes: str | None = None) -> dict[str, Any] | None:
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            existing = conn.execute("SELECT manager_notes FROM po_drafts WHERE id = ?", (po_id,)).fetchone()
            if not existing:
                return None
            notes = existing["manager_notes"] if manager_notes is None else manager_notes
            conn.execute(
                "UPDATE po_drafts SET status = ?, manager_notes = ?, updated_at = ? WHERE id = ?",
                (status, notes, now, po_id),
            )
        return self.get_po_draft(po_id)

    def delete_po_draft(self, po_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM po_drafts WHERE id = ?", (po_id,))
            return cur.rowcount > 0

    @staticmethod
    def _decode_po_row(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["items"] = json.loads(data.pop("items_json"))
        return data

    def add_supplier_quote(
        self,
        product_id: str,
        supplier_name: str,
        unit_cost: float,
        lead_time_days: float,
        moq: int,
        on_time_rate_pct: float,
        notes: str = "",
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO supplier_quotes
                (product_id, supplier_name, unit_cost, lead_time_days, moq, on_time_rate_pct, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    product_id.strip().upper(),
                    supplier_name.strip(),
                    float(unit_cost),
                    float(lead_time_days),
                    int(moq),
                    float(on_time_rate_pct),
                    notes.strip(),
                    now,
                ),
            )
            qid = cur.lastrowid
            row = conn.execute("SELECT * FROM supplier_quotes WHERE id = ?", (qid,)).fetchone()
            return dict(row)

    def bulk_insert_supplier_quotes(self, rows: list[dict[str, Any]]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO supplier_quotes
                (product_id, supplier_name, unit_cost, lead_time_days, moq, on_time_rate_pct, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        str(r["product_id"]).strip().upper(),
                        str(r["supplier_name"]).strip(),
                        float(r["unit_cost"]),
                        float(r["lead_time_days"]),
                        int(r["moq"]),
                        float(r["on_time_rate_pct"]),
                        str(r.get("notes", "")).strip(),
                        now,
                    )
                    for r in rows
                ],
            )
        return len(rows)

    def list_supplier_quotes(self, product_id: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if product_id and product_id.upper() != "ALL":
                rows = conn.execute(
                    "SELECT * FROM supplier_quotes WHERE product_id = ? ORDER BY unit_cost ASC, id DESC",
                    (product_id.strip().upper(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM supplier_quotes ORDER BY product_id ASC, unit_cost ASC, id DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def delete_supplier_quote(self, quote_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM supplier_quotes WHERE id = ?", (quote_id,))
            return cur.rowcount > 0

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE lower(email) = lower(?)", (email.strip(),)
            ).fetchone()
            return dict(row) if row else None

    def count_users(self) -> int:
        with self.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
            return int(row["cnt"]) if row else 0

    def create_user(
        self, email: str, full_name: str, role: str, password_hash: str
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO users (email, full_name, role, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (email.strip().lower(), full_name.strip(), role.strip(), password_hash, now),
            )
            uid = cur.lastrowid
            row = conn.execute(
                "SELECT id, email, full_name, role, created_at FROM users WHERE id = ?", (uid,)
            ).fetchone()
            return dict(row)

    def create_session(self, token: str, user_id: int, expires_at: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (token, user_id, now, expires_at),
            )

    def get_session_user(self, token: str) -> dict[str, Any] | None:
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.email, u.full_name, u.role, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """,
                (token,),
            ).fetchone()
            if not row:
                return None
            if row["expires_at"] <= now:
                conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
                return None
            return {
                "id": row["id"],
                "email": row["email"],
                "full_name": row["full_name"],
                "role": row["role"],
            }

    def delete_session(self, token: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
