"""Persistent local-lite membership and API-key records."""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from chatchat_pro.domain.tenancy import KnowledgeBaseMembership, Role
from chatchat_pro.tenancy.auth import APIKeyRecord


class SQLiteTenancyStore:
    """Small SQLite repository shared with the local index database."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS chatpro_memberships (
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    knowledge_base_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, user_id, knowledge_base_id)
                );
                CREATE TABLE IF NOT EXISTS chatpro_api_keys (
                    key_id TEXT PRIMARY KEY,
                    key_hash TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    expires_at TEXT,
                    revoked_at TEXT
                );
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def upsert_membership(self, membership: KnowledgeBaseMembership) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO chatpro_memberships "
                "(tenant_id, user_id, knowledge_base_id, role) VALUES (?, ?, ?, ?)",
                (
                    membership.tenant_id,
                    membership.user_id,
                    membership.knowledge_base_id,
                    membership.role.value,
                ),
            )

    def find(
        self, tenant_id: str, user_id: str, knowledge_base_id: str
    ) -> KnowledgeBaseMembership | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT tenant_id, user_id, knowledge_base_id, role "
                "FROM chatpro_memberships WHERE tenant_id = ? AND user_id = ? "
                "AND knowledge_base_id = ?",
                (tenant_id, user_id, knowledge_base_id),
            ).fetchone()
        if row is None:
            return None
        return KnowledgeBaseMembership(
            tenant_id=row["tenant_id"],
            user_id=row["user_id"],
            knowledge_base_id=row["knowledge_base_id"],
            role=Role(row["role"]),
        )

    def put_api_key(
        self,
        *,
        key_id: str,
        plaintext: str,
        tenant_id: str,
        user_id: str,
        expires_at: datetime | None = None,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO chatpro_api_keys "
                "(key_id, key_hash, tenant_id, user_id, enabled, expires_at, "
                "revoked_at) "
                "VALUES (?, ?, ?, ?, 1, ?, NULL)",
                (
                    key_id,
                    hashlib.sha256(plaintext.encode("utf-8")).hexdigest(),
                    tenant_id,
                    user_id,
                    expires_at.astimezone(UTC).isoformat() if expires_at else None,
                ),
            )

    def revoke_api_key(self, key_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE chatpro_api_keys SET enabled = 0, revoked_at = ? "
                "WHERE key_id = ?",
                (datetime.now(UTC).isoformat(), key_id),
            )

    def api_key_records(self) -> list[APIKeyRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT key_id, key_hash, tenant_id, user_id, enabled, expires_at, "
                "revoked_at "
                "FROM chatpro_api_keys"
            ).fetchall()
        return [
            APIKeyRecord(
                key_id=row["key_id"],
                key_hash=row["key_hash"],
                tenant_id=row["tenant_id"],
                user_id=row["user_id"],
                enabled=bool(row["enabled"]),
                expires_at=(
                    datetime.fromisoformat(row["expires_at"])
                    if row["expires_at"]
                    else None
                ),
                revoked_at=(
                    datetime.fromisoformat(row["revoked_at"])
                    if row["revoked_at"]
                    else None
                ),
            )
            for row in rows
        ]
