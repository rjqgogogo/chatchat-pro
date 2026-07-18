from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from chatchat_pro.domain.tenancy import Identity, KnowledgeBaseMembership, Role
from chatchat_pro.tenancy.auth import APIKeyAuthenticator, AuthenticationError
from chatchat_pro.tenancy.permissions import AuthorizationError, Authorizer
from chatchat_pro.tenancy.sqlite import SQLiteTenancyStore


def test_memberships_persist_and_enforce_tenant_namespace(tmp_path: Path) -> None:
    store = SQLiteTenancyStore(tmp_path / "chatpro.db")
    store.upsert_membership(
        KnowledgeBaseMembership(
            tenant_id="tenant-a",
            user_id="user-a",
            knowledge_base_id="kb-a",
            role=Role.EDITOR,
        )
    )
    authorizer = Authorizer(store)
    identity = Identity(tenant_id="tenant-a", user_id="user-a", auth_method="jwt")
    assert authorizer.require(identity, "kb-a", "ingest").role is Role.EDITOR
    with pytest.raises(AuthorizationError):
        authorizer.require(
            identity.model_copy(update={"tenant_id": "tenant-b"}), "kb-a", "query"
        )


def test_api_key_expiry_and_revocation_survive_reload(tmp_path: Path) -> None:
    store = SQLiteTenancyStore(tmp_path / "chatpro.db")
    store.put_api_key(
        key_id="key-1",
        plaintext="secret-value",
        tenant_id="tenant-a",
        user_id="user-a",
        expires_at=datetime.now(UTC) + timedelta(minutes=5),
    )
    authenticator = APIKeyAuthenticator([], loader=store.api_key_records)
    assert authenticator.authenticate("secret-value").tenant_id == "tenant-a"
    store.revoke_api_key("key-1")
    with pytest.raises(AuthenticationError):
        authenticator.authenticate("secret-value")
    store.put_api_key(
        key_id="key-2",
        plaintext="expired-value",
        tenant_id="tenant-a",
        user_id="user-a",
        expires_at=datetime.now(UTC) - timedelta(minutes=1),
    )
    with pytest.raises(AuthenticationError):
        authenticator.authenticate("expired-value")
