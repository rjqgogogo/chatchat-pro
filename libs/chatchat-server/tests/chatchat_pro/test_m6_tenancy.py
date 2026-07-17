from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from chatchat_pro.api.router import router
from chatchat_pro.domain.tenancy import (
    AuditOutcome,
    Identity,
    KnowledgeBaseMembership,
    Role,
)
from chatchat_pro.tenancy.audit import JSONLAuditLogger
from chatchat_pro.tenancy.auth import (
    APIKeyAuthenticator,
    APIKeyRecord,
    AuthenticationError,
    CompositeAuthenticator,
    JWTAuthenticator,
)
from chatchat_pro.tenancy.permissions import (
    AuthorizationError,
    Authorizer,
    InMemoryMembershipStore,
)


def _identity(tenant: str = "tenant-a", user: str = "user-1") -> Identity:
    return Identity(tenant_id=tenant, user_id=user, auth_method="jwt")


def test_owner_editor_viewer_permissions_and_cross_tenant_denial():
    memberships = InMemoryMembershipStore(
        [
            KnowledgeBaseMembership(
                tenant_id="tenant-a",
                user_id="owner",
                knowledge_base_id="kb-1",
                role=Role.OWNER,
            ),
            KnowledgeBaseMembership(
                tenant_id="tenant-a",
                user_id="editor",
                knowledge_base_id="kb-1",
                role=Role.EDITOR,
            ),
            KnowledgeBaseMembership(
                tenant_id="tenant-a",
                user_id="viewer",
                knowledge_base_id="kb-1",
                role=Role.VIEWER,
            ),
        ]
    )
    authorizer = Authorizer(memberships)

    authorizer.require(_identity(user="owner"), "kb-1", "manage")
    authorizer.require(_identity(user="editor"), "kb-1", "ingest")
    authorizer.require(_identity(user="viewer"), "kb-1", "query")
    with pytest.raises(AuthorizationError):
        authorizer.require(_identity(user="viewer"), "kb-1", "ingest")
    with pytest.raises(AuthorizationError):
        authorizer.require(_identity(tenant="tenant-b", user="owner"), "kb-1", "query")


def test_jwt_adapter_round_trip_tamper_and_expiry():
    authenticator = JWTAuthenticator("a-test-secret-with-enough-length-123")
    token = authenticator.issue_token(_identity(), expires_in=timedelta(minutes=5))

    identity = authenticator.authenticate(token)

    assert identity.tenant_id == "tenant-a"
    assert identity.user_id == "user-1"
    with pytest.raises(AuthenticationError):
        authenticator.authenticate(token + "tampered")

    expired = authenticator.issue_token(
        _identity(),
        now=datetime.now(UTC) - timedelta(hours=2),
        expires_in=timedelta(minutes=1),
    )
    with pytest.raises(AuthenticationError):
        authenticator.authenticate(expired)


def test_api_key_adapter_stores_hash_and_returns_tenant_identity():
    raw_key = "chatpro_test_key_123"
    record = APIKeyRecord.from_plaintext(
        raw_key,
        tenant_id="tenant-a",
        user_id="service-account",
        key_id="key-1",
    )
    authenticator = APIKeyAuthenticator([record])

    identity = authenticator.authenticate(raw_key)

    assert raw_key not in record.model_dump_json()
    assert identity.auth_method == "api_key"
    assert identity.tenant_id == "tenant-a"
    with pytest.raises(AuthenticationError):
        authenticator.authenticate("wrong-key")


@pytest.mark.asyncio
async def test_jsonl_audit_records_actor_action_resource_outcome_without_secret(
    tmp_path,
):
    path = tmp_path / "audit.jsonl"
    logger = JSONLAuditLogger(path)
    secret = "header-secret-value"

    await logger.record(
        identity=_identity(),
        action="ingest",
        resource="kb:kb-1",
        outcome=AuditOutcome.DENIED,
        metadata={"reason": "viewer role", "authorization": secret},
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["actor_id"] == "user-1"
    assert payload["tenant_id"] == "tenant-a"
    assert payload["action"] == "ingest"
    assert payload["resource"] == "kb:kb-1"
    assert payload["outcome"] == "denied"
    assert secret not in path.read_text(encoding="utf-8")


def test_chat_api_rejects_payload_tenant_switch_and_audits_denial():
    jwt_auth = JWTAuthenticator("integration-secret-with-enough-length")
    identity = _identity(user="viewer")
    token = jwt_auth.issue_token(identity)
    memberships = InMemoryMembershipStore(
        [
            KnowledgeBaseMembership(
                tenant_id="tenant-a",
                user_id="viewer",
                knowledge_base_id="kb-1",
                role=Role.VIEWER,
            )
        ]
    )

    class MemoryAudit:
        def __init__(self):
            self.events = []

        async def record(self, **event):
            self.events.append(event)

    class UnusedChatService:
        async def chat_stream(self, query, scope, *, top_k=5):
            yield {"event": "final", "data": "{}"}

    audit = MemoryAudit()
    app = FastAPI()
    app.include_router(router)
    app.state.chatpro_authenticator = CompositeAuthenticator(
        jwt_auth, APIKeyAuthenticator([])
    )
    app.state.chatpro_authorizer = Authorizer(memberships)
    app.state.chatpro_audit_logger = audit
    app.state.chatpro_chat_service = UnusedChatService()
    client = TestClient(app)

    response = client.post(
        "/api/chatpro/v1/chat/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "query": "跨租户问题",
            "tenant_id": "tenant-b",
            "knowledge_base_id": "kb-1",
        },
    )

    assert response.status_code == 403
    assert audit.events[0]["identity"].tenant_id == "tenant-a"
    assert audit.events[0]["outcome"] == AuditOutcome.DENIED
