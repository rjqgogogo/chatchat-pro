"""Knowledge-base RBAC with mandatory tenant matching."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from chatchat_pro.domain.tenancy import Identity, KnowledgeBaseMembership, Role


class AuthorizationError(PermissionError):
    pass


class MembershipStore(Protocol):
    def find(
        self, tenant_id: str, user_id: str, knowledge_base_id: str
    ) -> KnowledgeBaseMembership | None: ...


class InMemoryMembershipStore:
    def __init__(self, memberships: Iterable[KnowledgeBaseMembership] = ()) -> None:
        self._memberships = {
            (
                membership.tenant_id,
                membership.user_id,
                membership.knowledge_base_id,
            ): membership
            for membership in memberships
        }

    def find(
        self, tenant_id: str, user_id: str, knowledge_base_id: str
    ) -> KnowledgeBaseMembership | None:
        return self._memberships.get((tenant_id, user_id, knowledge_base_id))


ROLE_LEVEL = {Role.VIEWER: 1, Role.EDITOR: 2, Role.OWNER: 3}
ACTION_LEVEL = {
    "read": 1,
    "query": 1,
    "ingest": 2,
    "update": 2,
    "delete": 2,
    "manage": 3,
}


class Authorizer:
    def __init__(self, memberships: MembershipStore) -> None:
        self.memberships = memberships

    def require(
        self, identity: Identity, knowledge_base_id: str, action: str
    ) -> KnowledgeBaseMembership:
        required_level = ACTION_LEVEL.get(action)
        if required_level is None:
            raise ValueError(f"Unknown authorization action: {action}")
        membership = self.memberships.find(
            identity.tenant_id, identity.user_id, knowledge_base_id
        )
        if membership is None or membership.tenant_id != identity.tenant_id:
            raise AuthorizationError("Knowledge-base membership is missing.")
        if ROLE_LEVEL[membership.role] < required_level:
            raise AuthorizationError("The membership role does not permit this action.")
        return membership
