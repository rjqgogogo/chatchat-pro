"""Tenant, identity, role, membership and audit domain models."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Role(str, Enum):
    OWNER = "owner"
    EDITOR = "editor"
    VIEWER = "viewer"


class AuditOutcome(str, Enum):
    ALLOWED = "allowed"
    DENIED = "denied"
    ERROR = "error"


class Tenant(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str = Field(min_length=1)
    name: str = Field(min_length=1)


class User(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    display_name: str = ""


class KnowledgeBase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str = Field(min_length=1)
    knowledge_base_id: str = Field(min_length=1)
    name: str = Field(min_length=1)


class KnowledgeBaseMembership(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    knowledge_base_id: str = Field(min_length=1)
    role: Role


class Identity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    auth_method: Literal["jwt", "api_key"]
    credential_id: str = ""


class AuditEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    tenant_id: str
    actor_id: str
    auth_method: str
    action: str
    resource: str
    outcome: AuditOutcome
    metadata: dict[str, object] = Field(default_factory=dict)
