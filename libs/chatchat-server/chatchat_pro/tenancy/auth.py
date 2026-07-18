"""JWT and hashed API-key authentication adapters."""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Literal

import jwt
from pydantic import BaseModel, ConfigDict, Field

from chatchat_pro.domain.tenancy import Identity


class AuthenticationError(ValueError):
    pass


class APIKeyRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    key_id: str = Field(min_length=1)
    key_hash: str = Field(min_length=64, max_length=64)
    tenant_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    enabled: bool = True
    expires_at: datetime | None = None
    revoked_at: datetime | None = None

    @classmethod
    def from_plaintext(
        cls,
        value: str,
        *,
        tenant_id: str,
        user_id: str,
        key_id: str,
    ) -> "APIKeyRecord":
        return cls(
            key_id=key_id,
            key_hash=hashlib.sha256(value.encode("utf-8")).hexdigest(),
            tenant_id=tenant_id,
            user_id=user_id,
        )


class JWTAuthenticator:
    def __init__(
        self,
        secret: str,
        *,
        algorithm: Literal["HS256", "HS384", "HS512"] = "HS256",
        issuer: str = "chatchat-pro",
    ) -> None:
        if len(secret) < 24:
            raise ValueError("JWT secret must contain at least 24 characters.")
        self.secret = secret
        self.algorithm = algorithm
        self.issuer = issuer

    def issue_token(
        self,
        identity: Identity,
        *,
        expires_in: timedelta = timedelta(hours=1),
        now: datetime | None = None,
    ) -> str:
        issued_at = now or datetime.now(UTC)
        return jwt.encode(
            {
                "sub": identity.user_id,
                "tenant_id": identity.tenant_id,
                "credential_id": identity.credential_id,
                "iat": issued_at,
                "exp": issued_at + expires_in,
                "iss": self.issuer,
            },
            self.secret,
            algorithm=self.algorithm,
        )

    def authenticate(self, token: str) -> Identity:
        try:
            payload = jwt.decode(
                token,
                self.secret,
                algorithms=[self.algorithm],
                issuer=self.issuer,
                options={"require": ["sub", "tenant_id", "exp", "iat", "iss"]},
            )
            return Identity(
                tenant_id=payload["tenant_id"],
                user_id=payload["sub"],
                auth_method="jwt",
                credential_id=payload.get("credential_id", ""),
            )
        except (jwt.PyJWTError, KeyError, ValueError) as exc:
            raise AuthenticationError("JWT validation failed.") from exc


class APIKeyAuthenticator:
    def __init__(
        self,
        records: list[APIKeyRecord],
        *,
        loader: Callable[[], list[APIKeyRecord]] | None = None,
    ) -> None:
        self.records = records
        self.loader = loader

    def authenticate(self, api_key: str) -> Identity:
        supplied_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
        records = self.loader() if self.loader is not None else self.records
        now = datetime.now(UTC)
        for record in records:
            if (
                record.enabled
                and record.revoked_at is None
                and (record.expires_at is None or record.expires_at > now)
                and hmac.compare_digest(record.key_hash, supplied_hash)
            ):
                return Identity(
                    tenant_id=record.tenant_id,
                    user_id=record.user_id,
                    auth_method="api_key",
                    credential_id=record.key_id,
                )
        raise AuthenticationError("API key validation failed.")


class CompositeAuthenticator:
    def __init__(
        self,
        jwt_authenticator: JWTAuthenticator,
        api_key_authenticator: APIKeyAuthenticator,
    ) -> None:
        self.jwt = jwt_authenticator
        self.api_key = api_key_authenticator

    def authenticate(self, *, authorization: str = "", api_key: str = "") -> Identity:
        scheme, _, token = authorization.partition(" ")
        if scheme.casefold() == "bearer" and token:
            return self.jwt.authenticate(token)
        if api_key:
            return self.api_key.authenticate(api_key)
        raise AuthenticationError("Provide a Bearer token or API key.")
