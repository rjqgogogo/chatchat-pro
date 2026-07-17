"""Actionable ingestion exceptions suitable for API serialization."""

from __future__ import annotations

from pathlib import Path


class ParserError(Exception):
    def __init__(
        self,
        *,
        code: str,
        source: Path,
        parser: str,
        message: str,
        action: str,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.source = str(source)
        self.parser = parser
        self.message = message
        self.action = action

    def as_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "source": self.source,
            "parser": self.parser,
            "message": self.message,
            "action": self.action,
        }
