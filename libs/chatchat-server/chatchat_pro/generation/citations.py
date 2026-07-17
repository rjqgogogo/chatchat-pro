"""Validation of model-produced citations against retrieved contexts."""

from __future__ import annotations

import re
from dataclasses import dataclass

from chatchat_pro.domain.retrieval import Citation, RetrievalContext

CITATION_PATTERN = re.compile(r"\[([^\[\]\r\n]+)\]")


class CitationValidationError(ValueError):
    pass


@dataclass(frozen=True)
class ValidatedText:
    text: str
    citations: list[Citation]


class CitationValidator:
    def __init__(self, *, strict: bool = False, require_citations: bool = True):
        self.strict = strict
        self.require_citations = require_citations

    def validate(self, answer: str, contexts: list[RetrievalContext]) -> ValidatedText:
        allowed = {
            context.citation.citation_id: context.citation for context in contexts
        }
        referenced = CITATION_PATTERN.findall(answer)
        unsupported = [
            citation_id for citation_id in referenced if citation_id not in allowed
        ]
        if unsupported and self.strict:
            raise CitationValidationError(
                "Answer referenced citations outside the retrieved context."
            )
        cleaned = answer
        for citation_id in unsupported:
            cleaned = cleaned.replace(f"[{citation_id}]", "")
        cleaned = re.sub(r"\s+([，。！？；：,.!?;:])", r"\1", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
        supported_ids = list(
            dict.fromkeys(
                citation_id for citation_id in referenced if citation_id in allowed
            )
        )
        if self.require_citations and contexts and not supported_ids:
            raise CitationValidationError("Answer contains no supported citation.")
        return ValidatedText(
            text=cleaned,
            citations=[allowed[citation_id] for citation_id in supported_ids],
        )
