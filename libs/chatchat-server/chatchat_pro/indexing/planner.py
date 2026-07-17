"""Pure incremental create/update/delete/unchanged planning."""

from __future__ import annotations

from chatchat_pro.domain.documents import CanonicalDocument, DocumentChunk
from chatchat_pro.indexing.fingerprints import chunk_fingerprint, document_fingerprint
from chatchat_pro.indexing.models import (
    IndexAction,
    IndexOperation,
    IndexPlan,
    StoredDocument,
)

IncomingDocuments = dict[str, tuple[CanonicalDocument, list[DocumentChunk]]]


def build_plan(
    stored: dict[str, StoredDocument], incoming: IncomingDocuments
) -> IndexPlan:
    operations: list[IndexOperation] = []
    for document_id in sorted(stored.keys() - incoming.keys()):
        operations.append(
            IndexOperation(
                action=IndexAction.DELETE,
                document_id=document_id,
                deleted_chunk_ids=sorted(stored[document_id].chunks),
            )
        )
    for document_id in sorted(incoming):
        document, chunks = incoming[document_id]
        current = stored.get(document_id)
        incoming_fingerprints = {
            chunk.chunk_id: chunk_fingerprint(chunk) for chunk in chunks
        }
        if current is None:
            operations.append(
                IndexOperation(
                    action=IndexAction.CREATE,
                    document_id=document_id,
                    changed_chunk_ids=sorted(incoming_fingerprints),
                )
            )
            continue
        changed = sorted(
            chunk_id
            for chunk_id, fingerprint in incoming_fingerprints.items()
            if chunk_id not in current.chunks
            or current.chunks[chunk_id].fingerprint != fingerprint
        )
        deleted = sorted(current.chunks.keys() - incoming_fingerprints.keys())
        if (
            current.fingerprint == document_fingerprint(document)
            and not changed
            and not deleted
        ):
            action = IndexAction.UNCHANGED
        else:
            action = IndexAction.UPDATE
        operations.append(
            IndexOperation(
                action=action,
                document_id=document_id,
                changed_chunk_ids=changed,
                deleted_chunk_ids=deleted,
            )
        )
    return IndexPlan(operations=operations)
