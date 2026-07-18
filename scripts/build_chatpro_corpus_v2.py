"""Build stable corpus_v2 chunks from the verified public source manifest."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SERVER_ROOT = REPOSITORY_ROOT / "libs" / "chatchat-server"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from chatchat_pro.domain.documents import stable_digest  # noqa: E402
from chatchat_pro.evaluation.dataset_v2 import (  # noqa: E402
    CorpusV2Item,
    write_corpus_v2,
)
from chatchat_pro.evaluation.sources import (  # noqa: E402
    SourceManifestEntry,
    load_source_manifest,
    sha256_file,
)
from chatchat_pro.ingestion.chunker import StructureAwareChunker  # noqa: E402
from chatchat_pro.ingestion.parsers import (  # noqa: E402
    MarkdownParser,
    PyMuPDFParser,
    TextParser,
)


def _stable_items(
    entry: SourceManifestEntry,
    chunks: list[object],
    *,
    max_chars: int,
) -> list[CorpusV2Item]:
    coalesced: list[object] = []
    for chunk in chunks:
        previous = coalesced[-1] if coalesced else None
        can_merge = (
            previous is not None
            and previous.role == "child"
            and chunk.role == "child"
            and previous.page == chunk.page
            and previous.parent_id == chunk.parent_id
            and previous.kind == chunk.kind
            and previous.kind.value != "table"
            and len(previous.text) < max_chars // 2
            and len(chunk.text) < max_chars // 2
            and len(previous.text) + len(chunk.text) + 1 <= max_chars
        )
        if can_merge:
            previous.text = f"{previous.text}\n{chunk.text}"
        else:
            coalesced.append(chunk.model_copy(deep=True))
    chunks = coalesced
    id_map: dict[str, str] = {}
    for ordinal, chunk in enumerate(chunks):
        id_map[chunk.chunk_id] = stable_digest(
            entry.source_id,
            chunk.page,
            chunk.role,
            chunk.heading_path,
            chunk.text,
            ordinal,
            prefix="chk_",
        )
    items: list[CorpusV2Item] = []
    for chunk in chunks:
        chunk_id = id_map[chunk.chunk_id]
        citation_id = f"{entry.source_id}:p{chunk.page}:{chunk_id[-10:]}"
        items.append(
            CorpusV2Item(
                document_id=entry.source_id,
                chunk_id=chunk_id,
                citation_id=citation_id,
                title=entry.title,
                text=chunk.text,
                source=str(entry.original_url),
                page=chunk.page,
                section=" > ".join(chunk.heading_path),
                kind=chunk.kind.value,
                role=chunk.role,
                parent_id=id_map.get(chunk.parent_id) if chunk.parent_id else None,
            )
        )
    return items


async def build_corpus(
    entries: list[SourceManifestEntry],
    sources_root: Path,
    ocr_path: Path,
    *,
    max_chars: int,
    overlap_chars: int,
) -> list[CorpusV2Item]:
    ocr_by_source = {
        record["source_id"]: record
        for record in (
            json.loads(line)
            for line in ocr_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    chunker = StructureAwareChunker(
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    output: list[CorpusV2Item] = []
    for entry in entries:
        source_path = sources_root / entry.local_path
        if sha256_file(source_path) != entry.sha256:
            raise ValueError(f"Source checksum mismatch: {entry.source_id}")
        if entry.requires_ocr:
            record = ocr_by_source.get(entry.source_id)
            if record is None or not record["text"].strip():
                raise ValueError(f"OCR result missing: {entry.source_id}")
            for part_index, text in enumerate(chunker.split_text(record["text"])):
                chunk_id = stable_digest(
                    entry.source_id,
                    1,
                    part_index,
                    text,
                    prefix="chk_",
                )
                output.append(
                    CorpusV2Item(
                        document_id=entry.source_id,
                        chunk_id=chunk_id,
                        citation_id=f"{entry.source_id}:p1:{chunk_id[-10:]}",
                        title=entry.title,
                        text=text,
                        source=str(entry.original_url),
                        page=1,
                        section="OCR page 1",
                        kind="image",
                        role="child",
                    )
                )
            continue
        if entry.document_type == "pdf":
            parser = PyMuPDFParser()
        elif entry.document_type == "markdown":
            parser = MarkdownParser()
        else:
            parser = TextParser()
        document = await parser.parse(source_path)
        output.extend(
            _stable_items(
                entry,
                chunker.chunk(document),
                max_chars=max_chars,
            )
        )
    chunk_ids = [item.chunk_id for item in output]
    citations = [item.citation_id for item in output]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("corpus_v2 generated duplicate chunk IDs")
    if len(set(citations)) != len(citations):
        raise ValueError("corpus_v2 generated duplicate citation IDs")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/datasets/source_manifest_v2.jsonl",
    )
    parser.add_argument(
        "--sources-root",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/sources/qa_v2",
    )
    parser.add_argument(
        "--ocr-results",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/datasets/ocr_results_v2.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/datasets/corpus_v2.jsonl",
    )
    parser.add_argument("--max-chars", type=int, default=800)
    parser.add_argument("--overlap-chars", type=int, default=100)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    entries = load_source_manifest(args.manifest)
    items = asyncio.run(
        build_corpus(
            entries,
            args.sources_root,
            args.ocr_results,
            max_chars=args.max_chars,
            overlap_chars=args.overlap_chars,
        )
    )
    write_corpus_v2(args.output, items)
    print(
        f"corpus chunks={len(items)} documents={len({i.document_id for i in items})} "
        f"output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
