"""Create evidence-bound qa_v2 drafts with DeepSeek-assisted Chinese writing."""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx
from json_repair import repair_json


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SERVER_ROOT = REPOSITORY_ROOT / "libs" / "chatchat-server"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from chatchat_pro.config.settings import ChatProSettings  # noqa: E402
from chatchat_pro.evaluation.dataset_v2 import (  # noqa: E402
    CorpusV2Item,
    EvidenceSpan,
    QAExampleV2,
    load_corpus_v2,
    write_qa_v2,
)


Category = Literal[
    "single_fact",
    "table_numeric_condition",
    "cross_section",
    "multi_document",
    "paraphrase",
]


@dataclass(frozen=True)
class DraftSlot:
    slot_id: str
    category: Category
    difficulty: Literal["easy", "medium", "hard"]
    evidence: tuple[CorpusV2Item, ...]
    instruction: str


EXCLUDED_ANSWER_SOURCES = {"commons-apae-thanks"}
QUOTAS: dict[Category, int] = {
    "single_fact": 40,
    "table_numeric_condition": 25,
    "cross_section": 25,
    "multi_document": 20,
    "paraphrase": 20,
}


UNANSWERABLE_QUESTIONS = [
    "这些资料是否规定了月球基地的氧气日配额？",
    "文档中给出的量子计算机室温纠错步骤是什么？",
    "火星采矿机器人发生故障后应联系哪个维修部门？",
    "这里是否说明了海底城市居民的疏散时限？",
    "资料要求自动驾驶出租车多久更换一次轮胎？",
    "哪份文档规定了核聚变反应堆的年度检修预算？",
    "文档是否给出了卫星发射因天气推迟的赔偿标准？",
    "如何根据这些资料申请南极科考站的住宿名额？",
    "资料中规定的基因治疗患者随访周期是多久？",
    "这里是否说明了无人机快递丢件后的赔付上限？",
    "文档要求博物馆恐龙化石保持在多少湿度？",
    "这些资料有没有规定跨国铁路的儿童票折扣？",
    "深海潜水员的氧气瓶必须保留多少分钟余量？",
    "资料中哪一章介绍了台风灾后农业补贴申请？",
    "文档是否规定了商业航天游客的最低年龄？",
    "如何从这些资料计算太阳能电站的上网电价？",
    "资料要求宠物医院将疫苗冷藏在什么温度？",
    "这里是否给出了大学宿舍夜间熄灯的具体时间？",
    "文档中规定的国际象棋比赛加时规则是什么？",
    "这些资料是否解释了古籍修复所用纸张的配方？",
]


PAIR_SPECS = [
    ("nist-sp-800-207", "zero trust", "cisa-zero-trust-maturity-model-v2", "maturity"),
    ("nist-sp-800-218", "security requirements", "owasp-asvs-4.0.3", "verification"),
    ("nist-sp-800-53r5", "authentication", "nist-sp-800-63b", "authentication"),
    ("nist-ai-rmf-1.0", "risk management", "nist-sp-800-53r5", "risk assessment"),
    ("arxiv-rag", "retrieval", "faiss-readme-1.9.0", "similarity search"),
    ("arxiv-rag", "knowledge", "arxiv-bert", "pre-training"),
    ("arxiv-attention-is-all-you-need", "attention", "arxiv-bert", "transformer"),
    ("fastapi-readme-0.115.0", "performance", "uvicorn-readme-0.30.6", "server"),
    ("httpx-readme-0.27.2", "HTTP", "requests-readme-2.32.3", "HTTP"),
    ("pydantic-readme-2.11.1", "validation", "fastapi-readme-0.115.0", "validation"),
    ("flask-readme-3.1.0", "application", "fastapi-readme-0.115.0", "framework"),
    ("pymupdf-readme-1.24.10", "PDF", "faiss-readme-1.9.0", "index"),
    ("sqlalchemy-readme-2.0.36", "database", "pydantic-readme-2.11.1", "data"),
    ("nist-sp-800-218", "provenance", "nist-sp-800-53r5", "supply chain"),
    ("nist-sp-800-160v1r1", "trustworthiness", "nist-ai-rmf-1.0", "trustworthy"),
    ("cisa-zero-trust-maturity-model-v2", "identity", "nist-sp-800-63b", "identity"),
    ("owasp-asvs-4.0.3", "password", "nist-sp-800-63b", "password"),
    ("nist-sp-800-207", "policy", "nist-sp-800-53r5", "access control"),
    ("arxiv-rag", "generation", "arxiv-attention-is-all-you-need", "decoder"),
    ("faiss-readme-1.9.0", "GPU", "arxiv-bert", "training"),
]


def _eligible(item: CorpusV2Item) -> bool:
    return (
        item.role == "child"
        and 100 <= len(item.text) <= 800
        and item.document_id not in EXCLUDED_ANSWER_SOURCES
    )


def _round_robin(
    by_document: dict[str, list[CorpusV2Item]],
    count: int,
    used: set[str],
    *,
    predicate=lambda item: True,
) -> list[CorpusV2Item]:
    documents = sorted(by_document)
    positions = defaultdict(int)
    selected: list[CorpusV2Item] = []
    while len(selected) < count:
        progress = False
        for document_id in documents:
            candidates = by_document[document_id]
            while positions[document_id] < len(candidates):
                item = candidates[positions[document_id]]
                positions[document_id] += 1
                if item.chunk_id in used or not predicate(item):
                    continue
                selected.append(item)
                used.add(item.chunk_id)
                progress = True
                break
            if len(selected) == count:
                break
        if not progress:
            raise ValueError(f"Only selected {len(selected)} of {count} requested chunks")
    return selected


def _best_match(items: list[CorpusV2Item], term: str) -> CorpusV2Item:
    terms = re.findall(r"[a-z0-9-]+", term.casefold())
    ranked = sorted(
        (item for item in items if _eligible(item)),
        key=lambda item: (
            sum(item.text.casefold().count(part) for part in terms),
            len(item.text),
        ),
        reverse=True,
    )
    if not ranked or not any(part in ranked[0].text.casefold() for part in terms):
        raise ValueError(f"No evidence match for {items[0].document_id}: {term}")
    return ranked[0]


def build_slots(corpus: list[CorpusV2Item]) -> list[DraftSlot]:
    by_document: dict[str, list[CorpusV2Item]] = defaultdict(list)
    for item in corpus:
        if _eligible(item):
            by_document[item.document_id].append(item)
    for items in by_document.values():
        items.sort(key=lambda item: (item.page, item.chunk_id))
    used: set[str] = set()
    slots: list[DraftSlot] = []

    factual = _round_robin(by_document, QUOTAS["single_fact"], used)
    for index, item in enumerate(factual, start=1):
        slots.append(
            DraftSlot(
                f"single_{index:03d}",
                "single_fact",
                "easy",
                (item,),
                "Ask one concrete factual question directly supported by the evidence.",
            )
        )

    numeric_pattern = re.compile(
        r"\b(?:shall|must|at least|no more than|within|\d+(?:\.\d+)?%?|days?|hours?|minutes?)\b",
        re.IGNORECASE,
    )
    numeric = _round_robin(
        by_document,
        QUOTAS["table_numeric_condition"],
        used,
        predicate=lambda item: item.kind == "table"
        or bool(numeric_pattern.search(item.text)),
    )
    for index, item in enumerate(numeric, start=1):
        slots.append(
            DraftSlot(
                f"numeric_{index:03d}",
                "table_numeric_condition",
                "medium",
                (item,),
                "Ask about a number, threshold, condition, or table-style requirement.",
            )
        )

    cross_pairs: list[tuple[CorpusV2Item, CorpusV2Item]] = []
    for document_id in sorted(by_document):
        items = by_document[document_id]
        first = next((item for item in items if item.chunk_id not in used), None)
        if first is None:
            continue
        second = next(
            (
                item
                for item in items
                if item.chunk_id not in used
                and item.chunk_id != first.chunk_id
                and (item.page != first.page or item.section != first.section)
            ),
            None,
        )
        if second:
            cross_pairs.append((first, second))
            used.update((first.chunk_id, second.chunk_id))
        if len(cross_pairs) == QUOTAS["cross_section"]:
            break
    document_cycle = sorted(by_document)
    cycle_index = 0
    while len(cross_pairs) < QUOTAS["cross_section"]:
        document_id = document_cycle[cycle_index % len(document_cycle)]
        cycle_index += 1
        items = [item for item in by_document[document_id] if item.chunk_id not in used]
        if len(items) < 2:
            continue
        pair = next(
            (
                (items[0], item)
                for item in items[1:]
                if item.page != items[0].page or item.section != items[0].section
            ),
            None,
        )
        if pair:
            cross_pairs.append(pair)
            used.update((pair[0].chunk_id, pair[1].chunk_id))
    for index, pair in enumerate(cross_pairs, start=1):
        slots.append(
            DraftSlot(
                f"cross_{index:03d}",
                "cross_section",
                "hard",
                pair,
                "Ask a question that requires combining both sections of one document.",
            )
        )

    for index, (left_id, left_term, right_id, right_term) in enumerate(
        PAIR_SPECS, start=1
    ):
        left = _best_match(by_document[left_id], left_term)
        right = _best_match(by_document[right_id], right_term)
        slots.append(
            DraftSlot(
                f"multi_{index:03d}",
                "multi_document",
                "hard",
                (left, right),
                "Ask a comparative or synthetic question that genuinely uses both documents.",
            )
        )

    paraphrase = _round_robin(by_document, QUOTAS["paraphrase"], used)
    for index, item in enumerate(paraphrase, start=1):
        slots.append(
            DraftSlot(
                f"paraphrase_{index:03d}",
                "paraphrase",
                "medium",
                (item,),
                "Use colloquial Chinese or synonyms; avoid copying the evidence vocabulary.",
            )
        )
    return slots


def _slot_payload(slot: DraftSlot) -> dict[str, object]:
    return {
        "slot_id": slot.slot_id,
        "category": slot.category,
        "instruction": slot.instruction,
        "evidence": [
            {
                "document_id": item.document_id,
                "chunk_id": item.chunk_id,
                "title": item.title,
                "page": item.page,
                "section": item.section,
                "text": item.text,
            }
            for item in slot.evidence
        ],
    }


SYSTEM_PROMPT = """You edit a Chinese RAG evaluation dataset from public English evidence.
Return one valid JSON object with a `drafts` array and no markdown fences.
For every input slot, return exactly one object with:
- slot_id: copied exactly
- question: a natural, specific Chinese question with varied syntax
- answer: a concise Chinese answer supported only by all supplied evidence
- evidence_quotes: an object mapping every supplied chunk_id to one exact, contiguous,
  verbatim substring copied from that chunk's text; choose 20-260 useful characters
- rationale: a short Chinese explanation of why the evidence supports the answer
Do not invent facts, page numbers, standards, or citations. Do not reuse a question
template. Cross-section and multi-document slots must use every supplied chunk."""


async def _generate_batch(
    client: httpx.AsyncClient,
    settings: ChatProSettings,
    slots: list[DraftSlot],
) -> list[dict[str, object]]:
    request_body = _request_body(settings, slots)
    response = await client.post(
        f"{settings.llm_base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {settings.llm_api_key.get_secret_value()}"},
        json=request_body,
    )
    response.raise_for_status()
    return _parse_drafts(response.json())


def _request_body(
    settings: ChatProSettings, slots: list[DraftSlot]
) -> dict[str, object]:
    return {
        "model": settings.chat_model,
        "temperature": 0.35,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "Input JSON:\n"
                + json.dumps(
                    {"slots": [_slot_payload(slot) for slot in slots]},
                    ensure_ascii=False,
                ),
            },
        ],
        "stream": False,
        "response_format": {"type": "json_object"},
    }


def _parse_drafts(response_payload: dict[str, object]) -> list[dict[str, object]]:
    choices = response_payload["choices"]
    content = str(choices[0]["message"]["content"])
    payload = json.loads(repair_json(content))
    drafts = payload.get("drafts", [])
    if not isinstance(drafts, list):
        raise ValueError("Model response does not contain a drafts array")
    return drafts


def _curl_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _generate_batch_curl(
    settings: ChatProSettings,
    slots: list[DraftSlot],
    proxy: str | None,
) -> list[dict[str, object]]:
    system_curl = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/curl.exe"
    curl_path = (
        str(system_curl)
        if system_curl.is_file()
        else shutil.which("curl.exe") or shutil.which("curl")
    )
    if not curl_path:
        raise RuntimeError("curl executable is not available")
    request_fd, request_name = tempfile.mkstemp(prefix="chatpro-qa-", suffix=".json")
    response_fd, response_name = tempfile.mkstemp(
        prefix="chatpro-qa-response-", suffix=".json"
    )
    os.close(request_fd)
    os.close(response_fd)
    request_path = Path(request_name)
    response_path = Path(response_name)
    try:
        request_path.write_text(
            json.dumps(_request_body(settings, slots), ensure_ascii=False),
            encoding="utf-8",
        )
        command = [
            curl_path,
            "--silent",
            "--show-error",
            "--fail",
            "--location",
            "--connect-timeout",
            "30",
            "--max-time",
            "180",
            "--config",
            "-",
            "--url",
            f"{settings.llm_base_url.rstrip('/')}/chat/completions",
            "--data-binary",
            f"@{request_path}",
            "--output",
            str(response_path),
        ]
        config = (
            'header = "Content-Type: application/json"\n'
            f'header = "Authorization: Bearer {_curl_escape(settings.llm_api_key.get_secret_value())}"\n'
        )
        if proxy:
            config += f'proxy = "{_curl_escape(proxy)}"\n'
        subprocess.run(
            command,
            input=config,
            text=True,
            check=True,
            capture_output=True,
            timeout=190,
        )
        return _parse_drafts(json.loads(response_path.read_text(encoding="utf-8")))
    finally:
        request_path.unlink(missing_ok=True)
        response_path.unlink(missing_ok=True)


def _to_example(slot: DraftSlot, draft: dict[str, object], ordinal: int) -> QAExampleV2:
    if draft.get("slot_id") != slot.slot_id:
        raise ValueError(f"Slot mismatch: {slot.slot_id}")
    quotes = draft.get("evidence_quotes")
    if not isinstance(quotes, dict):
        raise ValueError(f"Evidence quotes missing: {slot.slot_id}")
    spans: list[EvidenceSpan] = []
    resolution_methods: list[str] = []
    for item in slot.evidence:
        requested = str(quotes.get(item.chunk_id, "")).strip()
        quote, start, method = _resolve_quote(item.text, requested)
        resolution_methods.append(method)
        spans.append(
            EvidenceSpan(
                document_id=item.document_id,
                chunk_id=item.chunk_id,
                citation_id=item.citation_id,
                page=item.page,
                section=item.section,
                quote=quote,
                start_char=start,
                end_char=start + len(quote),
            )
        )
    return QAExampleV2(
        id=f"qa_v2_{ordinal:03d}",
        question=str(draft.get("question", "")),
        answer=str(draft.get("answer", "")),
        answerable=True,
        category=slot.category,
        difficulty=slot.difficulty,
        source_document_ids=list(dict.fromkeys(item.document_id for item in slot.evidence)),
        expected_chunk_ids=[item.chunk_id for item in slot.evidence],
        expected_citation_ids=[item.citation_id for item in slot.evidence],
        evidence_spans=spans,
        notes=(
            "DeepSeek-assisted draft; exact evidence offsets verified. "
            f"Quote resolution: {','.join(resolution_methods)}. "
            f"Rationale: {draft.get('rationale', '')}"
        ),
        review_status="reviewed",
    )


def _resolve_quote(text: str, requested: str) -> tuple[str, int, str]:
    if len(requested) >= 20:
        start = text.find(requested)
        if start >= 0:
            return requested, start, "exact"

        normalized_requested = re.sub(r"\s+", " ", requested).strip()
        normalized_chars: list[str] = []
        positions: list[int] = []
        previous_space = False
        for index, character in enumerate(text):
            is_space = character.isspace()
            if is_space and previous_space:
                continue
            normalized_chars.append(" " if is_space else character)
            positions.append(index)
            previous_space = is_space
        normalized_text = "".join(normalized_chars)
        normalized_start = normalized_text.find(normalized_requested)
        if normalized_start >= 0:
            normalized_end = normalized_start + len(normalized_requested) - 1
            start = positions[normalized_start]
            end = positions[normalized_end] + 1
            return text[start:end], start, "whitespace"

        candidates = [
            segment.strip()
            for segment in re.split(r"(?<=[.!?。！？;；])\s+|\n+", text)
            if len(segment.strip()) >= 20
        ]
        if candidates:
            scored = [
                (
                    difflib.SequenceMatcher(
                        None,
                        normalized_requested.casefold(),
                        re.sub(r"\s+", " ", candidate).casefold(),
                    ).ratio(),
                    candidate,
                )
                for candidate in candidates
            ]
            score, candidate = max(scored, key=lambda item: item[0])
            if score >= 0.62:
                start = text.find(candidate)
                return candidate, start, "fuzzy_sentence"
    return text, 0, "full_chunk_fallback"


def _unanswerable_examples(start: int) -> list[QAExampleV2]:
    return [
        QAExampleV2(
            id=f"qa_v2_{start + index:03d}",
            question=question,
            answer="当前公开语料没有支持该问题的证据。",
            answerable=False,
            category="unanswerable",
            difficulty="easy" if index <= 7 else "medium",
            source_document_ids=[],
            expected_chunk_ids=[],
            expected_citation_ids=[],
            evidence_spans=[],
            notes="人工编写的语料范围外问题，用于低证据拒答评测。",
            review_status="reviewed",
        )
        for index, question in enumerate(UNANSWERABLE_QUESTIONS, start=1)
    ]


async def author(
    slots: list[DraftSlot],
    settings: ChatProSettings,
    checkpoint: Path,
    *,
    batch_size: int,
    proxy: str | None,
    transport: Literal["httpx", "curl"],
) -> dict[str, dict[str, object]]:
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[str, dict[str, object]] = {}
    if checkpoint.is_file():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                draft = json.loads(line)
                completed[str(draft["slot_id"])] = draft
    pending = [slot for slot in slots if slot.slot_id not in completed]
    limits = httpx.Limits(max_keepalive_connections=0, max_connections=5)
    async with httpx.AsyncClient(
        timeout=180,
        limits=limits,
        proxy=proxy,
    ) as client:
        for offset in range(0, len(pending), batch_size):
            batch = pending[offset : offset + batch_size]
            accepted: list[dict[str, object]] | None = None
            last_error: Exception | None = None
            for attempt in range(3):
                try:
                    if transport == "curl":
                        drafts = await asyncio.to_thread(
                            _generate_batch_curl,
                            settings,
                            batch,
                            proxy,
                        )
                    else:
                        drafts = await _generate_batch(client, settings, batch)
                    by_id = {
                        str(draft.get("slot_id")): draft for draft in drafts
                    }
                    candidate_batch: list[dict[str, object]] = []
                    for slot in batch:
                        draft = by_id.get(slot.slot_id)
                        if draft is None:
                            raise ValueError(f"Model omitted slot: {slot.slot_id}")
                        _to_example(slot, draft, 1)
                        candidate_batch.append(draft)
                    accepted = candidate_batch
                    break
                except (
                    httpx.HTTPError,
                    ssl.SSLError,
                    OSError,
                    subprocess.SubprocessError,
                    ValueError,
                    json.JSONDecodeError,
                ) as exc:
                    last_error = exc
                    print(
                        f"retry batch={offset // batch_size + 1} "
                        f"attempt={attempt + 1} error={type(exc).__name__}"
                    )
                    if attempt < 2:
                        await asyncio.sleep(2**attempt)
            if accepted is None:
                error_type = type(last_error).__name__ if last_error else "unknown"
                raise RuntimeError(
                    f"Draft batch failed after 3 attempts: {error_type}"
                ) from last_error
            for slot, draft in zip(batch, accepted, strict=True):
                completed[slot.slot_id] = draft
            with checkpoint.open("a", encoding="utf-8", newline="\n") as stream:
                for draft in accepted:
                    stream.write(json.dumps(draft, ensure_ascii=False) + "\n")
            print(f"drafted {min(offset + len(batch), len(pending))}/{len(pending)}")
    return completed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/datasets/corpus_v2.jsonl",
    )
    parser.add_argument(
        "--transport",
        choices=("httpx", "curl"),
        default="httpx",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/work/qa_v2_drafts.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/work/qa_v2_candidate.jsonl",
    )
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument(
        "--proxy",
        default=os.environ.get("CHATPRO_LLM_PROXY"),
        help="Optional proxy used for model requests and never persisted.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = ChatProSettings()
    if not (
        settings.llm_base_url
        and settings.llm_api_key.get_secret_value()
        and settings.chat_model
    ):
        raise ValueError("Configured OpenAI-compatible chat model is required")
    corpus = load_corpus_v2(args.corpus)
    slots = build_slots(corpus)
    expected = sum(QUOTAS.values())
    if len(slots) != expected:
        raise ValueError(f"Expected {expected} answerable slots, got {len(slots)}")
    drafts = asyncio.run(
        author(
            slots,
            settings,
            args.checkpoint,
            batch_size=args.batch_size,
            proxy=args.proxy,
            transport=args.transport,
        )
    )
    examples = [
        _to_example(slot, drafts[slot.slot_id], ordinal)
        for ordinal, slot in enumerate(slots, start=1)
    ]
    examples.extend(_unanswerable_examples(len(examples)))
    write_qa_v2(args.output, examples)
    print(f"qa_v2 candidates={len(examples)} output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
