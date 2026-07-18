"""Reproducible streaming generation evaluation for a reviewed QA subset."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chatchat_pro.domain.retrieval import (
    Citation,
    QueryStrategy,
    QueryType,
    RetrievalContext,
    RetrievalResult,
    RetrievalScope,
)
from chatchat_pro.evaluation.dataset_v2 import CorpusV2Item, QAExampleV2
from chatchat_pro.evaluation.generation_metrics import calculate_generation_metrics
from chatchat_pro.generation.alignment import CitationAlignmentService
from chatchat_pro.generation.citations import CITATION_PATTERN
from chatchat_pro.generation.context_packing import ContextPackingService
from chatchat_pro.generation.prompt import PROMPT_VERSION
from chatchat_pro.generation.service import EvidenceBoundGenerator
from chatchat_pro.generation.sufficiency import EvidenceSufficiencyPolicy
from chatchat_pro.retrieval.search import tokenize


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return float(ordered[index])


def _is_refusal(row: dict[str, Any]) -> bool:
    """Return the user-visible decision, including safely suppressed answers."""

    status = str(row.get("status"))
    if status == "answered":
        return False
    if status == "partial":
        claims = row.get("claims")
        return not (isinstance(claims, list) and claims)
    return True


def _decision_metrics(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    answered = sum(not _is_refusal(row) for row in answerable)
    correct_refusals = sum(_is_refusal(row) for row in unanswerable)
    false_accepts = sum(not _is_refusal(row) for row in unanswerable)
    false_refusals = sum(_is_refusal(row) for row in answerable)
    return {
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "answerable_answer_rate": answered / max(len(answerable), 1),
        # Kept as a compatibility alias, with an explicit denominator now.
        "answer_rate": answered / max(len(answerable), 1),
        "unanswerable_refusal_accuracy": correct_refusals
        / max(len(unanswerable), 1),
        "refusal_accuracy": correct_refusals / max(len(unanswerable), 1),
        "decision_accuracy": (answered + correct_refusals) / max(len(rows), 1),
        "false_accept": false_accepts,
        "false_accept_rate": false_accepts / max(len(unanswerable), 1),
        "false_refusal": false_refusals,
        "false_refusal_rate": false_refusals / max(len(answerable), 1),
        "validation_failure_count": sum(
            row.get("status") == "validation_failed" for row in rows
        ),
    }


def _category_metrics(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["category"], []).append(row)
    output: dict[str, dict[str, Any]] = {}
    for category, items in sorted(groups.items()):
        decisions = _decision_metrics(items)
        answerable = [item for item in items if item["answerable"]]
        output[category] = {
            "count": len(items),
            **decisions,
            "citation_precision": sum(
                item["citation_precision"] for item in answerable
            )
            / max(len(answerable), 1),
            "citation_recall": sum(item["citation_recall"] for item in answerable)
            / max(len(answerable), 1),
            "answer_relevance": sum(item["answer_relevance"] for item in answerable)
            / max(len(answerable), 1),
        }
    return output


def _write_raw(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _stage_values(rows: list[dict[str, Any]], stage: str) -> list[float]:
    return [
        float(row.get("timings_ms", {}).get(stage, 0.0)) for row in rows
    ]


def _response_cache_key(
    *,
    model_id: str,
    prompt_version: str,
    retrieval_system: str,
    example: QAExampleV2,
    retrieval: RetrievalResult,
    parameters: dict[str, Any],
) -> str:
    payload = {
        "model_id": model_id,
        "prompt_version": prompt_version,
        "retrieval_system": retrieval_system,
        "example_id": example.id,
        "question": example.question,
        "contexts": [
            {
                "citation_id": context.citation.citation_id,
                "score": context.score,
                "text_sha256": hashlib.sha256(
                    context.text.encode("utf-8")
                ).hexdigest(),
            }
            for context in retrieval.contexts
        ],
        "parameters": parameters,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def _read_cache(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not path.is_file():
        return {}
    output: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("cache_key"):
            output[str(row["cache_key"])] = row
    return output


def _append_cache(path: Path | None, row: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def select_subset(
    examples: list[QAExampleV2], per_category: int = 3
) -> list[QAExampleV2]:
    selected: list[QAExampleV2] = []
    categories = sorted({example.category for example in examples})
    for category in categories:
        selected.extend(
            [example for example in examples if example.category == category][
                :per_category
            ]
        )
    return selected


def _retrieval(
    example: QAExampleV2,
    corpus: dict[str, CorpusV2Item],
    retrieval_row: dict[str, Any] | None = None,
) -> RetrievalResult:
    query_types = {
        "single_fact": QueryType.FACTUAL,
        "table_numeric_condition": QueryType.NUMERIC_TABLE,
        "cross_section": QueryType.CROSS_SECTION,
        "multi_document": QueryType.MULTI_HOP,
        "paraphrase": QueryType.SEMANTIC,
        "unanswerable": QueryType.UNANSWERABLE,
    }
    if retrieval_row is None:
        selected = [
            (span.chunk_id, 1.0)
            for span in example.evidence_spans
            if span.chunk_id in corpus
        ]
    else:
        selected = list(
            zip(
                retrieval_row.get("retrieved_chunk_ids", []),
                retrieval_row.get("scores", []),
                strict=False,
            )
        )
    contexts = []
    for chunk_id, score in selected:
        item = corpus.get(str(chunk_id))
        if item is None:
            continue
        contexts.append(
            RetrievalContext(
                text=item.text,
                score=float(score),
                namespace="eval/qa_v2",
                citation=Citation(
                    citation_id=item.citation_id,
                    document_id=item.document_id,
                    chunk_id=item.chunk_id,
                    source=item.source,
                    page=item.page,
                ),
                title=item.title,
                section=item.section,
                kind=item.kind,
                role=item.role,
                parent_id=item.parent_id,
            )
        )
    return RetrievalResult(
        query=example.question,
        strategy=QueryStrategy(
            query_type=query_types[example.category],
            bm25_weight=0.5,
            vector_weight=0.5,
        ),
        expanded_queries=[],
        contexts=contexts,
    )


class _StaticRetriever:
    def __init__(self, result: RetrievalResult) -> None:
        self.result = result

    async def retrieve(
        self, query: str, scope: RetrievalScope, *, top_k: int = 5
    ) -> RetrievalResult:
        del query, scope, top_k
        return self.result


async def evaluate_generation(
    examples: list[QAExampleV2],
    corpus: list[CorpusV2Item],
    model: Any,
    *,
    output_dir: Path,
    model_id: str,
    dataset_path: Path | None = None,
    retrieval_rows: dict[str, dict[str, Any]] | None = None,
    retrieval_system: str = "expected-evidence",
    prompt_version: str = PROMPT_VERSION,
    alignment_service: CitationAlignmentService | None = None,
    context_packer: ContextPackingService | None = None,
    sufficiency_policy: EvidenceSufficiencyPolicy | None = None,
    benchmark_parameters: dict[str, Any] | None = None,
    response_cache_path: Path | None = None,
    use_response_cache: bool = False,
    total_deadline_seconds: float = 100.0,
    resume: bool = False,
    max_cost_usd: float = 0.0,
    cost_per_1k_tokens: float = 0.0,
) -> dict[str, Any]:
    if max_cost_usd < 0 or cost_per_1k_tokens < 0:
        raise ValueError("Generation cost controls must be non-negative.")
    by_chunk = {item.chunk_id: item for item in corpus}
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "raw.jsonl"
    parameters = dict(benchmark_parameters or {})
    cached_rows: dict[str, dict[str, Any]] = {}
    if resume and raw_path.is_file():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                row["refused"] = _is_refusal(row)
                if row.get("cache_key"):
                    cached_rows[str(row["cache_key"])] = row
    shared_cache = _read_cache(response_cache_path) if use_response_cache else {}
    rows: list[dict[str, Any]] = []
    estimated_cost_usd = 0.0
    skipped_cost_limit = 0
    response_cache_hits = 0
    for example in examples:
        retrieval = _retrieval(
            example,
            by_chunk,
            (retrieval_rows or {}).get(example.id),
        )
        cache_key = _response_cache_key(
            model_id=model_id,
            prompt_version=prompt_version,
            retrieval_system=retrieval_system,
            example=example,
            retrieval=retrieval,
            parameters=parameters,
        )
        cached = cached_rows.get(cache_key) or shared_cache.get(cache_key)
        if cached is not None:
            cached = dict(cached)
            cached["response_cache_hit"] = cache_key in shared_cache
            response_cache_hits += int(cached["response_cache_hit"])
            rows.append(cached)
            estimated_cost_usd += (
                (
                    float(cached.get("prompt_token_estimate", 0))
                    + float(cached.get("token_count_estimate", 0))
                )
                * cost_per_1k_tokens
                / 1000
            )
            continue
        prompt_token_estimate = max(
            1,
            round(
                (
                    len(example.question)
                    + sum(len(context.text) for context in retrieval.contexts)
                )
                / 4
            ),
        )
        if (
            max_cost_usd > 0
            and cost_per_1k_tokens > 0
            and estimated_cost_usd
            + prompt_token_estimate * cost_per_1k_tokens / 1000
            > max_cost_usd
        ):
            skipped_cost_limit += 1
            continue
        generator = EvidenceBoundGenerator(
            model,
            retriever=_StaticRetriever(retrieval),
            prompt_version=prompt_version,
            alignment_service=alignment_service,
            context_packer=context_packer,
            sufficiency_policy=sufficiency_policy,
            total_deadline_seconds=total_deadline_seconds,
        )
        started = time.perf_counter()
        events: list[dict[str, str]] = []
        first_event_latency_ms: float | None = None
        first_token_latency_ms: float | None = None
        async for event in generator.chat_stream(
            example.question,
            RetrievalScope(tenant_id="eval", knowledge_base_id="qa_v2"),
        ):
            if first_event_latency_ms is None:
                first_event_latency_ms = (time.perf_counter() - started) * 1000
            if event["event"] == "token" and first_token_latency_ms is None:
                first_token_latency_ms = (time.perf_counter() - started) * 1000
            events.append(event)
        latency_ms = (time.perf_counter() - started) * 1000
        final = json.loads(events[-1]["data"])["answer"]
        text = str(final["text"])
        predicted = {citation["citation_id"] for citation in final["citations"]}
        expected = set(example.expected_citation_ids)
        reference_terms = set(tokenize(example.answer))
        answer_terms = set(tokenize(CITATION_PATTERN.sub("", text)))
        overlap = len(reference_terms & answer_terms)
        answer_precision = overlap / len(answer_terms) if answer_terms else 0.0
        answer_recall = overlap / len(reference_terms) if reference_terms else 0.0
        answer_correctness = (
            2 * answer_precision * answer_recall / (answer_precision + answer_recall)
            if answer_precision + answer_recall
            else 0.0
        )
        retrieved_ids = [
            context.citation.chunk_id for context in retrieval.contexts
        ]
        expected_retrieved = bool(
            set(example.expected_chunk_ids) & set(retrieved_ids)
        )
        if not retrieval.contexts:
            failure_type = "retrieval_no_context"
        elif example.answerable and not expected_retrieved:
            failure_type = "retrieval_expected_evidence_missing"
        elif _is_refusal(final):
            failure_type = "generation_or_validation_refusal"
        elif not predicted.intersection(expected):
            failure_type = "citation_mapping_mismatch"
        else:
            failure_type = "none"
        generated_row = {
                "example_id": example.id,
                "cache_key": cache_key,
                "response_cache_hit": False,
                "category": example.category,
                "answerable": example.answerable,
                "status": final["status"],
                "text": text,
                "claims": final.get("claims", []),
                "missing_evidence": final.get("missing_evidence", []),
                "validator_errors": final.get("validator_errors", []),
                "prompt_version": final.get("prompt_version"),
                "validator_version": final.get("validator_version"),
                "alignment_score": final.get("alignment_score"),
                "alignment": final.get("alignment", []),
                "citation_audit": final.get("citation_audit"),
                "claim_audit": final.get("claim_audit"),
                "sufficiency_score": final.get("sufficiency_score"),
                "sufficiency_reasons": final.get("sufficiency_reasons", []),
                "sufficiency_version": final.get("sufficiency_version"),
                "context_packing_version": final.get("context_packing_version"),
                "context_count_before": final.get("context_count_before"),
                "context_count_after": final.get("context_count_after"),
                "context_chars_before": final.get("context_chars_before"),
                "context_chars_after": final.get("context_chars_after"),
                "context_packing_records": final.get("context_packing_records", []),
                "context_packing_cache_hit": final.get(
                    "context_packing_cache_hit", False
                ),
                "alignment_cache_hit": final.get("alignment_cache_hit", False),
                "predicted_citation_ids": sorted(predicted),
                "expected_citation_ids": sorted(expected),
                "retrieved_chunk_ids": retrieved_ids,
                "citation_precision": (
                    len(predicted & expected) / len(predicted) if predicted else 0.0
                ),
                "citation_recall": (
                    len(predicted & expected) / len(expected) if expected else 1.0
                ),
                "answer_relevance": answer_recall,
                "answer_correctness": answer_correctness,
                "token_count_estimate": max(1, round(len(text) / 4)),
                "prompt_token_estimate": prompt_token_estimate,
                "output_character_count": len(text),
                "stream_event_count": len(events),
                "token_event_count": sum(
                    event["event"] == "token" for event in events
                ),
                "first_event_latency_ms": first_event_latency_ms or latency_ms,
                "first_token_latency_ms": first_token_latency_ms or latency_ms,
                "latency_ms": latency_ms,
                "timings_ms": final.get("timings_ms", {}),
                "refused": _is_refusal(final),
                "failure_type": failure_type,
        }
        rows.append(generated_row)
        _append_cache(response_cache_path, generated_row)
        estimated_cost_usd += (
            (
                generated_row["prompt_token_estimate"]
                + generated_row["token_count_estimate"]
            )
            * cost_per_1k_tokens
            / 1000
        )
        _write_raw(raw_path, rows)
    _write_raw(raw_path, rows)
    answerable = [row for row in rows if row["answerable"]]
    decisions = _decision_metrics(rows)
    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model": {"id": model_id, "device": "remote-or-cpu"},
        "prompt": {
            "version": prompt_version,
            "retrieval_system": retrieval_system,
        },
        "judge": {
            "type": "rule-based-proxy-v2-claim-aware",
            "prompt_version": "rule-based-proxy-v2-claim-aware",
            "model_id": None,
            "sampling": {"temperature": 0.0},
        },
        "dataset": {
            "count": len(rows),
            "requested_count": len(examples),
            "sha256": _sha256(dataset_path) if dataset_path else "fixture",
        },
        "cost": {
            "max_usd": max_cost_usd,
            "estimated_usd": estimated_cost_usd,
            "cost_per_1k_tokens": cost_per_1k_tokens,
            "skipped_cost_limit": skipped_cost_limit,
            "resume": resume,
            "checkpoint": "raw.jsonl",
            "response_cache_enabled": use_response_cache,
            "response_cache_hits": response_cache_hits,
            "response_cache_path": (
                response_cache_path.as_posix() if response_cache_path else None
            ),
        },
        "metrics": {
            "count": len(rows),
            **decisions,
            "citation_precision": sum(row["citation_precision"] for row in answerable)
            / max(len(answerable), 1),
            "citation_recall": sum(row["citation_recall"] for row in answerable)
            / max(len(answerable), 1),
            "faithfulness": sum(
                row["citation_precision"] for row in answerable
            )
            / max(len(answerable), 1),
            "answer_relevance": sum(row["answer_relevance"] for row in answerable)
            / max(len(answerable), 1),
            "answer_correctness": sum(
                row.get("answer_correctness", 0.0) for row in answerable
            )
            / max(len(answerable), 1),
            "latency_p50_ms": sorted(row["latency_ms"] for row in rows)[len(rows) // 2]
            if rows
            else 0.0,
            "latency_p95_ms": percentile(
                [row["latency_ms"] for row in rows], 0.95
            ),
            "latency_p99_ms": percentile(
                [row["latency_ms"] for row in rows], 0.99
            ),
            "first_event_latency_p50_ms": percentile(
                [row["first_event_latency_ms"] for row in rows], 0.50
            ),
            "first_event_latency_p95_ms": percentile(
                [row["first_event_latency_ms"] for row in rows], 0.95
            ),
            "first_token_latency_p50_ms": percentile(
                [row["first_token_latency_ms"] for row in rows], 0.50
            ),
            "first_token_latency_p95_ms": percentile(
                [row["first_token_latency_ms"] for row in rows], 0.95
            ),
            "output_token_count_estimate": sum(
                row["token_count_estimate"] for row in rows
            ),
            "input_token_count_estimate": sum(
                row.get("prompt_token_estimate", 0) for row in rows
            ),
            "streaming_rows": sum(row.get("token_event_count", 0) > 0 for row in rows),
            "failure_types": {
                name: sum(row.get("failure_type", "unknown") == name for row in rows)
                for name in sorted({row.get("failure_type", "unknown") for row in rows})
            },
            "latency_stages_ms": {
                stage: {
                    "p50": percentile(
                        _stage_values(rows, stage),
                        0.50,
                    ),
                    "p95": percentile(
                        _stage_values(rows, stage),
                        0.95,
                    ),
                    "p99": percentile(
                        _stage_values(rows, stage),
                        0.99,
                    ),
                }
                for stage in (
                    "query_preprocess_ms",
                    "retrieval_ms",
                    "rerank_ms",
                    "context_packing_ms",
                    "model_connection_ms",
                    "generation_ms",
                    "structured_parse_ms",
                    "citation_validation_ms",
                    "total_ms",
                )
            },
            "slow_requests": [
                {
                    "example_id": row["example_id"],
                    "latency_ms": row["latency_ms"],
                    "status": row["status"],
                    "failure_type": row.get("failure_type"),
                }
                for row in sorted(
                    rows, key=lambda item: float(item["latency_ms"]), reverse=True
                )[:10]
            ],
        },
        "by_category": _category_metrics(rows),
        "parameters": parameters,
    }
    strict_metrics = calculate_generation_metrics(rows)
    for key in (
        "citation_id_validity",
        "citation_precision_micro",
        "citation_recall_micro",
        "redundant_citation_rate",
        "citation_counts",
        "claim_support_rate",
        "claim_citation_coverage",
        "unsupported_claim_rate",
        "claim_counts",
    ):
        summary["metrics"][key] = strict_metrics[key]
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary
