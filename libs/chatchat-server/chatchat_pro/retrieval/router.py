"""Deterministic local query classifier and retrieval router."""

from __future__ import annotations

import re

from chatchat_pro.domain.retrieval import QueryStrategy, QueryType


class QueryRouter:
    def route(self, query: str) -> QueryStrategy:
        normalized = query.strip()
        if any(
            marker in normalized
            for marker in (
                "多少",
                "哪一年",
                "哪一天",
                "页码",
                "表中",
                "版本号",
                "状态码",
                "日期",
            )
        ):
            return QueryStrategy(
                query_type=QueryType.NUMERIC_TABLE,
                bm25_weight=1.15,
                vector_weight=1.2,
                expand=True,
            )
        if any(marker in normalized for marker in ("分别", "此外", "同时", "以及")):
            return QueryStrategy(
                query_type=QueryType.CROSS_SECTION,
                bm25_weight=0.7,
                vector_weight=1.35,
                expand=True,
            )
        if re.search(r"[\"“”'][^\"“”']+[\"“”']|\b[A-Z]+\d{2,}\b", normalized):
            return QueryStrategy(
                query_type=QueryType.EXACT_KEYWORD,
                bm25_weight=1.5,
                vector_weight=0.35,
            )
        if any(
            marker in normalized
            for marker in ("先", "再", "然后", "比较", "关联", "哪些步骤", "分别")
        ) and any(marker in normalized for marker in ("再", "比较", "关联", "步骤")):
            return QueryStrategy(
                query_type=QueryType.MULTI_HOP,
                bm25_weight=0.8,
                vector_weight=1.2,
                expand=True,
            )
        if any(
            marker in normalized
            for marker in ("理解", "语义", "原理", "为什么", "含义", "相似")
        ):
            return QueryStrategy(
                query_type=QueryType.SEMANTIC,
                bm25_weight=0.45,
                vector_weight=1.4,
                expand=True,
            )
        return QueryStrategy(
            query_type=QueryType.FACTUAL,
            bm25_weight=1.0,
            vector_weight=1.0,
        )
