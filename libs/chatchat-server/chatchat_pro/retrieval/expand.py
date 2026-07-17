"""Multi-query and lightweight HyDE expansion adapters."""

from __future__ import annotations


class RuleBasedQueryExpander:
    async def expand(self, query: str, include_hyde: bool) -> list[str]:
        expanded = [f"{query} 关键事实", f"{query} 操作步骤与条件"]
        if include_hyde:
            expanded.append(f"关于“{query}”的文档答案可能包含前置条件、步骤和结果。")
        return expanded
