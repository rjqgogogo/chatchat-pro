"""Remote BGE-compatible reranking adapter."""

from __future__ import annotations

import httpx


class APIReranker:
    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        api_key: str = "",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.client = client

    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        client = self.client or httpx.AsyncClient(timeout=30)
        close_client = self.client is None
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            response = await client.post(
                f"{self.endpoint}/rerank",
                headers=headers,
                json={"model": self.model, "query": query, "documents": passages},
            )
            response.raise_for_status()
            payload = response.json()
        finally:
            if close_client:
                await client.aclose()
        if "results" in payload:
            by_index = {
                int(result["index"]): float(result["relevance_score"])
                for result in payload["results"]
            }
            return [by_index.get(index, 0.0) for index in range(len(passages))]
        return [float(score) for score in payload["scores"]]
