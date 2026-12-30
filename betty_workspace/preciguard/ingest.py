"""침수 사례 검색: Chroma 컬렉션 flood_cases (색인은 scripts/build_case_index.py).

- get_collection(): 코사인 거리 컬렉션 열기
- Retriever:        상황 문장 임베딩(Instruct 접두어) 후 top-k 검색, 유사도 = 1 - 코사인 거리
                    강수형태가 맞는 사례를 먼저 찾고, 모자라면 나머지 사례로 채운다
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import chromadb

from .config import CASES_COLLECTION, CHROMA_DIR

# Qwen3-Embedding 권장 형식: 질의에만 Instruct 접두어, 문서(사례 상황 문장)에는 붙이지 않는다.
QUERY_TASK = "지하차도 침수 상황 설명이 주어지면, 비슷한 과거 침수 사례의 상황 설명을 검색하라"

# 현재 강수형태 → 먼저 찾을 사례의 강수형태. 없으면(진눈깨비·맑음) 전체에서 찾는다.
PREFERRED_PRECIP = {
    "rain": ("rain", "mixed"),
    "snow": ("snow", "mixed"),
}


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class RetrievedDoc:
    id: str
    content: str  # 사례 상황 문장
    metadata: dict[str, Any]  # case_id, precip_type, depth_cm, response, source
    similarity: float


def preferred_precip(precip_type: str | None) -> tuple[str, ...] | None:
    return PREFERRED_PRECIP.get(precip_type or "")


# ---------------------------------------------------------------------------
# Chroma
# ---------------------------------------------------------------------------


def get_collection(
    chroma_dir: Path = CHROMA_DIR,
    name: str = CASES_COLLECTION,
    client: Any | None = None,
):
    """코사인 거리를 쓰는 컬렉션을 연다(없으면 만든다). 임베딩은 직접 넣으므로 embedding_function=None."""
    client = client or chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_or_create_collection(
        name,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )


# ---------------------------------------------------------------------------
# 검색
# ---------------------------------------------------------------------------


def format_query(question: str, task: str = QUERY_TASK) -> str:
    """Qwen3-Embedding 질의 형식."""
    return f"Instruct: {task}\nQuery: {question}"


class Retriever:
    def __init__(self, embedder: Embedder, collection: Any, top_k: int = 3) -> None:
        self.embedder = embedder
        self.collection = collection
        self.top_k = top_k

    def search(self, query: str, top_k: int | None = None, precip_type: str | None = None) -> list[RetrievedDoc]:
        """상황 문장으로 top-k 검색. 유사도가 높은 순서로 돌려준다."""
        return self.search_many([query], top_k=top_k, precip_type=precip_type)

    def search_many(
        self, queries: Sequence[str], top_k: int | None = None, precip_type: str | None = None
    ) -> list[RetrievedDoc]:
        """질의 여러 개를 한 번에 임베딩해 각각 검색하고 합친다 (같은 사례는 가장 높은 유사도 하나).

        precip_type이 비·눈이면 강수형태가 맞는 사례(PREFERRED_PRECIP)를 먼저 고르고,
        k건이 안 되면 나머지 사례 중 유사도가 높은 것으로 채운다.
        """
        k = top_k or self.top_k
        queries = [q for q in queries if q]
        if not queries:
            return []
        vectors = self.embedder.embed([format_query(q) for q in queries], trace_name="embed-case-query")
        prefer = preferred_precip(precip_type)
        if prefer is None:
            return self._query(vectors, k)[:k]
        first = self._query(vectors, k, where={"precip_type": {"$in": list(prefer)}})[:k]
        if len(first) >= k:
            return first
        taken = {d.id for d in first}
        rest = [d for d in self._query(vectors, k + len(first)) if d.id not in taken]
        return first + rest[: k - len(first)]

    def _query(self, vectors: list[list[float]], k: int, where: dict | None = None) -> list[RetrievedDoc]:
        kwargs: dict[str, Any] = {
            "query_embeddings": vectors,
            "n_results": k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where is not None:
            kwargs["where"] = where
        result = self.collection.query(**kwargs)
        best: dict[str, RetrievedDoc] = {}
        for i in range(len(vectors)):
            for doc_id, content, metadata, distance in zip(
                result["ids"][i],
                result["documents"][i],
                result["metadatas"][i],
                result["distances"][i],
            ):
                doc = RetrievedDoc(
                    id=doc_id,
                    content=content,
                    metadata=dict(metadata or {}),
                    similarity=1.0 - float(distance),
                )
                if doc_id not in best or doc.similarity > best[doc_id].similarity:
                    best[doc_id] = doc
        return sorted(best.values(), key=lambda d: d.similarity, reverse=True)
