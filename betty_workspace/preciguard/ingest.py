"""문서 검색: Chroma 컬렉션 flood_knowledge (실제 사례 + 규정·지침, 색인은 scripts/build_case_index.py).

- get_collection(): 코사인 거리 컬렉션 열기
- Retriever.search_knowledge(): 상황 문장을 한 번 임베딩(로컬 모델)해서 사례(kind=case) top_k와
                    규정·지침(kind=rule) rule_top_k를 따로 찾는다. 유사도 = 1 - 코사인 거리
- Retriever.search_many(): 한 종류(kind) 또는 전체에서 top-k
  둘 다 강수형태가 맞는 문서를 먼저 찾고, 모자라면 나머지 문서로 채운다
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import chromadb

from .config import CHROMA_DIR, KIND_CASE, KIND_RULE, KNOWLEDGE_COLLECTION

# 예전 RNGD 임베딩(Qwen3-Embedding) 형식: 질의에만 Instruct 접두어. 로컬 모델(ko-sbert)은 접두어 없이
# 문장 그대로 비교하므로 주석 처리했다 (API 임베딩으로 되돌릴 때 format_query와 함께 푼다).
# QUERY_TASK = "지하차도 침수 상황 설명이 주어지면, 비슷한 과거 침수 사례의 상황 설명을 검색하라"

# 현재 강수형태 → 먼저 찾을 사례의 강수형태. 없으면(진눈깨비·맑음) 전체에서 찾는다.
PREFERRED_PRECIP = {
    "rain": ("rain", "mixed"),
    "snow": ("snow", "mixed"),
}


class Embedder(Protocol):
    def embed(self, texts: Sequence[str], *, trace_name: str = ...) -> list[list[float]]: ...


@dataclass(frozen=True)
class RetrievedDoc:
    id: str
    content: str  # 임베딩한 문장 (사례: 상황, 규정: 내용)
    metadata: dict[str, Any]  # doc_id, kind, precip_type, source + 사례 response / 규정 scope
    similarity: float


def preferred_precip(precip_type: str | None) -> tuple[str, ...] | None:
    return PREFERRED_PRECIP.get(precip_type or "")


# ---------------------------------------------------------------------------
# Chroma
# ---------------------------------------------------------------------------


def get_collection(
    chroma_dir: Path = CHROMA_DIR,
    name: str = KNOWLEDGE_COLLECTION,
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


# def format_query(question: str, task: str = QUERY_TASK) -> str:
#     """Qwen3-Embedding 질의 형식."""
#     return f"Instruct: {task}\nQuery: {question}"


class Retriever:
    def __init__(self, embedder: Embedder, collection: Any, top_k: int = 3) -> None:
        self.embedder = embedder
        self.collection = collection
        self.top_k = top_k

    def search_knowledge(
        self, query: str, precip_type: str | None = None, case_k: int | None = None, rule_k: int = 2
    ) -> tuple[list[RetrievedDoc], list[RetrievedDoc]]:
        """상황 문장 하나로 (사례 top case_k, 규정·지침 top rule_k). 임베딩은 한 번만 한다."""
        if not query:
            return [], []
        vectors = self.embedder.embed([query], trace_name="embed-case-query")  # 문서와 같은 형식 (접두어 없음)
        cases = self._search(vectors, case_k or self.top_k, precip_type, KIND_CASE)
        rules = self._search(vectors, rule_k, precip_type, KIND_RULE) if rule_k > 0 else []
        return cases, rules

    def search_many(
        self, queries: Sequence[str], top_k: int | None = None, precip_type: str | None = None,
        kind: str | None = None,
    ) -> list[RetrievedDoc]:
        """질의 여러 개를 한 번에 임베딩해 각각 검색하고 합친다 (같은 문서는 가장 높은 유사도 하나).

        kind(case|rule)를 주면 그 종류에서만 찾는다.
        """
        queries = [q for q in queries if q]
        if not queries:
            return []
        vectors = self.embedder.embed(queries, trace_name="embed-case-query")
        return self._search(vectors, top_k or self.top_k, precip_type, kind)

    def _search(self, vectors: list[list[float]], k: int, precip_type: str | None,
                kind: str | None) -> list[RetrievedDoc]:
        """precip_type이 비·눈이면 강수형태가 맞는 문서(PREFERRED_PRECIP)를 먼저 고르고,
        k건이 안 되면 같은 종류의 나머지 문서 중 유사도가 높은 것으로 채운다."""
        base = [{"kind": kind}] if kind else []
        prefer = preferred_precip(precip_type)
        if prefer is None:
            return self._query(vectors, k, where=_where(base))[:k]
        first = self._query(vectors, k, where=_where(base + [{"precip_type": {"$in": list(prefer)}}]))[:k]
        if len(first) >= k:
            return first
        taken = {d.id for d in first}
        rest = [d for d in self._query(vectors, k + len(first), where=_where(base)) if d.id not in taken]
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


def _where(conditions: list[dict]) -> dict | None:
    """Chroma where: 조건 0개 → None, 1개 → 그대로, 여러 개 → $and."""
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}
