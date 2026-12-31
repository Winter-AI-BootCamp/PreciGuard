"""검색 문서 색인 CLI: data/cases/knowledge.jsonl → 로컬 임베딩 모델(LOCAL_EMBED_MODEL) → Chroma 컬렉션 flood_knowledge.

임베딩 모델을 바꾸면 --reset으로 다시 색인한다 (예전 모델의 벡터와는 비교할 수 없다).

실행: betty_workspace 폴더에서
    uv run python -m scripts.build_case_index            # 색인 (같은 doc_id는 덮어씀)
    uv run python -m scripts.build_case_index --reset    # 컬렉션을 지우고 새로 색인

knowledge.jsonl 한 줄 = 문서 1개:
    doc_id       CASE-001(실제 사례) | 홍수_039·대설_152(규정·지침)
    kind         case | rule
    precip_type  rain | snow | mixed (규정은 홍수=rain, 대설=snow)
    text         임베딩 대상 (사례: 상황, 규정: 내용). 현재 상황 문장과 비교한다
    response     (사례만) 실제로 한 대응
    scope        (규정만) 구분 · 적용 범위 주의
    source       출처 (기관 · 제목 | 자료일 | 대목 | URL | 비고)

저장 형태: id = doc_id, document = text, metadata = doc_id, kind, precip_type, source, response 또는 scope
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import chromadb

from preciguard.clients import LocalEmbeddingClient
from preciguard.config import CHROMA_DIR, KIND_CASE, KIND_RULE, KNOWLEDGE_COLLECTION, KNOWLEDGE_PATH, load_settings
from preciguard.ingest import get_collection

REQUIRED = ("doc_id", "kind", "text", "source")
REQUIRED_BY_KIND = {KIND_CASE: "response", KIND_RULE: "scope"}
PRECIP_TYPES = {"rain", "snow", "mixed"}


def load_knowledge(path: Path) -> list[dict[str, Any]]:
    """knowledge.jsonl을 읽고 필수 항목·종류·강수형태·중복 id를 검사한다."""
    docs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            doc = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{i}번째 줄이 JSON이 아닙니다: {exc.msg}") from None
        kind = doc.get("kind")
        need = REQUIRED + ((REQUIRED_BY_KIND[kind],) if kind in REQUIRED_BY_KIND else ())
        missing = [k for k in need if not str(doc.get(k) or "").strip()]
        if missing:
            raise ValueError(f"{i}번째 줄에 필수 항목이 없습니다: {', '.join(missing)}")
        if kind not in REQUIRED_BY_KIND:
            raise ValueError(f"{doc['doc_id']}: kind는 case|rule 중 하나여야 합니다")
        if doc["doc_id"] in seen:
            raise ValueError(f"doc_id가 중복됩니다: {doc['doc_id']}")
        seen.add(doc["doc_id"])
        if doc.get("precip_type") not in (None, *PRECIP_TYPES):
            raise ValueError(f"{doc['doc_id']}: precip_type은 rain|snow|mixed 중 하나여야 합니다")
        docs.append(doc)
    return docs


def doc_metadata(doc: dict[str, Any]) -> dict[str, Any]:
    """Chroma 메타데이터 (값이 없는 항목은 넣지 않는다: Chroma는 None을 받지 않음)."""
    meta: dict[str, Any] = {"doc_id": doc["doc_id"], "kind": doc["kind"], "source": doc["source"]}
    for key in ("precip_type", "response", "scope"):
        if doc.get(key):
            meta[key] = doc[key]
    if doc.get("depth_cm") is not None:
        meta["depth_cm"] = float(doc["depth_cm"])
    return meta


def index_documents(docs: list[dict[str, Any]], embedder: Any, collection: Any) -> int:
    if not docs:
        return 0
    vectors = embedder.embed([d["text"] for d in docs])
    if len(vectors) != len(docs):
        raise RuntimeError(f"임베딩 개수 불일치: 문서 {len(docs)}개, 벡터 {len(vectors)}개")
    collection.upsert(
        ids=[d["doc_id"] for d in docs],
        embeddings=vectors,
        documents=[d["text"] for d in docs],
        metadatas=[doc_metadata(d) for d in docs],
    )
    return len(docs)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="검색 문서 색인 (knowledge.jsonl → Chroma)")
    p.add_argument("--knowledge", type=Path, default=KNOWLEDGE_PATH, help="검색 문서 JSONL 경로")
    p.add_argument("--chroma-dir", type=Path, default=CHROMA_DIR, help="Chroma 저장 폴더")
    p.add_argument("--collection", default=KNOWLEDGE_COLLECTION, help="컬렉션 이름")
    p.add_argument("--reset", action="store_true", help="컬렉션을 지우고 새로 색인")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        docs = load_knowledge(args.knowledge)
    except (OSError, ValueError) as exc:
        print(f"검색 문서 파일을 읽지 못했습니다: {exc}", file=sys.stderr)
        return 2
    try:
        settings = load_settings()
    except Exception as exc:
        print(f"설정을 불러오지 못했습니다: {type(exc).__name__}", file=sys.stderr)
        return 2

    client = chromadb.PersistentClient(path=str(args.chroma_dir))
    if args.reset:
        existing = [c.name if hasattr(c, "name") else c for c in client.list_collections()]
        if args.collection in existing:
            client.delete_collection(args.collection)
            print(f"기존 컬렉션 '{args.collection}' 삭제")
    collection = get_collection(args.chroma_dir, args.collection, client=client)

    kinds = {k: sum(d["kind"] == k for d in docs) for k in (KIND_CASE, KIND_RULE)}
    print(f"문서: {args.knowledge.name} ({len(docs)}건: 사례 {kinds[KIND_CASE]}, 규정 {kinds[KIND_RULE]}) · "
          f"임베딩 모델: {settings.embed_model} (로컬)")
    t0 = time.perf_counter()
    try:
        stored = index_documents(docs, LocalEmbeddingClient(settings), collection)
    except Exception as exc:  # 주소·키가 섞일 수 있어 종류만
        print(f"색인 실패: {type(exc).__name__}", file=sys.stderr)
        return 1
    sample = collection.get(limit=1, include=["embeddings"])
    dim = len(sample["embeddings"][0]) if len(sample["embeddings"]) else 0
    print(f"저장: {stored}건 (컬렉션 전체 {collection.count()}건), 벡터 차원 {dim}, "
          f"{time.perf_counter() - t0:.2f}s")
    print(f"저장 위치: {args.chroma_dir.name}/ 컬렉션 '{args.collection}'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
