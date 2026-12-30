"""침수 사례 색인 CLI: data/cases/flood_cases.json → RNGD 임베딩 → Chroma 컬렉션 flood_cases.

실행: betty_workspace 폴더에서
    uv run python -m scripts.build_case_index            # 색인 (같은 case_id는 덮어씀)
    uv run python -m scripts.build_case_index --reset    # 컬렉션을 지우고 새로 색인

저장 형태 (사례 1건 = 문서 1개):
    id        case_id
    document  situation (임베딩 대상. 현재 상황과 상황끼리 비교한다)
    metadata  case_id, precip_type, depth_cm, response, source
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import chromadb

from preciguard.clients import EmbeddingClient
from preciguard.config import CASES_COLLECTION, CASES_PATH, CHROMA_DIR, load_settings
from preciguard.ingest import get_collection

REQUIRED = ("case_id", "situation", "response", "source")
PRECIP_TYPES = {"rain", "snow", "mixed"}


def load_cases(path: Path) -> list[dict[str, Any]]:
    """사례 JSON을 읽고 필수 항목·중복 id를 검사한다."""
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list):
        raise ValueError("사례 파일은 목록([...])이어야 합니다")
    seen: set[str] = set()
    for i, case in enumerate(cases, 1):
        missing = [k for k in REQUIRED if not str(case.get(k) or "").strip()]
        if missing:
            raise ValueError(f"{i}번째 사례에 필수 항목이 없습니다: {', '.join(missing)}")
        if case["case_id"] in seen:
            raise ValueError(f"case_id가 중복됩니다: {case['case_id']}")
        seen.add(case["case_id"])
        if case.get("precip_type") not in (None, *PRECIP_TYPES):
            raise ValueError(f"{case['case_id']}: precip_type은 rain|snow|mixed 중 하나여야 합니다")
    return cases


def case_metadata(case: dict[str, Any]) -> dict[str, Any]:
    """Chroma 메타데이터 (값이 없는 항목은 넣지 않는다: Chroma는 None을 받지 않음)."""
    meta: dict[str, Any] = {
        "case_id": case["case_id"],
        "response": case["response"],
        "source": case["source"],
    }
    if case.get("precip_type"):
        meta["precip_type"] = case["precip_type"]
    if case.get("depth_cm") is not None:
        meta["depth_cm"] = float(case["depth_cm"])
    return meta


def index_cases(cases: list[dict[str, Any]], embedder: Any, collection: Any) -> int:
    if not cases:
        return 0
    vectors = embedder.embed([c["situation"] for c in cases])
    if len(vectors) != len(cases):
        raise RuntimeError(f"임베딩 개수 불일치: 사례 {len(cases)}개, 벡터 {len(vectors)}개")
    collection.upsert(
        ids=[c["case_id"] for c in cases],
        embeddings=vectors,
        documents=[c["situation"] for c in cases],
        metadatas=[case_metadata(c) for c in cases],
    )
    return len(cases)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="침수 사례 색인 (flood_cases.json → Chroma)")
    p.add_argument("--cases", type=Path, default=CASES_PATH, help="사례 JSON 경로")
    p.add_argument("--chroma-dir", type=Path, default=CHROMA_DIR, help="Chroma 저장 폴더")
    p.add_argument("--collection", default=CASES_COLLECTION, help="컬렉션 이름")
    p.add_argument("--reset", action="store_true", help="컬렉션을 지우고 새로 색인")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cases = load_cases(args.cases)
    except (OSError, ValueError) as exc:
        print(f"사례 파일을 읽지 못했습니다: {exc}", file=sys.stderr)
        return 2
    try:
        settings = load_settings()
    except Exception as exc:
        print(f"RNGD 설정을 불러오지 못했습니다: {type(exc).__name__}", file=sys.stderr)
        return 2

    client = chromadb.PersistentClient(path=str(args.chroma_dir))
    if args.reset:
        existing = [c.name if hasattr(c, "name") else c for c in client.list_collections()]
        if args.collection in existing:
            client.delete_collection(args.collection)
            print(f"기존 컬렉션 '{args.collection}' 삭제")
    collection = get_collection(args.chroma_dir, args.collection, client=client)

    print(f"사례: {args.cases.name} ({len(cases)}건) · 임베딩 모델: {settings.embed_model}")
    t0 = time.perf_counter()
    try:
        stored = index_cases(cases, EmbeddingClient(settings), collection)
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
