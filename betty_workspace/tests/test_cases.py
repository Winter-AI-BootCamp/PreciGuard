"""검색 문서 데이터(data/cases/knowledge.jsonl)와 Chroma 색인(flood_knowledge) 테스트. 임베딩은 가짜를 쓴다."""

import json

import chromadb
import pytest

from preciguard import config
from preciguard.ingest import Retriever, get_collection
from scripts.build_case_index import doc_metadata, index_documents, load_knowledge, parse_args

CASE_FIELDS = {"doc_id", "kind", "precip_type", "text", "response", "source"}
RULE_FIELDS = {"doc_id", "kind", "precip_type", "text", "scope", "source"}


class FakeEmbedder:
    """글자 수·특정 단어로 만든 결정적 벡터 (같은 글이면 같은 벡터)."""

    def __init__(self):
        self.calls = []

    def embed(self, texts, **kwargs):
        self.calls.append(list(texts))
        return [[float(len(t)), float(t.count("눈")), float(t.count("물")), 1.0] for t in texts]


def write(tmp_path, rows):
    path = tmp_path / "knowledge.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


CASE = {"doc_id": "CASE-001", "kind": "case", "precip_type": "rain", "text": "하부 차로에 물이 고임",
        "response": "배수펌프 점검", "source": "기관 · 제목 | 자료일 2025-07-17 | 대목 | https://a.example | 과거 시행 · 비고"}
RULE = {"doc_id": "홍수_001", "kind": "rule", "precip_type": "rain", "text": "침수심 15cm면 통제한다",
        "scope": "법령·공식 지침 · 상한으로만 쓴다", "source": "국토교통부 · 지침 | 시행일 2026-04-30 | 4.9.3 | https://b.example"}


# ---------------------------------------------------------------------------
# 실제 문서 파일
# ---------------------------------------------------------------------------


def test_real_knowledge_file():
    docs = load_knowledge(config.KNOWLEDGE_PATH)
    cases = [d for d in docs if d["kind"] == "case"]
    rules = [d for d in docs if d["kind"] == "rule"]
    assert len(cases) == 59 and len(rules) == 92
    assert [c["doc_id"] for c in cases] == [f"CASE-{i:03d}" for i in range(1, 60)]
    for c in cases:
        assert set(c) == CASE_FIELDS, c["doc_id"]
        assert c["precip_type"] in {"rain", "snow"}
    for r in rules:
        assert set(r) == RULE_FIELDS, r["doc_id"]
        prefix = r["doc_id"].split("_")[0]
        assert r["precip_type"] == {"홍수": "rain", "대설": "snow"}[prefix]  # 규정 강수형태는 번호 앞부분으로
        assert r["scope"].split(" · ")[0] in {"법령·공식 지침", "지역·기관 운영"}


def test_config_paths():
    assert config.KNOWLEDGE_PATH == config.DATA_DIR / "cases" / "knowledge.jsonl"
    assert config.KNOWLEDGE_COLLECTION == "flood_knowledge"
    assert (config.KIND_CASE, config.KIND_RULE) == ("case", "rule")


# ---------------------------------------------------------------------------
# 문서 파일 검사
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["doc_id", "kind", "text", "source"])
def test_load_requires_field(tmp_path, field):
    with pytest.raises(ValueError, match=field):
        load_knowledge(write(tmp_path, [dict(CASE, **{field: " "})]))


def test_load_requires_kind_specific_field(tmp_path):
    with pytest.raises(ValueError, match="response"):
        load_knowledge(write(tmp_path, [dict(CASE, response="")]))
    with pytest.raises(ValueError, match="scope"):
        load_knowledge(write(tmp_path, [dict(RULE, scope="")]))


def test_load_rejects_bad_values(tmp_path):
    with pytest.raises(ValueError, match="중복"):
        load_knowledge(write(tmp_path, [CASE, CASE]))
    with pytest.raises(ValueError, match="precip_type"):
        load_knowledge(write(tmp_path, [dict(CASE, precip_type="hail")]))
    with pytest.raises(ValueError, match="kind"):
        load_knowledge(write(tmp_path, [dict(CASE, kind="news")]))
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="1번째 줄"):
        load_knowledge(bad)


def test_doc_metadata():
    assert doc_metadata(CASE) == {"doc_id": "CASE-001", "kind": "case", "source": CASE["source"],
                                  "precip_type": "rain", "response": "배수펌프 점검"}
    assert doc_metadata(RULE) == {"doc_id": "홍수_001", "kind": "rule", "source": RULE["source"],
                                  "precip_type": "rain", "scope": RULE["scope"]}


# ---------------------------------------------------------------------------
# Chroma 색인
# ---------------------------------------------------------------------------


@pytest.fixture
def collection(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    return get_collection(tmp_path / "chroma", "flood_knowledge", client=client)


def test_index_real_knowledge_into_chroma(collection):
    docs = load_knowledge(config.KNOWLEDGE_PATH)
    embedder = FakeEmbedder()
    assert index_documents(docs, embedder, collection) == 151
    assert embedder.calls == [[d["text"] for d in docs]]  # 사례 상황·규정 내용만 임베딩
    assert collection.count() == 151

    got = collection.get(ids=["CASE-001", "홍수_039"], include=["documents", "metadatas"])
    by_id = dict(zip(got["ids"], zip(got["documents"], got["metadatas"])))
    for doc in (docs[0], next(d for d in docs if d["doc_id"] == "홍수_039")):
        assert by_id[doc["doc_id"]] == (doc["text"], doc_metadata(doc))

    # 같은 doc_id로 다시 넣으면 덮어쓴다
    index_documents([dict(docs[0], response="바뀐 대응")], FakeEmbedder(), collection)
    assert collection.count() == 151
    assert collection.get(ids=["CASE-001"])["metadatas"][0]["response"] == "바뀐 대응"


def test_search_knowledge_on_real_data(collection):
    docs = load_knowledge(config.KNOWLEDGE_PATH)
    index_documents(docs, FakeEmbedder(), collection)
    cases, rules = Retriever(FakeEmbedder(), collection).search_knowledge(
        "지하차도에 눈이 쌓임", precip_type="snow", case_k=3, rule_k=2)
    assert len(cases) == 3 and len(rules) == 2
    assert all(d.metadata["kind"] == "case" and d.metadata["precip_type"] == "snow" for d in cases)
    assert all(d.metadata["kind"] == "rule" and d.id.startswith("대설_") for d in rules)


def test_index_vector_count_mismatch(collection):
    class Short:
        def embed(self, texts, **kwargs):
            return [[1.0, 0.0, 0.0, 0.0]]

    with pytest.raises(RuntimeError, match="불일치"):
        index_documents([CASE, RULE], Short(), collection)
    assert index_documents([], FakeEmbedder(), collection) == 0


def test_parse_args_defaults():
    args = parse_args([])
    assert args.knowledge == config.KNOWLEDGE_PATH and args.collection == "flood_knowledge"
    assert args.chroma_dir == config.CHROMA_DIR and args.reset is False


# ---------------------------------------------------------------------------
# 실제 chroma_db (색인을 만든 경우에만)
# ---------------------------------------------------------------------------


def test_built_index_matches_knowledge_file():
    if not (config.CHROMA_DIR / "chroma.sqlite3").is_file():
        pytest.skip("chroma_db가 없습니다 (uv run python -m scripts.build_case_index)")
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    names = [c.name if hasattr(c, "name") else c for c in client.list_collections()]
    if config.KNOWLEDGE_COLLECTION not in names:
        pytest.skip("flood_knowledge 컬렉션이 없습니다 (uv run python -m scripts.build_case_index)")
    assert names == [config.KNOWLEDGE_COLLECTION]  # 필요한 컬렉션 하나만 있어야 한다
    col = client.get_collection(config.KNOWLEDGE_COLLECTION)
    docs = {d["doc_id"]: d for d in load_knowledge(config.KNOWLEDGE_PATH)}
    got = col.get(include=["documents", "metadatas", "embeddings"])
    assert set(got["ids"]) == set(docs)
    assert len(got["embeddings"][0]) == 768  # 로컬 모델 jhgan/ko-sbert-multitask
    for doc_id, text, meta in zip(got["ids"], got["documents"], got["metadatas"]):
        assert text == docs[doc_id]["text"]
        assert meta == doc_metadata(docs[doc_id])
