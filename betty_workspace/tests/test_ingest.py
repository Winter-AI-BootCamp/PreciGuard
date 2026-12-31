"""ingest.py(사례 검색) 테스트. 직접 넣은 벡터 + 임시 폴더 Chroma를 쓰고 RNGD는 호출하지 않는다."""

import chromadb
import pytest

from preciguard import config
import preciguard.ingest as ingest
from preciguard.ingest import (
    Retriever,
    get_collection,
    preferred_precip,
)


class FakeEmbedder:
    """vectors에 지정한 문자열은 그 벡터, 나머지는 [1, 0]."""

    def __init__(self, vectors=None):
        self.vectors = vectors or {}
        self.calls = []

    def embed(self, texts, **kwargs):
        self.calls.append(list(texts))
        return [list(self.vectors.get(t, [1.0, 0.0])) for t in texts]


@pytest.fixture
def collection(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    return get_collection(tmp_path / "chroma", "test_cases", client=client)


def add_cases(collection, cases):
    """cases: [(case_id, precip_type, 벡터)]"""
    collection.upsert(
        ids=[c[0] for c in cases],
        embeddings=[c[2] for c in cases],
        documents=[f"{c[0]} 상황" for c in cases],
        metadatas=[{"case_id": c[0], "precip_type": c[1], "response": f"{c[0]} 대응", "source": "가상"}
                   for c in cases],
    )


def test_defaults():
    assert not hasattr(ingest, "format_query")  # 로컬 모델은 Instruct 접두어 없이 문장 그대로 (주석 처리)
    assert config.KNOWLEDGE_COLLECTION == "flood_knowledge"
    assert not hasattr(config, "GUIDELINE_PATH") and not hasattr(config, "CHROMA_COLLECTION")


def test_preferred_precip():
    assert preferred_precip("rain") == ("rain", "mixed")
    assert preferred_precip("snow") == ("snow", "mixed")
    assert preferred_precip("mixed") is None and preferred_precip("none") is None and preferred_precip(None) is None


def test_collection_uses_cosine_and_reopens(tmp_path):
    col = get_collection(tmp_path / "p")
    assert col.configuration["hnsw"]["space"] == "cosine"
    add_cases(col, [("C1", "rain", [1.0, 0.0])])
    reopened = get_collection(tmp_path / "p", client=chromadb.PersistentClient(path=str(tmp_path / "p")))
    assert reopened.name == "flood_knowledge" and reopened.count() == 1


def test_retriever_similarity_and_order(collection):
    add_cases(collection, [("C1", "rain", [0.0, 1.0]), ("C2", "rain", [1.0, 0.0]), ("C3", "rain", [0.6, 0.8])])
    query = "물이 참"
    embedder = FakeEmbedder({query: [1.0, 0.0]})
    docs = Retriever(embedder, collection, top_k=3).search_many(["물이 참"])
    assert embedder.calls[-1] == [query]  # 질의는 사례 문장과 같이 그대로 임베딩
    assert [d.id for d in docs] == ["C2", "C3", "C1"]
    assert [round(d.similarity, 4) for d in docs] == [1.0, 0.6, 0.0]
    assert docs[0].content == "C2 상황" and docs[0].metadata["response"] == "C2 대응"


def test_default_top_k_is_three(collection):
    add_cases(collection, [(f"C{i}", "rain", [1.0, i / 10]) for i in range(5)])
    assert len(Retriever(FakeEmbedder(), collection).search_many(["q"])) == 3
    assert len(Retriever(FakeEmbedder(), collection).search_many(["q"], top_k=4)) == 4


def test_precip_preference_first_then_fill(collection):
    # 비 사례가 질의와 더 비슷해도 눈 질의면 눈·진눈깨비 사례가 먼저, 모자란 1건은 나머지에서 채운다
    add_cases(collection, [
        ("R1", "rain", [1.0, 0.0]), ("R2", "rain", [0.9, 0.1]),
        ("S1", "snow", [0.5, 0.5]), ("M1", "mixed", [0.1, 0.9]),
    ])
    docs = Retriever(FakeEmbedder(), collection, top_k=3).search_many(["q"], precip_type="snow")
    assert [d.id for d in docs] == ["S1", "M1", "R1"]


def test_precip_preference_enough_matches(collection):
    add_cases(collection, [
        ("S1", "snow", [1.0, 0.0]), ("R1", "rain", [0.9, 0.1]), ("R2", "rain", [0.5, 0.5]),
        ("R3", "rain", [0.1, 0.9]),
    ])
    docs = Retriever(FakeEmbedder(), collection, top_k=3).search_many(["q"], precip_type="rain")
    assert [d.id for d in docs] == ["R1", "R2", "R3"]  # 비 사례가 3건 있으면 눈 사례(S1)는 안 나온다


def test_mixed_searches_all(collection):
    add_cases(collection, [("R1", "rain", [1.0, 0.0]), ("S1", "snow", [0.9, 0.1]), ("M1", "mixed", [0.0, 1.0])])
    docs = Retriever(FakeEmbedder(), collection, top_k=2).search_many(["q"], precip_type="mixed")
    assert [d.id for d in docs] == ["R1", "S1"]


def test_search_many_merges_and_empty(collection):
    add_cases(collection, [("C1", "rain", [1.0, 0.0]), ("C2", "rain", [0.0, 1.0]), ("C3", "rain", [0.7071, 0.7071])])
    q1, q2 = "질의1", "질의2"
    embedder = FakeEmbedder({q1: [1.0, 0.0], q2: [0.0, 1.0]})
    docs = Retriever(embedder, collection, top_k=2).search_many(["질의1", "질의2"])
    assert embedder.calls[-1] == [q1, q2]  # 한 번에 임베딩
    assert {d.id for d in docs} == {"C1", "C2"}
    assert Retriever(FakeEmbedder(), collection).search_many(["", ""]) == []


def add_docs(collection, docs):
    """docs: [(doc_id, kind, precip_type, 벡터)]"""
    collection.upsert(
        ids=[d[0] for d in docs],
        embeddings=[d[3] for d in docs],
        documents=[f"{d[0]} 내용" for d in docs],
        metadatas=[{"doc_id": d[0], "kind": d[1], "precip_type": d[2], "source": "출처"} for d in docs],
    )


def test_search_knowledge_splits_cases_and_rules_with_one_embedding(collection):
    add_docs(collection, [
        ("CASE-1", "case", "rain", [1.0, 0.0]), ("CASE-2", "case", "rain", [0.9, 0.1]),
        ("CASE-3", "case", "rain", [0.5, 0.5]), ("CASE-4", "case", "rain", [0.0, 1.0]),
        ("홍수_1", "rule", "rain", [0.95, 0.05]), ("홍수_2", "rule", "rain", [0.2, 0.8]),
        ("대설_1", "rule", "snow", [1.0, 0.0]), ("홍수_3", "rule", "rain", [0.0, 1.0]),
    ])
    embedder = FakeEmbedder()
    cases, rules = Retriever(embedder, collection).search_knowledge("물이 참", precip_type="rain", case_k=3, rule_k=2)
    assert embedder.calls == [["물이 참"]]  # 한 번만 임베딩
    assert [d.id for d in cases] == ["CASE-1", "CASE-2", "CASE-3"]  # 규정이 더 비슷해도 사례에는 섞이지 않는다
    assert [d.id for d in rules] == ["홍수_1", "홍수_2"]  # 비 → 홍수 규정 먼저 (대설_1은 더 비슷해도 뒤)


def test_search_knowledge_fills_rules_from_other_precip_and_empty_query(collection):
    add_docs(collection, [("CASE-1", "case", "snow", [1.0, 0.0]), ("홍수_1", "rule", "rain", [1.0, 0.0]),
                          ("대설_1", "rule", "snow", [0.0, 1.0])])
    cases, rules = Retriever(FakeEmbedder(), collection).search_knowledge("q", precip_type="snow", case_k=3, rule_k=2)
    assert [d.id for d in cases] == ["CASE-1"]  # 사례가 모자라도 규정으로 채우지 않는다
    assert [d.id for d in rules] == ["대설_1", "홍수_1"]  # 눈 규정 먼저, 모자라면 다른 규정으로
    assert Retriever(FakeEmbedder(), collection).search_knowledge("") == ([], [])
