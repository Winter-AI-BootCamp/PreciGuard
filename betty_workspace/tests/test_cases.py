"""침수 사례 데이터(data/cases/flood_cases.json)와 Chroma 색인(flood_cases) 테스트. 임베딩은 가짜를 쓴다."""

import json

import chromadb
import pytest

from preciguard import config
from preciguard.ingest import get_collection
from scripts.build_case_index import case_metadata, index_cases, load_cases, parse_args

FIELDS = {"case_id", "situation", "precip_type", "depth_cm", "response", "source"}


class FakeEmbedder:
    """글자 수·특정 단어로 만든 결정적 벡터 (같은 글이면 같은 벡터)."""

    def __init__(self):
        self.calls = []

    def embed(self, texts, **kwargs):
        self.calls.append(list(texts))
        return [[float(len(t)), float(t.count("눈")), float(t.count("물")), 1.0] for t in texts]


def write(tmp_path, data):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


GOOD = {"case_id": "C1", "situation": "하부 차로에 물이 고임", "precip_type": "rain", "depth_cm": 5,
        "response": "배수펌프 점검", "source": "가상 사례(시연용)"}


# ---------------------------------------------------------------------------
# 실제 사례 파일
# ---------------------------------------------------------------------------


def test_real_cases_file():
    cases = load_cases(config.CASES_PATH)
    assert len(cases) == 12
    assert [c["case_id"] for c in cases] == [f"CASE-{i:03d}" for i in range(1, 13)]
    for c in cases:
        assert set(c) == FIELDS, c["case_id"]
        assert c["precip_type"] in {"rain", "snow", "mixed"}
        assert isinstance(c["depth_cm"], (int, float)) and c["depth_cm"] >= 0
        assert c["situation"].strip() and c["response"].strip()
        assert c["source"].startswith("가상 사례(시연용)")  # 실제 사건처럼 보이지 않게
    kinds = [c["precip_type"] for c in cases]
    assert kinds.count("rain") == 9 and kinds.count("snow") == 2 and kinds.count("mixed") == 1


def test_config_paths():
    assert config.CASES_PATH == config.DATA_DIR / "cases" / "flood_cases.json"
    assert config.CASES_COLLECTION == "flood_cases"


# ---------------------------------------------------------------------------
# 사례 파일 검사
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["case_id", "situation", "response", "source"])
def test_load_cases_requires_field(tmp_path, field):
    with pytest.raises(ValueError, match=field):
        load_cases(write(tmp_path, [dict(GOOD, **{field: " "})]))


def test_load_cases_duplicate_and_bad_type(tmp_path):
    with pytest.raises(ValueError, match="중복"):
        load_cases(write(tmp_path, [GOOD, GOOD]))
    with pytest.raises(ValueError, match="precip_type"):
        load_cases(write(tmp_path, [dict(GOOD, precip_type="hail")]))
    with pytest.raises(ValueError, match="목록"):
        load_cases(write(tmp_path, {"cases": [GOOD]}))


def test_optional_fields_may_be_missing(tmp_path):
    case = {k: v for k, v in GOOD.items() if k not in ("precip_type", "depth_cm")}
    assert load_cases(write(tmp_path, [case])) == [case]
    assert case_metadata(case) == {"case_id": "C1", "response": "배수펌프 점검", "source": "가상 사례(시연용)"}


def test_case_metadata():
    assert case_metadata(GOOD) == {"case_id": "C1", "response": "배수펌프 점검", "source": "가상 사례(시연용)",
                                   "precip_type": "rain", "depth_cm": 5.0}


# ---------------------------------------------------------------------------
# Chroma 색인
# ---------------------------------------------------------------------------


@pytest.fixture
def collection(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    return get_collection(tmp_path / "chroma", "flood_cases", client=client)


def test_index_real_cases_into_chroma(collection):
    cases = load_cases(config.CASES_PATH)
    embedder = FakeEmbedder()
    assert index_cases(cases, embedder, collection) == 12
    assert embedder.calls == [[c["situation"] for c in cases]]  # 상황 글만 임베딩
    assert collection.count() == 12

    got = collection.get(ids=["CASE-001"], include=["documents", "metadatas"])
    assert got["documents"] == [cases[0]["situation"]]
    assert got["metadatas"][0] == case_metadata(cases[0])

    # 같은 case_id로 다시 넣으면 덮어쓴다
    index_cases([dict(cases[0], response="바뀐 대응")], FakeEmbedder(), collection)
    assert collection.count() == 12
    assert collection.get(ids=["CASE-001"])["metadatas"][0]["response"] == "바뀐 대응"


def test_query_with_precip_filter(collection):
    cases = load_cases(config.CASES_PATH)
    index_cases(cases, FakeEmbedder(), collection)
    snow = cases[8]  # CASE-009
    result = collection.query(query_embeddings=FakeEmbedder().embed([snow["situation"]]), n_results=3,
                              where={"precip_type": "snow"}, include=["metadatas", "distances"])
    ids = result["ids"][0]
    assert ids[0] == "CASE-009" and set(ids) == {"CASE-009", "CASE-010"}  # 눈 사례만
    assert all(m["source"].startswith("가상 사례") for m in result["metadatas"][0])


def test_index_cases_vector_count_mismatch(collection):
    class Short:
        def embed(self, texts, **kwargs):
            return [[1.0, 0.0, 0.0, 0.0]]

    with pytest.raises(RuntimeError, match="불일치"):
        index_cases([GOOD, dict(GOOD, case_id="C2")], Short(), collection)
    assert index_cases([], FakeEmbedder(), collection) == 0


def test_parse_args_defaults():
    args = parse_args([])
    assert args.cases == config.CASES_PATH and args.collection == "flood_cases"
    assert args.chroma_dir == config.CHROMA_DIR and args.reset is False


# ---------------------------------------------------------------------------
# 실제 chroma_db (색인을 만든 경우에만)
# ---------------------------------------------------------------------------


def test_built_index_matches_cases_file():
    if not (config.CHROMA_DIR / "chroma.sqlite3").is_file():
        pytest.skip("chroma_db가 없습니다 (uv run python -m scripts.build_case_index)")
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    names = [c.name if hasattr(c, "name") else c for c in client.list_collections()]
    if config.CASES_COLLECTION not in names:
        pytest.skip("flood_cases 컬렉션이 없습니다 (uv run python -m scripts.build_case_index)")
    col = client.get_collection(config.CASES_COLLECTION)
    cases = {c["case_id"]: c for c in load_cases(config.CASES_PATH)}
    got = col.get(include=["documents", "metadatas"])
    assert set(got["ids"]) == set(cases)
    for case_id, doc, meta in zip(got["ids"], got["documents"], got["metadatas"]):
        assert doc == cases[case_id]["situation"]
        assert meta == case_metadata(cases[case_id])
