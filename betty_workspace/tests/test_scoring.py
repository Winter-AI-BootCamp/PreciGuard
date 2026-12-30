"""scoring.py 테스트 (사례 기반 조치 추천 채점)."""

import json

import pytest

from preciguard import config
from preciguard.cases import compose_final_answer
from preciguard.ingest import RetrievedDoc
from preciguard.metrics import RunRecord
from preciguard.nodes import RECOMMEND_ERROR_MESSAGE
from preciguard.scoring import (
    Scenario,
    answer_format_ok,
    load_scenarios,
    missing_keywords,
    pass_count,
    retrieved_cases,
    score_run,
    score_scenario,
    summarize_quality,
)
from scripts.build_case_index import load_cases

S1 = Scenario(id="S1", 상황={}, 설명="하부 차로 전체 잠김", 기대사례=["CASE-001"],
              정답핵심어=[["진입차단", "진입을차단"], "우회"])
S8 = Scenario(id="S8", 상황={}, 설명="차단 설비 고장", 기대사례=["CASE-008"], 정답핵심어=["인력"])

RECOMMEND = "지금 상황에서는 다음과 같이 대응하기를 추천합니다.\n[통제 여부]\n- 진입 차단설비 작동 (CASE-001)\n[즉시 조치]\n- 200m 전방 우회 안내 (CASE-001)"


def doc(case_id, sim=0.8):
    return RetrievedDoc(id=case_id, content=f"{case_id} 상황",
                        metadata={"case_id": case_id, "precip_type": "rain", "depth_cm": 5.0,
                                  "response": f"{case_id} 대응", "source": "가상"}, similarity=sim)


def record(sid="S1", cases=("CASE-001", "CASE-004", "CASE-003"), recommendation=RECOMMEND, final=None,
           no_evidence=False, ok=True, error=None, repeat=1):
    docs = [doc(c) for c in cases]
    return RunRecord(
        scenario_id=sid, repeat=repeat, ok=ok, total_time=5.0,
        final_answer=compose_final_answer(docs, recommendation) if final is None else final,
        no_evidence=no_evidence, error=error,
        retrieved=[{"사례": c, "유사도": 0.8} for c in cases],
    )


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------


def test_real_scenarios_load():
    """시험 시나리오 파일 형식 검사 + 기대사례가 사례 파일에 있는지."""
    scenarios = load_scenarios(config.SCENARIOS_PATH)
    case_ids = {c["case_id"] for c in load_cases(config.CASES_PATH)}
    assert len(scenarios) == 12
    for sc in scenarios:
        assert sc.상황.get("precip_type") in ("rain", "snow", "mixed")
        assert sc.상황.get("video_status") in ("confirmed", "not_confirmed", "error", "skipped")
        if sc.상황.get("video_confirmed"):
            assert sc.상황.get("scene_report"), f"{sc.id}: 침수 확인이면 상황 보고가 있어야 한다"
        assert sc.기대사례 and set(sc.기대사례) <= case_ids, sc.id
        assert sc.정답핵심어, sc.id


def write_scenarios(tmp_path, items):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"scenarios": items}, ensure_ascii=False), encoding="utf-8")
    return path


def test_load_scenarios_duplicate(tmp_path):
    item = {"id": "A", "상황": {}, "기대사례": ["CASE-001"]}
    with pytest.raises(ValueError, match="중복"):
        load_scenarios(write_scenarios(tmp_path, [item, item]))


def test_load_scenarios_rejects_unknown_state_field(tmp_path):
    item = {"id": "A", "상황": {"rain_mm": 40}, "기대사례": ["CASE-001"]}
    with pytest.raises(ValueError, match="rain_mm"):
        load_scenarios(write_scenarios(tmp_path, [item]))


def test_load_scenarios_requires_expected_cases(tmp_path):
    item = {"id": "A", "상황": {"precip_type": "rain"}, "기대사례": []}
    with pytest.raises(ValueError, match="기대사례"):
        load_scenarios(write_scenarios(tmp_path, [item]))


def test_pass_count():
    assert (pass_count(20), pass_count(12), pass_count(10), pass_count(0)) == (18, 11, 9, 0)


# ---------------------------------------------------------------------------
# 도우미
# ---------------------------------------------------------------------------


def test_missing_keywords_spacing_and_synonyms():
    assert missing_keywords("진입 차단 설비 작동", [["진입차단", "진입을차단"], "우회"]) == ["우회"]
    assert missing_keywords("아무것도", [["a", "b"]]) == ["a/b"]


def test_retrieved_cases_and_format():
    r = record()
    assert retrieved_cases(r) == ["CASE-001", "CASE-004", "CASE-003"]
    assert answer_format_ok(r.final_answer, retrieved_cases(r)) is True
    assert answer_format_ok(r.final_answer, ["CASE-999"]) is False  # 검색 사례가 표시되지 않음
    assert answer_format_ok("[추천 조치]\n추천", ["CASE-001"]) is False  # 사례 블록 없음
    assert answer_format_ok(record(recommendation=RECOMMEND_ERROR_MESSAGE).final_answer, ["CASE-001"]) is False
    assert answer_format_ok(r.final_answer, []) is False


# ---------------------------------------------------------------------------
# 실행 1회 채점
# ---------------------------------------------------------------------------


def test_correct_run():
    s = score_run(S1, record())
    assert s.correct and s.retrieval_hit and s.format_ok and s.reason == ""
    assert s.retrieved == ["CASE-001", "CASE-004", "CASE-003"]


def test_expected_case_not_retrieved():
    s = score_run(S1, record(cases=("CASE-002", "CASE-004", "CASE-003")))
    assert not s.correct and not s.retrieval_hit
    assert s.missing_cases == ["CASE-001"] and "기대 사례 없음: CASE-001" in s.reason


def test_missing_keyword():
    s = score_run(S1, record(recommendation="지금 상황에서는…\n- 진입차단설비 작동 (CASE-001)"))
    assert not s.correct and s.retrieval_hit and s.missing_keywords == ["우회"]


def test_keyword_only_in_case_block_does_not_count():
    # 사례 블록(대응 문장)에 있는 말은 추천에 쓰지 않았으면 인정하지 않는다
    s = score_run(S8, record("S8", cases=("CASE-008",), recommendation="- 통제 (CASE-008)",
                             final=compose_final_answer([doc("CASE-008")], "- 통제 (CASE-008)").replace(
                                 "CASE-008 대응", "통제 인력 배치")))
    assert s.missing_keywords == ["인력"] and not s.correct


def test_generation_failure_is_wrong():
    r = record(recommendation=RECOMMEND_ERROR_MESSAGE)
    r.recommend_error = "빈 답변"
    s = score_run(S1, r)
    assert not s.correct and s.retrieval_hit and s.format_ok is False
    assert "답변 형식 이상 (빈 답변)" in s.reason


def test_no_cases_and_error_runs():
    s = score_run(S1, record(cases=(), final="비슷한 과거 사례를 찾지 못해…", no_evidence=True))
    assert not s.correct and s.reason == "비슷한 사례를 찾지 못함" and s.format_ok is None
    e = score_run(S1, record(ok=False, error="retrieve: RuntimeError"))
    assert not e.correct and e.reason.startswith("오류:") and e.format_ok is None


# ---------------------------------------------------------------------------
# 시나리오 채점·요약
# ---------------------------------------------------------------------------


def test_score_scenario_uses_first_repeat_and_consistency():
    sc = score_scenario(S1, [
        record(repeat=2, cases=("CASE-002", "CASE-004", "CASE-003")),
        record(repeat=1),
    ])
    assert sc.correct and sc.retrieval_hit and sc.format_ok
    assert sc.correct_runs == 1 and sc.total_runs == 2 and not sc.consistent
    assert sc.first_answer.startswith("[비슷한 과거 사례]")


def test_score_scenario_consistent_and_empty():
    assert score_scenario(S1, [record(repeat=1), record(repeat=2)]).consistent
    with pytest.raises(ValueError, match="실행 기록"):
        score_scenario(S1, [record("S8")])


def test_summarize_quality():
    good = score_scenario(S1, [record()])
    miss = score_scenario(S1, [record(cases=("CASE-002",))])
    err = score_scenario(S8, [record("S8", ok=False, error="x")])
    q = summarize_quality([good, miss, err])
    assert q["scenarios"] == 3 and q["correct"] == 1 and q["pass_count"] == 3 and not q["G1_pass"]
    assert q["retrieval_hits"] == 1 and not q["G2_pass"]
    assert q["format_checked"] == 2 and q["format_ok"] == 2 and q["G3_pass"]
    assert q["wrong"] == ["S1", "S8"] and q["inconsistent"] == []
    assert summarize_quality([good] * 10)["G1_pass"] is True
    assert summarize_quality([err])["G3_pass"] is False  # 형식을 볼 답변이 하나도 없으면 미달
