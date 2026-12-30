"""metrics.py 테스트."""

import numpy as np
import pytest

from preciguard.metrics import RunRecord, RunResult, aggregate, percentile, record_from_run, summarize


@pytest.mark.parametrize(
    "values",
    [[1.0], [3.0, 1.0], [1, 2, 3, 4, 5], [0.9, 13.7, 6.3, 5.1, 7.7, 8.2, 4.4], list(range(100))],
)
@pytest.mark.parametrize("q", [0, 50, 95, 100])
def test_percentile_matches_numpy(values, q):
    assert percentile(values, q) == pytest.approx(float(np.percentile(values, q)))


def test_percentile_empty_and_none():
    assert percentile([], 95) is None
    assert percentile([None, float("nan")], 95) is None
    assert percentile([None, 2.0], 50) == 2.0


def test_percentile_range():
    with pytest.raises(ValueError):
        percentile([1.0], 101)


def test_summarize():
    s = summarize([1.0, 2.0, 3.0, None])
    assert s.count == 3
    assert s.mean == pytest.approx(2.0)
    assert s.p50 == pytest.approx(2.0)
    assert s.p95 == pytest.approx(2.9)
    assert (s.min, s.max) == (1.0, 3.0)
    assert summarize([]).to_dict() == {
        "count": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None,
    }


# ---------------------------------------------------------------------------
# record_from_run
# ---------------------------------------------------------------------------


def make_state(**kw):
    s = {
        "final_answer": "[비슷한 과거 사례]\n① CASE-001 …\n\n[추천 조치]\n추천",
        "no_evidence": False,
        "route": ["retrieve", "generate", "finalize"],
        "top_similarity": 0.86,
        "timings": [
            {"node": "retrieve", "seconds": 0.3},
            {"node": "generate", "seconds": 9.0},
            {"node": "finalize", "seconds": 0.001},
        ],
        "llm_calls": [
            {"node": "generate", "total_time": 9.0, "ttft_reasoning": 0.2, "ttft_content": 4.0,
             "tokens_per_second": 64.0, "completion_tokens": 300, "reasoning_tokens": 250, "finish_reason": "stop"},
        ],
        "error": None,
    }
    s.update(kw)
    return s


def test_record_from_run():
    r = record_from_run(RunResult(make_state(), 10.9), "Q2", 3)
    assert (r.scenario_id, r.repeat, r.ok) == ("Q2", 3, True)
    assert r.total_time == 10.9
    assert r.node_seconds == pytest.approx({"retrieve": 0.3, "generate": 9.0, "finalize": 0.001})
    assert r.llm_call_count == 1
    assert r.gen_ttft_content == 4.0
    assert r.gen_tokens_per_second == 64.0
    assert r.gen_reasoning_tokens == 250
    for removed in ("citations", "retry_count", "grade_reason"):
        assert removed not in r.to_dict()


def test_record_diagnostics():
    from preciguard.ingest import RetrievedDoc

    docs = [
        RetrievedDoc(id="CASE-005", content="상황", metadata={"case_id": "CASE-005"}, similarity=0.74),
        RetrievedDoc(id="b", content="상황", metadata={}, similarity=0.70),  # case_id가 없으면 id
    ]
    state = make_state(search_query="하천 범람 우려", documents=docs, answer="추천 원문", reasoning="생각 내용")
    d = record_from_run(RunResult(state, 2.0), "S4", 1).to_dict()
    assert d["search_query"] == "하천 범람 우려"
    assert d["retrieved"] == [{"사례": "CASE-005", "유사도": 0.74}, {"사례": "b", "유사도": 0.70}]
    assert d["raw_answer"] == "추천 원문"
    assert "생각 내용" not in str(d)  # reasoning은 기록하지 않는다


def test_record_diagnostics_defaults():
    r = record_from_run(RunResult(make_state(), 1.0), "Q1", 1)
    assert (r.search_query, r.retrieved, r.raw_answer) == (None, [], "")


def test_record_without_generate():
    state = make_state(route=["retrieve", "guide_fallback"], llm_calls=[],
                       timings=[], no_evidence=True)
    r = record_from_run(RunResult(state, 0.9), "Q3", 1)
    assert r.gen_ttft_content is None and r.gen_total_time is None
    assert r.no_evidence is True


def test_record_error():
    r = record_from_run(RunResult(make_state(error="generate: TimeoutError"), 60.0), "Q1", 1)
    assert r.ok is False and "Timeout" in r.error


def test_record_rag_error_counts_as_failure():
    """날씨 그래프는 검색·생성 오류를 rag_error에 남긴다 (error는 관측 실패 전용)."""
    run = RunResult(make_state(rag_error="retrieve: RuntimeError"), 1.0)
    assert run.ok is False
    r = record_from_run(run, "S1", 1)
    assert r.ok is False and r.error == "retrieve: RuntimeError"


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------


def rec(qid, t, ok=True, ttft=None, tps=None, nodes=None, calls=2):
    return RunRecord(
        scenario_id=qid, repeat=1, ok=ok, total_time=t,
        gen_ttft_content=ttft, gen_tokens_per_second=tps,
        node_seconds=nodes or {}, llm_call_count=calls,
    )


def test_aggregate_basic():
    records = [
        rec("Q1", 6.0, ttft=4.0, tps=60.0, nodes={"generate": 5.0, "retrieve": 1.0}),
        rec("Q1", 7.0, ttft=5.0, tps=62.0, nodes={"generate": 6.0, "retrieve": 1.0}),
        rec("Q2", 14.0, ttft=11.0, tps=64.0, nodes={"generate": 13.0, "retrieve": 1.0}),
        rec("Q3", 1.0, nodes={"retrieve": 1.0}, calls=1),
    ]
    a = aggregate(records)
    assert (a["runs"], a["successes"], a["failures"]) == (4, 4, 0)
    assert a["success_rate"] == 1.0
    assert a["total_time"]["p95"] == pytest.approx(float(np.percentile([6, 7, 14, 1], 95)))
    assert a["p95_met"] is False
    assert a["gen_ttft_content"]["count"] == 3
    assert a["gen_tokens_per_second"]["mean"] == pytest.approx(62.0)
    assert list(a["node_mean_seconds"]) == ["generate", "retrieve"]
    assert a["node_mean_seconds"]["generate"] == pytest.approx(24.0 / 4)
    assert a["per_scenario"]["Q1"]["runs"] == 2
    assert a["per_scenario"]["Q2"]["total_time"]["p95"] == 14.0
    assert "retries_per_run" not in a


def test_aggregate_failures_excluded_from_time():
    records = [rec("Q1", 5.0), rec("Q1", 60.0, ok=False), rec("Q2", 6.0)]
    a = aggregate(records)
    assert a["failures"] == 1
    assert a["success_rate"] == pytest.approx(2 / 3)
    assert a["total_time"]["max"] == 6.0
    assert a["per_scenario"]["Q1"]["failures"] == 1
    assert a["p95_met"] is False  # 실패가 있으면 목표 미달


def test_aggregate_p95_met():
    a = aggregate([rec("Q1", 5.0), rec("Q2", 6.0)])
    assert a["p95_met"] is True


def test_aggregate_empty():
    a = aggregate([])
    assert a["runs"] == 0 and a["success_rate"] is None and a["p95_met"] is False
