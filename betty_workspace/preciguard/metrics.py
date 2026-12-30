"""NPU 추론 측정값 계산.

- RunResult: 그래프 실행 1회의 최종 State와 전체 시간
- RunRecord: 그래프 실행 1회를 평가용으로 펼친 기록
- percentile / summarize: p50·p95 등 통계 (선형 보간, numpy 기본 방식과 같음)
- aggregate: 실행 기록 여러 개 → 요약 통계

시간은 모두 초 단위이며 네트워크 시간이 포함된 값이다.
시간 통계는 성공한 실행만으로 계산하고, 실패 수는 따로 센다.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Sequence


# ---------------------------------------------------------------------------
# 통계
# ---------------------------------------------------------------------------


def percentile(values: Iterable[float], q: float) -> float | None:
    """q(0~100) 백분위수. 선형 보간. 값이 없으면 None."""
    data = sorted(v for v in values if v is not None and not math.isnan(v))
    if not data:
        return None
    if not 0 <= q <= 100:
        raise ValueError("q는 0~100 사이여야 합니다.")
    pos = (len(data) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return data[lo]
    return data[lo] + (data[hi] - data[lo]) * (pos - lo)


@dataclass
class Stats:
    count: int
    mean: float | None
    p50: float | None
    p95: float | None
    min: float | None
    max: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize(values: Iterable[float | None]) -> Stats:
    data = [v for v in values if v is not None and not math.isnan(v)]
    if not data:
        return Stats(0, None, None, None, None, None)
    return Stats(
        count=len(data),
        mean=sum(data) / len(data),
        p50=percentile(data, 50),
        p95=percentile(data, 95),
        min=min(data),
        max=max(data),
    )


# ---------------------------------------------------------------------------
# 실행 1회 기록
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    state: dict[str, Any]
    total_time: float  # 그래프 전체 시간 (초, 네트워크 포함)

    @property
    def ok(self) -> bool:
        """관측 오류(error)와 사례 검색·추천 생성 오류(rag_error)가 모두 없으면 성공."""
        return not (self.state.get("error") or self.state.get("rag_error"))


@dataclass
class RunRecord:
    scenario_id: str
    repeat: int  # 1부터
    ok: bool
    total_time: float
    final_answer: str = ""
    no_evidence: bool = False
    route: list[str] = field(default_factory=list)
    top_similarity: float | None = None
    error: str | None = None
    node_seconds: dict[str, float] = field(default_factory=dict)  # 노드별 합계
    llm_call_count: int = 0
    # 추천 조치를 만든 generate 호출의 측정값
    gen_total_time: float | None = None
    gen_ttft_reasoning: float | None = None
    gen_ttft_content: float | None = None
    gen_tokens_per_second: float | None = None
    gen_completion_tokens: int | None = None
    gen_reasoning_tokens: int | None = None
    gen_finish_reason: str | None = None
    # 검색 결과 (채점에 쓴다: 기대 사례가 들어왔는지)
    search_query: str | None = None  # 사례 검색 상황 문장
    retrieved: list[dict[str, Any]] = field(default_factory=list)  # [{"사례", "유사도"}] 유사도 순
    raw_answer: str = ""  # finalize 전 추천 조치 원문 (reasoning 제외)
    recommend_error: str = ""  # 추천 조치를 만들지 못한 이유 (성공이면 "")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def record_from_run(run: Any, scenario_id: str, repeat: int) -> RunRecord:
    """RunResult(state, total_time, ok) → RunRecord."""
    s = run.state
    node_seconds: dict[str, float] = defaultdict(float)
    for t in s.get("timings", []):
        node_seconds[t["node"]] += t["seconds"]

    calls = s.get("llm_calls", [])
    gens = [c for c in calls if c.get("node") == "generate"]
    gen = gens[-1] if gens else {}
    return RunRecord(
        scenario_id=scenario_id,
        repeat=repeat,
        ok=run.ok,
        total_time=run.total_time,
        final_answer=s.get("final_answer", "") or "",
        no_evidence=bool(s.get("no_evidence")),
        route=list(s.get("route", [])),
        top_similarity=s.get("top_similarity"),
        error=s.get("error") or s.get("rag_error"),
        node_seconds=dict(node_seconds),
        llm_call_count=len(calls),
        gen_total_time=gen.get("total_time"),
        gen_ttft_reasoning=gen.get("ttft_reasoning"),
        gen_ttft_content=gen.get("ttft_content"),
        gen_tokens_per_second=gen.get("tokens_per_second"),
        gen_completion_tokens=gen.get("completion_tokens"),
        gen_reasoning_tokens=gen.get("reasoning_tokens"),
        gen_finish_reason=gen.get("finish_reason"),
        search_query=s.get("search_query"),
        retrieved=[_retrieved_item(d) for d in s.get("documents") or []],
        raw_answer=s.get("answer", "") or "",
        recommend_error=s.get("recommend_error", "") or "",
    )


def _retrieved_item(doc: Any) -> dict[str, Any]:
    """검색 사례 → {"사례", "유사도"}. RetrievedDoc 또는 dict 모두 받는다."""
    meta = getattr(doc, "metadata", None)
    if meta is None and isinstance(doc, dict):
        meta = doc.get("metadata", doc)
    sim = getattr(doc, "similarity", None)
    if sim is None and isinstance(doc, dict):
        sim = doc.get("similarity")
    doc_id = getattr(doc, "id", None) or (doc.get("id") if isinstance(doc, dict) else None)
    return {"사례": (meta or {}).get("case_id") or doc_id, "유사도": sim}


# ---------------------------------------------------------------------------
# 요약
# ---------------------------------------------------------------------------


P95_TARGET_SECONDS = 10.0


def aggregate(records: Sequence[RunRecord], p95_target: float = P95_TARGET_SECONDS) -> dict[str, Any]:
    """실행 기록 → 요약 통계 dict."""
    ok = [r for r in records if r.ok]
    total = summarize(r.total_time for r in ok)

    per_scenario: dict[str, dict[str, Any]] = {}
    for sid in dict.fromkeys(r.scenario_id for r in records):
        runs = [r for r in records if r.scenario_id == sid]
        ok_runs = [r for r in runs if r.ok]
        stats = summarize(r.total_time for r in ok_runs)
        per_scenario[sid] = {
            "runs": len(runs),
            "failures": len(runs) - len(ok_runs),
            "total_time": stats.to_dict(),
        }

    node_totals: dict[str, list[float]] = defaultdict(list)
    for r in ok:
        for node, sec in r.node_seconds.items():
            node_totals[node].append(sec)
    node_mean = {
        node: sum(v) / len(ok) for node, v in sorted(node_totals.items(), key=lambda kv: -sum(kv[1]))
    }

    return {
        "runs": len(records),
        "successes": len(ok),
        "failures": len(records) - len(ok),
        "success_rate": (len(ok) / len(records)) if records else None,
        "total_time": total.to_dict(),
        "p95_target": p95_target,
        "p95_met": (total.p95 is not None and total.p95 <= p95_target and len(ok) == len(records)),
        "gen_ttft_reasoning": summarize(r.gen_ttft_reasoning for r in ok).to_dict(),
        "gen_ttft_content": summarize(r.gen_ttft_content for r in ok).to_dict(),
        "gen_tokens_per_second": summarize(r.gen_tokens_per_second for r in ok).to_dict(),
        "gen_reasoning_tokens": summarize(r.gen_reasoning_tokens for r in ok).to_dict(),
        "llm_calls_per_run": summarize(r.llm_call_count for r in ok).to_dict(),
        "node_mean_seconds": node_mean,  # 실행 1회당 평균 (전체 합이 큰 순)
        "per_scenario": per_scenario,
    }
