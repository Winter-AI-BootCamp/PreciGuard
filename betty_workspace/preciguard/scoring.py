"""날씨 경고 시나리오의 사례 기반 조치 추천 자동 채점 (목표 G1~G3).

시나리오: 영상 감시까지 끝난 상황(강수, 영상 수위, 상황 보고 등) → 기대사례(사례 번호)·정답핵심어.
실행 1회 정답 = 오류 없음 + 기대사례가 모두 검색 결과(상위 top_k) 안 + 정답핵심어가 모두 [추천 조치]에 있음
               + 답변 형식 정상([비슷한 과거 사례]에 검색 사례가 모두 표시되고 [추천 조치]가 있음).
기대사례 외의 검색 사례는 정답으로 인정한다(비슷한 사례가 여러 개일 수 있음).
반복 실행은 1회차로 판정하고, 회차 간 정답 여부나 검색 사례가 다르면 consistent=False.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .cases import CASES_HEADING, split_final_answer
from .config import SCENARIOS_PATH
from .metrics import RunRecord
from .nodes import RECOMMEND_ERROR_MESSAGE
from .state import WeatherGraphState

PASS_RATIO = 0.9  # 시나리오의 90% 이상 정답

# 시나리오 '상황'에 쓸 수 있는 State 필드 (오타를 불러오기 단계에서 잡는다)
SITUATION_KEYS = frozenset(WeatherGraphState.__annotations__)


# ---------------------------------------------------------------------------
# 시험 시나리오
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Scenario:
    id: str
    설명: str  # 사람이 읽는 한 줄 요약
    상황: dict  # 그래프 시작 State에 넣을 값 (precip_type, rn1_mm, video_*, scene_report 등)
    기대사례: list[str]  # 검색 결과(상위 top_k)에 들어와야 하는 사례 번호
    정답핵심어: list  # [추천 조치]에 있어야 할 말. 항목: 문자열 또는 동의어 목록
    기대답변: str = ""  # 사람이 읽는 기대 추천 요약 (채점에 쓰지 않음)
    유형: str = ""
    메모: str = ""


def load_scenarios(path: Path = SCENARIOS_PATH) -> list[Scenario]:
    """시나리오 JSON을 읽고 검사한다: id 중복, 상황 필드 이름, 기대사례."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data.get("scenarios") if isinstance(data, dict) else data
    scenarios = []
    for item in items:
        situation = dict(item["상황"])
        unknown = sorted(set(situation) - SITUATION_KEYS)
        if unknown:
            raise ValueError(f"{item['id']}: 상황에 State에 없는 필드가 있습니다: {', '.join(unknown)}")
        sc = Scenario(
            id=item["id"],
            설명=item.get("설명", ""),
            상황=situation,
            기대사례=list(item.get("기대사례", [])),
            정답핵심어=list(item.get("정답핵심어", [])),
            기대답변=item.get("기대답변", ""),
            유형=item.get("유형", ""),
            메모=item.get("메모", ""),
        )
        if not sc.기대사례:
            raise ValueError(f"{sc.id}: 기대사례가 없습니다.")
        scenarios.append(sc)
    ids = [s.id for s in scenarios]
    if len(ids) != len(set(ids)):
        raise ValueError("시나리오 id가 중복됩니다.")
    return scenarios


def pass_count(n: int, ratio: float = PASS_RATIO) -> int:
    """합격에 필요한 수 (n개의 ratio 이상, 올림)."""
    return math.ceil(n * ratio - 1e-9)


# ---------------------------------------------------------------------------
# 채점 도우미
# ---------------------------------------------------------------------------


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def missing_keywords(body: str, keywords: Sequence[Any]) -> list[str]:
    """답변에 없는 정답핵심어 항목 (동의어 목록은 '/'로 이어 표시). 띄어쓰기는 무시."""
    text = _compact(body)
    missing = []
    for item in keywords:
        alts = item if isinstance(item, list) else [item]
        if not any(_compact(a) in text for a in alts):
            missing.append("/".join(alts))
    return missing


def retrieved_cases(record: RunRecord) -> list[str]:
    return [str(d.get("사례")) for d in record.retrieved if d.get("사례")]


def answer_format_ok(final_answer: str, cases: Sequence[str]) -> bool:
    """[비슷한 과거 사례]에 검색 사례가 모두 있고, [추천 조치]가 오류 문장이 아닌 내용인지."""
    case_block, recommendation = split_final_answer(final_answer)
    return (
        bool(cases)
        and case_block.startswith(CASES_HEADING)
        and all(c in case_block for c in cases)
        and bool(recommendation)
        and recommendation != RECOMMEND_ERROR_MESSAGE
    )


# ---------------------------------------------------------------------------
# 채점
# ---------------------------------------------------------------------------


@dataclass
class RunScore:
    correct: bool
    retrieved: list[str] = field(default_factory=list)  # 검색 사례 (유사도 순)
    retrieval_hit: bool = False  # 기대사례가 모두 검색 결과 안
    missing_cases: list[str] = field(default_factory=list)
    missing_keywords: list[str] = field(default_factory=list)
    format_ok: bool | None = None  # 오류·사례 0건이면 None (해당 없음)
    reason: str = ""


def score_run(scenario: Scenario, record: RunRecord) -> RunScore:
    cases = retrieved_cases(record)
    missing_cs = [c for c in scenario.기대사례 if c not in cases]
    hit = not missing_cs

    if record.error or not record.ok:
        return RunScore(False, retrieved=cases, retrieval_hit=hit, missing_cases=missing_cs,
                        reason=f"오류: {record.error}")
    if record.no_evidence:
        return RunScore(False, retrieved=cases, retrieval_hit=False, missing_cases=list(scenario.기대사례),
                        reason="비슷한 사례를 찾지 못함")

    _, recommendation = split_final_answer(record.final_answer)
    missing_kw = missing_keywords(recommendation, scenario.정답핵심어)
    fmt_ok = answer_format_ok(record.final_answer, cases)

    reasons = []
    if missing_cs:
        reasons.append("기대 사례 없음: " + ", ".join(missing_cs))
    if missing_kw:
        reasons.append("핵심어 없음: " + ", ".join(missing_kw))
    if not fmt_ok:
        reasons.append("답변 형식 이상" + (f" ({record.recommend_error})" if record.recommend_error else ""))
    return RunScore(
        correct=hit and not missing_kw and fmt_ok,
        retrieved=cases,
        retrieval_hit=hit,
        missing_cases=missing_cs,
        missing_keywords=missing_kw,
        format_ok=fmt_ok,
        reason="; ".join(reasons),
    )


@dataclass
class ScenarioScore:
    scenario_id: str
    correct: bool  # 1회차 기준
    retrieval_hit: bool  # 1회차 기준
    format_ok: bool | None
    consistent: bool  # 회차 간 정답 여부·검색 사례가 같은지
    correct_runs: int
    total_runs: int
    first: RunScore
    first_answer: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_scenario(scenario: Scenario, records: Sequence[RunRecord]) -> ScenarioScore:
    runs = sorted((r for r in records if r.scenario_id == scenario.id), key=lambda r: r.repeat)
    if not runs:
        raise ValueError(f"{scenario.id}: 실행 기록이 없습니다.")
    scores = [score_run(scenario, r) for r in runs]
    first = scores[0]
    signatures = {(s.correct, tuple(s.retrieved)) for s in scores}
    return ScenarioScore(
        scenario_id=scenario.id,
        correct=first.correct,
        retrieval_hit=first.retrieval_hit,
        format_ok=first.format_ok,
        consistent=len(signatures) == 1,
        correct_runs=sum(s.correct for s in scores),
        total_runs=len(scores),
        first=first,
        first_answer=runs[0].final_answer,
    )


def summarize_quality(scores: Sequence[ScenarioScore], ratio: float = PASS_RATIO) -> dict[str, Any]:
    """G1~G3 판정.

    G1: 정답 수 ≥ pass_count. G2: 검색 적중 수 ≥ pass_count. G3: 형식을 볼 수 있는 답변이 모두 형식 정상.
    """
    needed = pass_count(len(scores), ratio)
    checked = [s for s in scores if s.format_ok is not None]
    correct = sum(s.correct for s in scores)
    hits = sum(s.retrieval_hit for s in scores)
    return {
        "scenarios": len(scores),
        "correct": correct,
        "pass_count": needed,
        "G1_pass": correct >= needed,
        "retrieval_hits": hits,
        "G2_pass": hits >= needed,
        "format_checked": len(checked),
        "format_ok": sum(bool(s.format_ok) for s in checked),
        "G3_pass": bool(checked) and all(s.format_ok for s in checked),
        "inconsistent": [s.scenario_id for s in scores if not s.consistent],
        "wrong": [s.scenario_id for s in scores if not s.correct],
    }
