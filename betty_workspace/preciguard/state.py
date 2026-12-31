"""LangGraph 공유 State.

노드는 State 전체가 아니라 바꾼 필드만 dict로 돌려준다.
route, timings, llm_calls는 reducer(operator.add)로 정의해서 노드가 돌려준 목록이
기존 목록 뒤에 덧붙여진다. 나머지 필드는 마지막 값으로 덮어쓴다.
"""

from __future__ import annotations

import operator
from datetime import datetime
from typing import Annotated, Any, TypedDict

from .ingest import RetrievedDoc


class NodeTiming(TypedDict):
    node: str
    seconds: float


class LLMCall(TypedDict, total=False):
    """LLM 호출 1회의 측정값 (시간 단위: 초, 네트워크 포함)."""

    node: str
    model: str | None  # 호출에 쓴 모델 (노드별 모델)
    reasoning: bool  # reasoning을 켜고 호출했는지
    total_time: float | None
    ttft_reasoning: float | None
    ttft_content: float | None
    tokens_per_second: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    reasoning_tokens: int | None
    finish_reason: str | None


class GraphState(TypedDict, total=False):
    # 사례 검색·생성 입력 (retrieve·generate가 situation.py로 만들어 남긴다)
    question: str  # generate에 넘긴 현재 상황 설명 (상황 보고 포함)
    search_query: str  # 문서 검색에 쓴 문장 (상황 보고의 [침수 상황] + [주변 상황])

    # 문서 검색 (flood_knowledge)
    documents: list[RetrievedDoc]  # 비슷한 실제 사례 (kind=case, 유사도 순, 최대 top_k)
    rules: list[RetrievedDoc]  # 관련 규정·지침 (kind=rule, 유사도 순, 최대 rule_top_k)
    rejected: list[dict[str, Any]]  # 유사도 기준(min_similarity) 미달로 버린 문서 {doc_id, kind, similarity}
    top_similarity: float | None  # 검색된 사례 중 최고 유사도 (버린 것 포함)

    # 추천 조치 생성
    answer: str  # LLM이 쓴 추천 조치 (reasoning 제외)
    reasoning: str  # 시간 측정·디버깅용. 답변·채점에 쓰지 않는다
    finish_reason: str | None

    # 최종
    final_answer: str  # 관리자에게 보여줄 최종 문자열 ([비슷한 과거 사례] + [관련 규정·지침] + [추천 조치])
    no_evidence: bool  # 기준을 넘는 사례·규정이 하나도 없어 출처 없이 생성했는지
    unsourced_items: int  # 추천 조치 중 근거 번호가 맞지 않아 '(출처 없음)'을 붙인 항목 수
    recommend_error: str  # 추천 조치를 만들지 못한 이유 (생성 오류·토큰 한도·빈 답변). 성공이면 ""

    # 기록
    route: Annotated[list[str], operator.add]  # 지나간 노드 순서
    timings: Annotated[list[NodeTiming], operator.add]  # 노드별 시간
    llm_calls: Annotated[list[LLMCall], operator.add]  # LLM 호출별 측정값
    error: str | None


def initial_state(question: str = "") -> dict[str, Any]:
    """RAG 공통 필드의 시작 State (initial_weather_state가 부른다)."""
    return {
        "question": question,
        "search_query": question,
        "documents": [],
        "rules": [],
        "route": [],
        "timings": [],
        "llm_calls": [],
        "error": None,
    }


# ---------------------------------------------------------------------------
# 날씨 감시 그래프 State (RAG State + 날씨 필드)
# ---------------------------------------------------------------------------


class WeatherGraphState(GraphState, total=False):
    checked_at: datetime  # 이번 측정을 시작한 시각 (KST, naive)

    # 초단기실황 관측값
    observed_at: datetime  # 실제로 받은 자료의 기준 시각 (정시)
    pty: int  # 강수형태 코드
    precip_type: str  # "rain" | "snow" | "mixed" | "none"
    rn1_mm: float  # 지난 1시간 강수량 (mm)
    snow_cm: float  # 눈·진눈깨비일 때 rn1_mm × snow_ratio

    # 판정
    kma_level: Any  # 기상청 기준표 판정 (간격 분 | "alert" | None). 사진 판정 실패 시 사용
    judged_by: str  # 최종 판정 근거: "kma"(40mm 이상) | "image"(사진) | "kma_fallback"(사진 실패)
    level: str  # "normal" | "180m" | "120m" | "60m" | "alert"
    interval_min: int | None  # 간격 측정 분. None이면 정시 측정
    next_check_at: datetime

    # 사진 깊이 추정 (NPU)
    image_path: str | None
    depth_cm: float | None
    depth_confidence: str | None  # "높음" | "보통" | "낮음"
    depth_reason: str
    depth_note: str  # 사진 판정을 쓰지 못한 이유 (사진 없음, NPU 오류 등)

    # 경고
    rag_error: str | None  # 사례 검색·추천 생성(RAG) 단계 오류. error(관측 실패 전용)와 분리
    alert: bool
    alert_message: str
    alert_reason: str  # 경고 원인 (예: "기상청 강수량 42mm", "사진 추정 깊이 6cm")
    video_source: str  # 경고 뒤 실시간 감시할 영상 (파일 경로 또는 스트림 주소)

    # 영상 감시 (watch_video)
    video_status: str  # "confirmed" | "not_confirmed" | "error" | "skipped"
    video_confirmed: bool  # 침수 확인 (4cm 이상이 video_alert_sec초 지속)
    video_confirmed_at: float | None  # 처음 확인된 영상 시간(초)
    video_depth_cm: float | None  # 확인 시점(미확인이면 마지막) 중앙값 수위
    video_max_depth_cm: float | None  # 감시 중 가장 높았던 중앙값
    video_rate_cm_per_min: float | None  # 확인 시점 상승 속도
    video_samples: list[dict[str, Any]]  # 판정 기록 (영상 시간·원래 값·중앙값·지연 등)
    video_skipped: int  # NPU가 바빠 건너뛴 프레임 수
    video_note: str  # 미확인·오류 이유

    # 상황 보고 (describe_scene)
    scene_frame: bytes | None  # 처음 확인된 시점 프레임 (JPEG)
    scene_report: str  # [침수 상황] [주변 상황] [주변 구조물] 텍스트
    scene_source: str  # "npu" | "template"
    scene_note: str  # NPU 설명 실패 이유


def initial_weather_state(checked_at: datetime) -> dict[str, Any]:
    """날씨 그래프 실행 시작 State. 검색 문장은 retrieve가 채운다."""
    state = initial_state("")
    state.update(checked_at=checked_at, alert=False, alert_message="", alert_reason="")
    return state
