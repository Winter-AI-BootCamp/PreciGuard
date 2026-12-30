"""날씨 감시 그래프 조립 (기상청 초단기실황 → 판정 → 사진 깊이 추정 → 경고 → 영상 감시 → 상황 보고 → 사례 기반 조치 추천).

시작은 get_weather 하나뿐이다 (사용자 질문은 받지 않는다).

START → get_weather ─(비)──────→ assess_rain ──┐
                    ├(눈)──────→ assess_snow ──┼─(RN1 40mm 이상: 기상청 판정)──────────→ alert ─┐
                    ├(진눈깨비)→ assess_mixed ─┘                                        ▲         │
                    │                          └─(40mm 미만)→ estimate_depth ─(4cm 이상)─┘         │
                    │                                         (사진 → NPU)   └(그 외)→ schedule → END
                    └(맑음/오류)─────────────────────────────────────────────────────→ schedule → END

RAG 노드(rag_nodes)가 없을 때:
alert → watch_video ─(침수 확인: 4cm 이상 3초 지속, 즉시 멈춤)→ describe_scene → END
                    └(영상 끝 / 최대 감시 시간 / 오류 / NPU 없음)──────────────→ END

RAG 노드를 넘기면 영상 침수 확인 여부와 상관없이 비슷한 침수 사례로 조치를 추천한다:
alert → watch_video ─(침수 확인)→ describe_scene ─┐
                    └(그 외)──────────────────────┴→ retrieve ─(사례 있음)→ generate → finalize → END
                                                           └(오류 / 사례 0건)→ guide_fallback → END

retrieve: 상황 보고의 [침수 상황] + [주변 상황](상황 보고가 없으면 측정값 문장)으로 flood_cases에서
  비슷한 사례 top_k(3)건. 강수형태가 맞는 사례를 먼저, 유사도로 거르지 않는다. 검색 문장은 search_query에 남긴다.
generate: 사례 3건의 대응을 참고한 추천 조치 (현재 상황 설명은 코드로 만들어 question에 남긴다).
finalize: [비슷한 과거 사례](코드) + [추천 조치](LLM).
LLM 호출은 generate 한 번뿐이다 (검색 문장·상황 설명은 situation.py가 코드로 만든다).
  generate가 실패해도 finalize로 가서 사례 3건은 보여준다 (추천 자리에 오류 문장).
RAG 단계 오류는 error(관측 실패 전용)가 아니라 rag_error에 남긴다.
평가(scripts/evaluate.py)는 build_guide_graph로 이 부분만 실행한다.

watch_video: 영상(CCTV)을 0.5초 간격·동시 4개로 NPU에 보내 차오르는 높이를 추정한다.
  판정 한 장마다 스트림(custom)으로 진행 상황을 내보낸다: app.stream(..., stream_mode=["custom", "values"])
describe_scene: 처음 확인된 시점 프레임으로 침수 상황·주변 상황·주변 구조물을 텍스트로 받는다.

estimate_depth: 비·진눈깨비는 폭우 사진, 눈은 폭설 사진을 무작위로 골라 쌓인 깊이(cm)를 추정한다.
사진 기준 4cm 이상 경고, 3cm 1시간, 2cm 2시간, 1cm 3시간, 그 미만 정시.
사진 판정을 쓸 수 없으면(사진 없음, NPU 오류, 신뢰도 낮음) 기상청 기준표로 대신 판정한다.

이 모듈은 그래프를 만들기만 한다. 주기 실행(정시·간격 측정 반복)은 monitor.WeatherMonitor
(scripts/weather_monitor.py)가 하고, 경고가 이어지면 측정마다 조치 안내를 다시 만든다.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Iterator, Mapping

from langgraph.graph import END, START, StateGraph

from . import tracing
from .clients import ChatClient, EmbeddingClient
from .config import Settings, WeatherSettings, load_settings, load_weather_settings
from .ingest import Retriever, get_collection
from .nodes import RAGNodes
from .state import WeatherGraphState, initial_weather_state
from .weather import KmaClient
from .weather_nodes import WeatherNodes

# 노드 이름
GET_WEATHER = "get_weather"
ASSESS_RAIN = "assess_rain"
ASSESS_SNOW = "assess_snow"
ASSESS_MIXED = "assess_mixed"
ESTIMATE = "estimate_depth"
SCHEDULE = "schedule"
ALERT = "alert"
WATCH = "watch_video"
DESCRIBE = "describe_scene"
RETRIEVE = "retrieve"
GENERATE = "generate"
FINALIZE = "finalize"
FALLBACK = "guide_fallback"

_ASSESS_BY_TYPE = {"rain": ASSESS_RAIN, "snow": ASSESS_SNOW, "mixed": ASSESS_MIXED}


# ---------------------------------------------------------------------------
# 분기 함수
# ---------------------------------------------------------------------------


def route_after_weather(state: WeatherGraphState) -> str:
    if state.get("error"):
        return SCHEDULE
    return _ASSESS_BY_TYPE.get(state.get("precip_type", "none"), SCHEDULE)


def route_after_assess(state: WeatherGraphState) -> str:
    """기상청 판정(40mm 이상)으로 경고면 바로 alert, 아니면 사진 판정."""
    return ALERT if state.get("alert") else ESTIMATE


def route_after_estimate(state: WeatherGraphState) -> str:
    return ALERT if state.get("alert") else SCHEDULE


def route_after_watch(state: WeatherGraphState) -> str:
    """(RAG 노드 없음) 영상에서 침수가 확인되면 상황 보고, 아니면 끝."""
    return DESCRIBE if state.get("video_confirmed") else END


def route_after_watch_with_rag(state: WeatherGraphState) -> str:
    """(RAG 노드 있음) 침수 확인 → 상황 보고, 아니면 상황 보고 없이 바로 사례 검색(측정값 문장)."""
    return DESCRIBE if state.get("video_confirmed") else RETRIEVE


# -- 사례 기반 조치 추천 (RAG 노드가 있을 때) -------------------------------------------


def isolate_rag_error(fn: Callable) -> Callable:
    """RAG 노드가 남긴 error를 rag_error로 옮긴다 (날씨 그래프에서 error는 관측 실패 전용)."""

    def wrapper(state: WeatherGraphState) -> dict[str, Any]:
        update = fn(state)
        if update.get("error"):
            update["rag_error"] = update.pop("error")
        return update

    wrapper.__name__ = getattr(fn, "__name__", "rag_node")
    return wrapper


def route_after_retrieve(state: WeatherGraphState) -> str:
    """검색 오류이거나 사례가 하나도 없으면 fallback, 아니면 바로 추천 생성."""
    if state.get("rag_error") or not state.get("documents"):
        return FALLBACK
    return GENERATE


# ---------------------------------------------------------------------------
# 그래프
# ---------------------------------------------------------------------------


def _add_guide_nodes(g: StateGraph, weather_nodes: Any, rag_nodes: Any) -> None:
    """사례 기반 조치 추천 노드·분기를 붙인다 (retrieve부터). 들어오는 선은 호출하는 쪽이 잇는다."""
    g.add_node(RETRIEVE, isolate_rag_error(rag_nodes.retrieve))
    g.add_node(GENERATE, isolate_rag_error(rag_nodes.generate))
    g.add_node(FINALIZE, isolate_rag_error(rag_nodes.finalize))
    g.add_node(FALLBACK, weather_nodes.guide_fallback)

    g.add_conditional_edges(RETRIEVE, route_after_retrieve, [GENERATE, FALLBACK])
    g.add_edge(GENERATE, FINALIZE)  # 생성 오류여도 사례는 보여준다
    g.add_edge(FINALIZE, END)
    g.add_edge(FALLBACK, END)


def build_weather_graph(weather_nodes: Any, rag_nodes: Any | None = None):
    """날씨 노드(WeatherNodes 또는 같은 메서드를 가진 가짜)로 그래프를 컴파일한다.

    rag_nodes(RAGNodes 또는 같은 메서드를 가진 가짜)를 주면 watch_video 뒤에
    사례 기반 조치 추천(retrieve → generate → finalize | guide_fallback)을 잇는다.
    없으면 describe_scene에서 끝.
    """
    g = StateGraph(WeatherGraphState)

    g.add_node(GET_WEATHER, weather_nodes.get_weather)
    g.add_node(ASSESS_RAIN, weather_nodes.assess_rain)
    g.add_node(ASSESS_SNOW, weather_nodes.assess_snow)
    g.add_node(ASSESS_MIXED, weather_nodes.assess_mixed)
    g.add_node(ESTIMATE, weather_nodes.estimate_depth)
    g.add_node(SCHEDULE, weather_nodes.schedule)
    g.add_node(ALERT, weather_nodes.alert)
    g.add_node(WATCH, weather_nodes.watch_video)
    g.add_node(DESCRIBE, weather_nodes.describe_scene)

    g.add_edge(START, GET_WEATHER)
    g.add_conditional_edges(
        GET_WEATHER, route_after_weather, [ASSESS_RAIN, ASSESS_SNOW, ASSESS_MIXED, SCHEDULE]
    )
    for assess in (ASSESS_RAIN, ASSESS_SNOW, ASSESS_MIXED):
        g.add_conditional_edges(assess, route_after_assess, [ALERT, ESTIMATE])
    g.add_conditional_edges(ESTIMATE, route_after_estimate, [ALERT, SCHEDULE])
    g.add_edge(SCHEDULE, END)
    g.add_edge(ALERT, WATCH)

    if rag_nodes is None:
        g.add_conditional_edges(WATCH, route_after_watch, [DESCRIBE, END])
        g.add_edge(DESCRIBE, END)
        return g.compile()

    _add_guide_nodes(g, weather_nodes, rag_nodes)
    g.add_conditional_edges(WATCH, route_after_watch_with_rag, [DESCRIBE, RETRIEVE])
    g.add_edge(DESCRIBE, RETRIEVE)
    return g.compile()


def build_guide_graph(weather_nodes: Any, rag_nodes: Any):
    """평가용: 사례 기반 조치 추천 부분만 (START → retrieve → generate → finalize | guide_fallback).

    영상 감시까지 끝난 상황(precip_type, rn1_mm, video_*, scene_report 등)을 State에 넣고 실행한다.
    노드·분기는 build_weather_graph와 같은 코드(_add_guide_nodes)를 쓴다.
    """
    g = StateGraph(WeatherGraphState)
    _add_guide_nodes(g, weather_nodes, rag_nodes)
    g.add_edge(START, RETRIEVE)
    return g.compile()


def build_default_weather_graph(
    settings: Settings | None = None, weather_settings: WeatherSettings | None = None
):
    """실제 기상청·RNGD(NPU) 채팅·임베딩 클라이언트와 Chroma 사례 검색기(flood_cases)를 연결한 그래프.

    스크립트들은 이 함수 대신 build_weather_graph를 직접 조립해 쓴다 (NPU·검색 없이 돌리는 경우 때문).
    """
    settings = settings or load_settings()
    weather_settings = weather_settings or load_weather_settings()
    chat = ChatClient(settings)
    weather_nodes = WeatherNodes(KmaClient(weather_settings), chat, settings, weather_settings)
    retriever = Retriever(EmbeddingClient(settings), get_collection(), top_k=settings.top_k)
    return build_weather_graph(weather_nodes, RAGNodes(chat, retriever, settings))


# ---------------------------------------------------------------------------
# 실행 (Langfuse 트레이싱: 측정 1회 = trace 1개)
# ---------------------------------------------------------------------------

WEATHER_TRACE = "weather-check"
TRACE_INPUT_KEYS = ("checked_at", "observed_at", "precip_type", "rn1_mm", "snow_cm")


def trace_input(state: Mapping[str, Any]) -> dict[str, Any]:
    """trace 입력: 그래프가 받은 관측값 (시각, 강수형태, 강수량)."""
    return {k: tracing.sanitize(state[k]) for k in TRACE_INPUT_KEYS if state.get(k) is not None}


def trace_output(state: Mapping[str, Any]) -> dict[str, Any]:
    """trace 출력: 한눈에 볼 결과 (판정, 사진·영상 판정, 상황 보고, 추천 조치, 오류)."""
    keys = ("alert", "judged_by", "depth_cm", "video_status", "video_depth_cm", "video_rate_cm_per_min",
            "scene_report", "final_answer", "recommend_error", "rag_error", "error", "next_check_at")
    out = {k: tracing.sanitize(state[k]) for k in keys if state.get(k) not in (None, "")}
    out["route"] = " → ".join(state.get("route") or [])
    return out


def _fill_trace_info(trace_info: dict[str, Any] | None, root: Any) -> None:
    if trace_info is not None:
        trace_info["trace_id"], trace_info["trace_url"] = tracing.trace_link(root)


def stream_traced(app: Any, state: dict[str, Any], *, trace_name: str = WEATHER_TRACE,
                  metadata: Mapping[str, Any] | None = None, tags: list[str] | None = None,
                  trace_info: dict[str, Any] | None = None) -> Iterator[tuple[str, Any]]:
    """app.stream(stream_mode=["custom", "values"])을 trace 하나로 감싸 그대로 내보낸다.

    중간에 그만 받으면(정지) trace는 WARNING으로 끝난다.
    trace_info(dict)를 주면 실행 시작 때 trace_id, trace_url(Langfuse 링크)을 채운다 (꺼져 있으면 None).
    """
    last: Mapping[str, Any] = state
    with tracing.trace_run(trace_name, metadata=metadata, tags=tags) as root:
        _fill_trace_info(trace_info, root)
        try:
            for mode, chunk in app.stream(state, stream_mode=["custom", "values"]):
                if mode == "values":
                    last = chunk
                yield mode, chunk
        finally:
            root.update(input=trace_input(last), output=trace_output(last))


def invoke_traced(app: Any, state: dict[str, Any], *, trace_name: str = WEATHER_TRACE,
                  metadata: Mapping[str, Any] | None = None, tags: list[str] | None = None,
                  trace_info: dict[str, Any] | None = None) -> dict[str, Any]:
    """app.invoke를 trace 하나로 감싸 실행하고 최종 State를 돌려준다."""
    final: Mapping[str, Any] = state
    with tracing.trace_run(trace_name, metadata=metadata, tags=tags) as root:
        _fill_trace_info(trace_info, root)
        try:
            final = app.invoke(state)
            return final
        finally:
            root.update(input=trace_input(final), output=trace_output(final))


def run_weather_check(app: Any, now: datetime | None = None) -> dict[str, Any]:
    """측정 1회. 최종 State(next_check_at, alert, level 등)를 돌려준다."""
    return invoke_traced(app, initial_weather_state(now or datetime.now()))
