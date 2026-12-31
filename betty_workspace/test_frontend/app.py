"""날씨 그래프 확인 화면.

실행 (betty_workspace 폴더에서):
    uv run streamlit run test_frontend/app.py

- 사이드바의 [실제 날씨] / [시뮬레이션] 버튼으로 화면을 바꾼다. 두 화면의 결과는 따로 보관한다.
- 사이드바의 [🎥 비디오 판독] 버튼을 누르면 지금 화면(실제 날씨/시뮬레이션)의 영상 판독, 상황 보고,
  비슷한 사례와 추천 조치를 따로 본다 (사례·추천 조치는 메인 화면에도 그대로 나온다).
  경고로 영상 판독이 시작되면 버튼 옆에 ⚠가 뜨고, 비디오 판독 화면을 열어야 사라진다.
  - 실제 날씨: 기상청 초단기실황(성남 가천대) 관측값으로 그래프를 실행한다.
  - 시뮬레이션: 사이드바에서 정한 강수형태·강수량으로 그래프를 실행한다.
    설정을 바꾸면 이전 결과(경고·영상·상황 보고)를 숨기고, 맑음을 고르면 바로 다시 측정한다.
- 직전 측정이 경고였고 이번 측정이 경고가 아니면 '경고 해제' 배너를 띄운다.
- 루트 .env에 메일 설정이 있으면 자동 감시와 같은 때에 담당자 메일(경고 발생·판독 결과·경고 해제)을 보낸다.
  시뮬레이션 메일은 제목에 [시험]을 붙인다. '다시 보기'와 정지된 측정은 보내지 않는다 (test_frontend/runner.py).
- 사진·영상은 실제 CCTV가 없어 두 화면 모두 data/images, data/test_video를 쓴다.
- 사진 깊이 추정은 실제 RNGD(NPU)를 호출한다. RNGD 설정이 없거나 'NPU 사용'을 끄면
  그래프가 기상청 기준표로 대신 판정한다.
- 그래프는 백그라운드 스레드에서 stream_traced(app.stream + Langfuse trace)로 실행하고(test_frontend/runner.py), 화면은 실행 중
  1초마다 진행 상황을 다시 읽어 그린다. 그래서 화면을 바꾸거나 설정을 만져도 측정이 이어진다.
  경고가 나면 watch_video 노드가 영상을 실시간으로 보며 판정 한 장마다 진행 상황을 보내고,
  침수가 확인되면 describe_scene 노드가 확인 시점의 상황 보고(침수·주변 상황·구조물)를 만든다.
  비디오 판독 화면의 '정지'를 누르면 프레임 판정을 멈추고 그 뒤 노드는 실행하지 않는다.
- 'NPU 사용'과 '사례 기반 조치 추천'이 켜져 있고 문서 색인(flood_knowledge)이 있으면, 영상 감시 뒤 그래프가
  비슷한 실제 사례 3건과 관련 규정·지침 2건을 찾아 추천 조치([통제 여부] [즉시 조치] [보고·전파])를 만든다.
  사이드바 '자동 감시' 창에는 자동 감시가 마지막으로 만든 조치 추천을 보여준다.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import streamlit as st

WORKSPACE = Path(__file__).resolve().parent.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from preciguard.cases import split_final_answer  # noqa: E402
from preciguard.clients import ChatClient, LocalEmbeddingClient  # noqa: E402
from preciguard.config import (  # noqa: E402
    MONITOR_LOG_PATH,
    MONITOR_STATUS_PATH,
    VIDEO_DIR,
    WeatherSettings,
    load_settings,
    load_weather_settings,
)
from preciguard.ingest import Retriever, get_collection  # noqa: E402
from preciguard.monitor import read_records, read_status  # noqa: E402
from preciguard.notify import Notifier, SmtpSender, load_mail_settings  # noqa: E402
from preciguard.nodes import RAGNodes  # noqa: E402
from preciguard.state import initial_weather_state  # noqa: E402
from preciguard.video import DEPTH_ALERT_CM, VideoDepthMonitor, is_stream  # noqa: E402
from preciguard.weather import IMAGE_FOLDER_BY_TYPE, KmaClient, precip_type  # noqa: E402
from preciguard.weather_graph import build_video_graph, build_weather_graph, stream_traced  # noqa: E402
from preciguard.weather_nodes import WeatherNodes  # noqa: E402
from test_frontend.runner import GraphRun  # noqa: E402
from test_frontend.view import (  # noqa: E402
    COLORS,
    JUDGED_BY_LABEL,
    PTY_OPTIONS,
    PTYPE_LABEL,
    FixedImageChoice,
    SimulatedWeather,
    depth_badge,
    depth_bar_html,
    estimate_all_images,
    graph_dot,
    guide_view,
    graph_edges,
    list_images,
    list_videos,
    carry_prev_alert,
    mask_key,
    monitor_schedule_view,
    monitor_view,
    real_weather_view,
    remaining_text,
    release_view,
    replay_state,
    mail_line,
    scene_report_markdown,
    schedule_view,
    verdict_view,
    video_chart_data,
    video_metrics,
    video_nav_label,
    video_notice,
    video_status_text,
    video_table_rows,
)

st.set_page_config(page_title="PreciGuard 날씨 감시", page_icon="🌧️", layout="wide")

REAL, SIM = "실제 날씨", "시뮬레이션"
MAIN_VIEW, VIDEO_VIEW = "main", "video"

# 시뮬레이션은 기상청 키가 필요 없다. 위치·시각 설정만 기본값을 쓴다.
WEATHER = WeatherSettings(api_key="simulation")


@st.cache_resource(show_spinner=False)
def get_npu():
    """RNGD 채팅 클라이언트와 설정. 없으면 (None, None, 이유)."""
    try:
        settings = load_settings()
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"
    return ChatClient(settings), settings, ""


@st.cache_resource(show_spinner=False)
def get_mail_settings():
    """담당자 메일 설정 (루트 .env의 ALERT_SMTP_USERNAME·ALERT_SMTP_PASSWORD·ALERT_EMAIL_TO). 없으면 None (메일 끔)."""
    try:
        return load_mail_settings()
    except Exception:
        return None


def make_notifier(mode: str, ws) -> Notifier | None:
    """이번 측정의 메일 알림. 시뮬레이션은 제목에 [시험]을 붙인다. 메일 설정이 없으면 None."""
    mail = get_mail_settings()
    if mail is None:
        return None
    place = f"기상청 격자 {ws.nx},{ws.ny} · 성남시 가천대학교" + (" (시뮬레이션)" if mode == SIM else "")
    return Notifier(SmtpSender(mail), mail, place, test_tag=mode == SIM)


@st.cache_resource(show_spinner=False)
def get_rag():
    """사례 기반 조치 추천용 RAG 노드 (로컬 임베딩 모델 + Chroma 문서 검색기). 쓸 수 없으면 (None, 이유)."""
    chat_, settings_, problem = get_npu()
    if chat_ is None:
        return None, f"NPU 설정 없음 ({problem})"
    try:
        collection = get_collection()
        if collection.count() == 0:
            return None, "문서 색인이 비어 있음 (`uv run python -m scripts.build_case_index` 먼저 실행)"
        retriever = Retriever(LocalEmbeddingClient(settings_), collection, top_k=settings_.top_k)
        return RAGNodes(chat_, retriever, settings_), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


@st.cache_data(ttl=600, show_spinner=False)
def get_real_weather(fetched_for: str):
    """실제 초단기실황 (10분 캐시). fetched_for는 새로고침 때 캐시를 비우는 용도.

    돌려주는 값: (표시용 dict 또는 None, 위치 문구, 오류 문구)
    """
    try:
        ws = load_weather_settings()
    except Exception as exc:
        return None, "", f"기상청 설정을 불러오지 못했습니다: {type(exc).__name__}"
    place = f"격자 {ws.nx}, {ws.ny}"
    try:
        obs = KmaClient(ws).fetch(datetime.now())
    except Exception as exc:
        return None, place, mask_key(f"{type(exc).__name__}: {exc}", ws.api_key)
    return real_weather_view(obs, ws.snow_ratio), place, ""


def banner(view: dict[str, str]) -> None:
    big = "34px" if view["kind"] == "alert" else "26px"
    st.markdown(
        f'<div style="background:{view["color"]};color:white;padding:22px 26px;border-radius:12px;">'
        f'<div style="font-size:{big};font-weight:800;letter-spacing:0.5px;">{view["title"]}</div>'
        f'<div style="font-size:15px;margin-top:6px;opacity:0.95;">{view["detail"]}</div></div>',
        unsafe_allow_html=True,
    )


def badge(text: str, color: str) -> str:
    return (
        f'<span style="background:{color};color:white;padding:3px 10px;border-radius:999px;'
        f'font-size:13px;font-weight:700;">{text}</span>'
    )



# ---------------------------------------------------------------------------
# 화면 조각 (실행 중에는 1초마다 다시 그린다)
# ---------------------------------------------------------------------------


def render_sim(box, state: dict) -> None:
    with box.container():
        if MODE == SIM:
            st.subheader("시뮬레이션 날씨 · 그래프 판정 기준")
            st.caption("사이드바에서 정한 값으로 그래프를 실행합니다.")
        else:
            st.subheader("그래프 판정 기준 · 기상청 관측값")
            st.caption("'실제 날씨로 측정'을 눌렀을 때 그래프가 받은 초단기실황입니다.")
            if state.get("error"):
                st.error(f"기상청 관측을 가져오지 못했습니다: {state['error']}")
        ptype_now = state.get("precip_type", "none")
        obs_at = state.get("observed_at")
        m = st.columns(5)
        m[0].metric("관측 기준", obs_at.strftime("%m-%d %H:%M") if obs_at else "-")
        m[1].metric("측정 시각", state["checked_at"].strftime("%m-%d %H:%M"))
        m[2].metric("강수형태", PTYPE_LABEL.get(ptype_now, "-"))
        m[3].metric("시간당 강수량", f"{state.get('rn1_mm', 0):g} mm")
        m[4].metric("적설 환산", f"{state.get('snow_cm', 0):g} cm" if ptype_now in ("snow", "mixed") else "-")


def render_banner(box, state: dict) -> None:
    with box.container():
        st.write("")
        if not state.get("route"):
            st.info("그래프 실행 중...")
        else:
            released = release_view(RUN.prev_alert, state)
            if released:
                banner({**released, "kind": "normal"})
                st.write("")
            banner(verdict_view(state))
            line = mail_line(RUN.mails, sending=RUN.mail_sending)
            if line:
                st.caption(("📧 [시험] 메일 · " if MODE == SIM else "📧 메일 · ") + line)
        st.write("")


def render_schedule(box, state: dict) -> None:
    """앞으로의 조회 일정 4회. 첫 회는 그래프가 정한 시각, 나머지는 지금 판정이 이어질 때의 예상."""
    with box.container():
        ws = RUN.settings or WEATHER
        # 남은 시간: 실제 날씨는 지금 기준, 시뮬레이션은 시뮬레이션 측정 시각 기준
        now_ = state["checked_at"] if MODE == SIM else datetime.now()
        view = schedule_view(state, ws, now_)
        if view is None:
            return
        st.subheader("앞으로의 조회 일정 (4회)")
        base = "시뮬레이션 측정 시각" if MODE == SIM else "지금"
        st.caption(f"지금 상태: **{view['state']}** · 첫 회는 그래프가 정한 시각, 나머지는 이 상태가 이어질 때의 "
                   f"예상입니다 (실제 일정은 측정할 때마다 그 날씨로 다시 정해집니다). 남은 시간은 {base} 기준.")
        cols = st.columns(len(view["items"]))
        for i, (col, item) in enumerate(zip(cols, view["items"])):
            col.metric(f"{'①②③④⑤⑥'[i] if i < 6 else i + 1} {item['reason']}", item["time"], item["left"],
                       delta_color="off")
        st.write("")


def render_photo(box, state: dict) -> None:
    route = state.get("route", [])
    with box.container():
        st.subheader("이번 측정의 사진 판정")
        if "estimate_depth" not in route:
            if state.get("judged_by") == "kma":
                st.info("기상청 강수량이 40mm 이상이라 사진을 보지 않고 바로 경고했습니다.")
            elif route:
                st.info("강수가 없어 사진 판정을 하지 않았습니다.")
            return
        left, right = st.columns([3, 2])
        with left:
            if state.get("image_path"):
                st.image(state["image_path"], caption=Path(state["image_path"]).name, width="stretch")
            else:
                st.warning(f"사진을 NPU에 보내지 않았습니다: {state.get('depth_note') or '-'}")
        with right:
            depth = state.get("depth_cm")
            st.metric("추정 깊이", f"{depth:g} cm" if depth is not None else "-")
            st.markdown(depth_bar_html(depth), unsafe_allow_html=True)
            st.write("")
            text, color = depth_badge(depth, state.get("depth_confidence"))
            st.markdown(f"판정 {badge(text, color)}", unsafe_allow_html=True)
            st.markdown(f"**신뢰도** {state.get('depth_confidence') or '-'}")
            if state.get("depth_reason"):
                st.markdown(f"**근거** {state['depth_reason']}")
            if state.get("depth_note"):
                st.markdown(f"**사진 판정 불가** {state['depth_note']}")
            st.markdown(f"**최종 판정 근거** {JUDGED_BY_LABEL.get(state.get('judged_by', ''), '-')}")


def render_scene(box, state: dict) -> None:
    """describe_scene 상황 보고: 처음 확인된 시점 프레임 + 텍스트."""
    with box.container():
        if state.get("scene_report"):
            st.subheader("📝 상황 보고 · 침수 처음 확인 시점")
            t = state.get("video_confirmed_at")
            source = "NPU 설명" if state.get("scene_source") == "npu" else "기본 문장 (NPU 설명 실패)"
            st.caption(f"영상 {t:.1f}초 화면 · {source}" + (f" · {state['scene_note']}" if state.get("scene_note") else ""))
            left, right = st.columns([2, 3])
            if state.get("scene_frame"):
                left.image(state["scene_frame"], caption="침수가 처음 확인된 화면", width="stretch")
            right.markdown(scene_report_markdown(state["scene_report"]))
        elif state.get("video_status") == "confirmed":
            st.subheader("📝 상황 보고 · 침수 처음 확인 시점")
            st.info("침수가 확인되어 NPU가 상황 보고를 만드는 중...")


def render_guide(box, state: dict) -> None:
    """사례 기반 조치 추천: 비슷한 과거 사례 3건(상황·대응) + 관련 규정·지침 2건 + 추천 조치."""
    view = guide_view(state)
    with box.container():
        if view is None:
            return
        st.subheader("📋 비슷한 과거 사례·관련 규정과 추천 조치")
        if view["status"] == "running":
            st.info("비슷한 사례·규정을 찾고 추천 조치를 만드는 중...")
            if view["cases"]:
                st.dataframe(view["cases"], hide_index=True, width="stretch")
            return
        st.caption(view["caption"])
        if view["status"] == "error":
            st.warning(view["message"])
            return
        if view["unsourced"]:
            st.warning("유사도 기준을 넘는 사례·규정이 없어 **출처 없이 만든 일반 권고**입니다. 재난상황실 판단을 우선하세요.")
        if view["cases"]:
            st.markdown("**비슷한 과거 사례**")
        for i, case in enumerate(view["cases"], 1):
            st.markdown(
                f"**{i}. {case['사례']}** · {case['강수']} · 유사도 {case['유사도']:.2f}  \n"
                f"상황: {case['상황']}  \n대응: {case['대응']}"
            )
            if case["출처"]:
                st.caption(f"출처: {case['출처']}")
        if view["rules"]:
            st.markdown("**관련 규정·지침**")
            for i, rule in enumerate(view["rules"], 1):
                st.markdown(
                    f"**{i}. {rule['규정']}** · {rule['구분']} · 유사도 {rule['유사도']:.2f}  \n"
                    f"내용: {rule['내용']}" + (f"  \n적용 범위: {rule['적용 범위']}" if rule["적용 범위"] else "")
                )
                if rule["출처"]:
                    st.caption(f"출처: {rule['출처']}")
        if view["rejected"]:
            with st.expander(f"유사도 기준 미달로 제외한 문서 ({len(view['rejected'])}건)"):
                st.dataframe(view["rejected"], hide_index=True, width="stretch")
        st.markdown("**추천 조치**")
        st.markdown(view["recommendation"])
        if view["unsourced_items"]:
            st.caption(f"근거 번호가 맞지 않아 '(출처 없음)'을 붙인 항목 {view['unsourced_items']}개")
        if view["recommend_error"]:
            st.warning(f"추천 조치를 만들지 못한 이유: {view['recommend_error']}")
        with st.expander("생성에 넘긴 현재 상황"):
            st.code(view["situation"] or "-", language=None)


def render_graph(box, state: dict) -> None:
    route = state.get("route", [])
    with box.container():
        st.subheader("그래프 경로")
        st.caption(" → ".join(route) or "실행 중...")
        st.graphviz_chart(graph_dot(RUN.edges, route), width="stretch")
        with st.expander("노드별 시간 / State"):
            st.table(
                [{"노드": t["node"], "시간(초)": round(t["seconds"], 3)} for t in state.get("timings", [])]
            )
            st.json(
                {k: (v.isoformat() if isinstance(v, datetime) else v)
                 for k, v in state.items()
                 if k not in ("route", "timings", "llm_calls", "documents", "rules", "scene_frame", "video_samples")},
                expanded=False,
            )


def render_video_notice(box, state: dict) -> None:
    """메인 화면에서 영상 자리에 띄우는 안내 (영상·상황 보고는 비디오 판독 화면에서 본다)."""
    samples = RUN.video["samples"]
    status_text, _ = video_status_text(RUN.video["status"], state, len(samples), RUN.video["skipped"])
    text = video_notice(state, RUN.video_enabled, status_text)
    with box.container():
        if text:
            st.info(text)


def render_run_problems() -> None:
    """정지·그래프 밖 오류 안내."""
    if RUN.stopped:
        st.warning("'정지'를 눌러 측정을 멈췄습니다. 멈춘 뒤의 단계는 실행하지 않았습니다.")
    if RUN.error:
        st.error(RUN.error)


def video_caption(source: str, ws: WeatherSettings) -> str:
    return (
        f"영상: {source if is_stream(source) else Path(source).name} · "
        f"{ws.video_interval_sec:g}초마다 프레임을 NPU로 판정 (동시 최대 {ws.video_max_in_flight}개) · "
        f"최근 {ws.video_smooth_sec:g}초 중앙값 · "
        f"{DEPTH_ALERT_CM:g}cm 이상이 {ws.video_alert_sec:g}초 이어지면 침수 확인 → 즉시 멈추고 상황 보고 · "
        f"최대 {ws.video_max_sec / 60:g}분"
    )


def render_video_side(video: dict, ws: WeatherSettings) -> None:
    """판정 프레임 + 비교 수치 (영상 오른쪽)."""
    if video["frame"] is not None:
        st.image(video["frame"], channels="BGR", caption="NPU가 판정한 프레임", width="stretch")
    samples = list(video["samples"])  # 스레드가 계속 덧붙이므로 복사해서 쓴다
    if not samples:
        return
    last = samples[-1]
    view = video_metrics(last, ws.video_alert_sec, DEPTH_ALERT_CM)
    if last.alert:
        st.markdown(
            f'<div style="background:{COLORS["alert"]};color:white;padding:10px 14px;'
            f'border-radius:8px;font-weight:800;">⚠ 침수 확인 · {DEPTH_ALERT_CM:g}cm 이상 '
            f'{ws.video_alert_sec:g}초 지속</div>',
            unsafe_allow_html=True,
        )
    a, b = st.columns(2)
    a.metric("현재 추정 (중앙값)", view["current"], view["delta"], delta_color="inverse")
    b.metric(f"{DEPTH_ALERT_CM:g}cm 기준 대비", view["gap"])
    c, d = st.columns(2)
    c.metric("상승 속도", view["rate"])
    d.metric("기준 이상 지속", view["over"])
    st.caption(
        f"영상 {last.t_sec:.1f}초 · 화면 지연 {view['latency']} · 이번 프레임 원래 값 {view['raw']} · "
        f"신뢰도 {last.confidence or '-'} · {view['trend']}"
        + (f" · {last.note}" if last.note else "")
    )


def render_video_body(video: dict, state: dict) -> None:
    """감시 상태, 추이 그래프, 기록 표, 상황 보고, 사례와 추천 조치 (영상 아래)."""
    samples = list(video["samples"])
    text, kind = video_status_text(video["status"], state, len(samples), video["skipped"])
    if text:
        getattr(st, {"error": "error", "warn": "warning"}.get(kind, "caption"))(text)
    if samples:
        st.line_chart(video_chart_data(samples, DEPTH_ALERT_CM), x="영상 시간(초)",
                      y_label="높이 (cm)", height=260)
        st.dataframe(video_table_rows(samples), hide_index=True, width="stretch")
    render_scene(st.empty(), state)
    render_guide(st.empty(), state)  # 메인 화면과 같은 내용 (상황 보고 다음 단계)


# ---------------------------------------------------------------------------
# 사이드바: 화면 선택 + 화면별 설정
# ---------------------------------------------------------------------------

SIM_DEFAULTS = {
    "sim_kind": "비",
    "sim_rn1": 12.0,
    "sim_day": datetime.now().date(),
    "sim_clock": datetime.now().time().replace(second=0, microsecond=0),
    "sim_photo": "무작위",
}
for key, value in SIM_DEFAULTS.items():
    st.session_state.setdefault(key, value)
    # 실제 날씨 화면에서는 시뮬레이션 위젯을 그리지 않는다. 그려지지 않은 위젯 값은 Streamlit이 지우므로 다시 넣어 둔다
    st.session_state[key] = st.session_state[key]
st.session_state.setdefault("mode", REAL)
st.session_state.setdefault("view", MAIN_VIEW)  # 메인 화면 | 비디오 판독 화면
st.session_state.setdefault("badge_drawn", False)  # 사이드바에 ⚠를 그렸는지 (바뀌면 화면 전체를 다시 그린다)
# 사진 전체 점검 중에는 모든 버튼·입력을 잠근다 (누르면 화면 전체가 다시 실행되어 점검이 끊기므로).
# 점검이 끝나면 풀고, 어떤 이유로 풀리지 않았어도 AUDIT_MAX_MIN이 지나면 푼다.
AUDIT_MAX_MIN = 10
_audit_started = st.session_state.get("audit_started")
if st.session_state.get("audit_running") and (
    _audit_started is None or (datetime.now() - _audit_started).total_seconds() > AUDIT_MAX_MIN * 60
):
    st.session_state.audit_running = False
AUDIT: bool = st.session_state.setdefault("audit_running", False)
runs: dict[str, GraphRun] = st.session_state.setdefault("runs", {})  # 화면별 마지막 실행 (GraphRun)

chat, chat_settings, npu_problem = get_npu()


@st.cache_resource(show_spinner=False)
def get_real_settings():
    """실제 날씨 화면용 기상청 설정. 없으면 (None, 이유)."""
    try:
        return load_weather_settings(), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}"


@st.fragment(run_every="30s")
def monitor_panel() -> None:
    """자동 감시(scripts/weather_monitor.py) 상태: 마지막 조회, 다음 조회. 30초마다 다시 읽는다."""
    now_ = datetime.now()
    view = monitor_view(read_status(MONITOR_STATUS_PATH), read_records(MONITOR_LOG_PATH, limit=10), now_)
    st.header("⏱ 자동 감시")
    st.markdown(f"**상태** {view['state']}")
    st.markdown(f"**마지막 조회** {view['last_checked']}  \n(관측 기준 {view['last_observed']})")
    st.markdown(f"**다음 조회** {view['next']}" + (f"  \n({view['next_in']})" if view["next_in"] != "-" else ""))
    st.markdown(f"**최근 판정** {view['verdict']}")
    if view["running"]:
        plan = monitor_schedule_view(read_status(MONITOR_STATUS_PATH), get_real_settings()[0] or WEATHER, now_)
        if plan:
            st.markdown(f"**앞으로의 조회 (4회)** · {plan['state']}  \n" + "  \n".join(
                f"{i + 1}. {item['time']} · {item['reason']} ({item['left']})" for i, item in enumerate(plan["items"])))
            st.caption("1번은 자동 감시가 정한 시각, 2~4번은 지금 판정이 이어질 때의 예상입니다.")
    if not view["running"]:
        st.caption("자동 감시를 켜려면 betty_workspace에서\n`uv run python -m scripts.weather_monitor`")
    if view["rows"]:
        with st.expander(f"최근 조회 기록 ({len(view['rows'])}건)"):
            st.dataframe(view["rows"], hide_index=True, width="stretch")
    if view["guide"]:
        with st.expander(f"📋 마지막 조치 추천 ({view['guide']['checked']})"):
            cases_text, recommendation = split_final_answer(view["guide"]["text"])
            if cases_text:
                st.text(cases_text)
            st.markdown(scene_report_markdown(recommendation))
    real_run = st.session_state.get("runs", {}).get(REAL)
    if real_run and real_run.state.get("next_check_at"):
        s_ = real_run.state
        st.caption(
            f"이 화면에서 마지막 실제 날씨 측정: {s_['checked_at']:%m-%d %H:%M} · "
            f"그래프가 정한 다음 조회 {s_['next_check_at']:%m-%d %H:%M} "
            f"({remaining_text(s_['next_check_at'], now_)})"
        )


with st.sidebar:
    monitor_panel()
    st.divider()
    st.header("화면")
    b1, b2 = st.columns(2)
    for col, name, icon in ((b1, REAL, "🌦"), (b2, SIM, "🧪")):
        active = st.session_state.mode == name and st.session_state.view == MAIN_VIEW
        if col.button(f"{icon} {name}", type="primary" if active else "secondary", width="stretch",
                      disabled=AUDIT) and not active:
            st.session_state.mode = name
            st.session_state.view = MAIN_VIEW
            st.rerun()
    MODE = st.session_state.mode
    on_video = st.session_state.view == VIDEO_VIEW
    if on_video and MODE in runs:
        runs[MODE].mark_seen()  # 비디오 판독 화면을 보고 있으면 결과를 확인한 것
    unseen = MODE in runs and runs[MODE].unseen
    if st.button(video_nav_label(unseen), type="primary" if on_video else "secondary", width="stretch",
                 help=f"{MODE} 화면의 영상 판독과 상황 보고", disabled=AUDIT) and not on_video:
        st.session_state.view = VIDEO_VIEW
        if MODE in runs:
            runs[MODE].mark_seen()
        st.rerun()
    if unseen:
        st.error("⚠ 경고로 영상 판독이 시작되었습니다. '🎥 비디오 판독'을 눌러 결과를 확인하세요.")
    st.session_state.badge_drawn = unseen
    st.divider()

    if MODE == SIM:
        st.header("시뮬레이션 설정")
        st.caption("기상청 API 대신 아래 값으로 날씨를 정합니다.")
        kind = st.radio("강수형태", list(PTY_OPTIONS), horizontal=True, key="sim_kind", disabled=AUDIT)
        rn1 = st.slider("시간당 강수량 RN1 (mm)", 0.0, 60.0, step=0.5, key="sim_rn1", disabled=kind == "맑음" or AUDIT)
        c1, c2 = st.columns(2)
        day = c1.date_input("측정 날짜", key="sim_day", disabled=AUDIT)
        clock = c2.time_input("측정 시각", key="sim_clock", disabled=AUDIT)
        pty = PTY_OPTIONS[kind]
        folder = IMAGE_FOLDER_BY_TYPE.get(precip_type(pty))
        images = list_images(WEATHER.image_dir / folder) if folder else []
        photo_options = ["무작위"] + [p.name for p in images]
        if st.session_state.sim_photo not in photo_options:
            st.session_state.sim_photo = "무작위"
        photo = st.selectbox(f"사진 ({folder or '맑음은 사진 없음'})", photo_options,
                             key="sim_photo", disabled=not images or AUDIT)
    else:
        st.header("실제 날씨 측정")
        real_ws, real_problem = get_real_settings()
        if real_ws is None:
            st.error(f"기상청 설정(KMA_API_KEY)을 불러오지 못했습니다: {real_problem}")
        else:
            st.caption(f"성남시 가천대학교 (격자 {real_ws.nx}, {real_ws.ny}) · 기상청 초단기실황")

    st.subheader("NPU · 영상 설정")
    use_npu = st.toggle("NPU 사용 (사진·영상 판정, 상황 보고)", value=chat is not None,
                        disabled=chat is None or AUDIT)
    if chat is None:
        st.warning(f"RNGD 설정을 불러오지 못해 NPU를 쓸 수 없습니다: {npu_problem}")
    rag_nodes, rag_problem = get_rag()
    use_rag = st.toggle("사례 기반 조치 추천 (영상 감시 뒤 검색·생성)", value=rag_nodes is not None,
                        disabled=rag_nodes is None or not use_npu or AUDIT)
    if rag_nodes is None:
        st.caption(f"사례 기반 조치 추천을 쓸 수 없습니다: {rag_problem}")
    videos = list_videos(VIDEO_DIR)
    names = [p.name for p in videos]
    default_video = Path(WEATHER.video_source).name
    video_name = st.selectbox(
        "경고 뒤 감시 영상 (test_video)",
        names or ["영상 없음"],
        index=names.index(default_video) if default_video in names else 0,
        disabled=not names or AUDIT,
    )
    interval = st.slider("영상 판정 간격 (초)", 0.2, 10.0, WEATHER.video_interval_sec, 0.1, disabled=AUDIT)
    in_flight = st.slider("NPU 동시 요청 수", 1, 8, WEATHER.video_max_in_flight, disabled=AUDIT,
                          help="NPU 한 번이 약 1초라 간격을 1초보다 줄이려면 여러 장을 동시에 보내야 합니다.")
    mail_ready = get_mail_settings() is not None
    if mail_ready:
        st.caption(f"📧 담당자 메일: 켜짐 (받는 사람 {len(get_mail_settings().to)}명) · 경고 발생·판독 결과·경고 해제"
                   + (" · 제목에 [시험]" if MODE == SIM else ""))
    else:
        st.caption("📧 담당자 메일: 꺼짐 (루트 .env의 ALERT_SMTP_USERNAME·ALERT_SMTP_PASSWORD·ALERT_EMAIL_TO 필요)")
    can_run = MODE == SIM or real_ws is not None
    run = st.button("측정 실행" if MODE == SIM else "실제 날씨로 측정", type="primary",
                    width="stretch", disabled=not can_run or AUDIT)
    st.caption("측정은 백그라운드에서 진행됩니다. 화면을 바꿔도 이어지고, 영상 감시는 비디오 판독 화면의 "
               "'정지'로 멈춥니다. 측정 중에 다시 측정하면 이전 측정을 멈추고 새로 시작합니다.")

npu_ready = chat is not None and use_npu
rag_ready = npu_ready and use_rag and rag_nodes is not None
if MODE == REAL and real_ws is not None:
    WEATHER = real_ws  # 실제 기상청 설정 (사진·영상 경로와 영상 기본값은 같다)
if names:
    WEATHER = replace(WEATHER, video_source=str(VIDEO_DIR / video_name))
WEATHER = replace(WEATHER, video_interval_sec=interval, video_max_in_flight=in_flight)

# ---------------------------------------------------------------------------
# 이번에 그래프를 실행할지 정한다
# ---------------------------------------------------------------------------

RUN = runs.get(MODE)
stale = False
if MODE == SIM:
    inputs = (kind, rn1 if kind != "맑음" else 0.0, day, clock, photo)
    now = datetime.combine(day, clock)
    source = SimulatedWeather(pty, rn1)
    changed = RUN is not None and RUN.inputs != inputs
    start_run = run or RUN is None or (changed and kind == "맑음")  # 맑음은 NPU를 안 써서 바로 측정
    stale = changed and not start_run
else:
    inputs = None
    now = datetime.now()
    source = KmaClient(real_ws) if real_ws is not None else None
    start_run = can_run and (run or RUN is None)

if stale and RUN.running:
    RUN.stop()  # 설정이 바뀌어 결과를 숨긴다 → 숨긴 측정에 NPU를 더 쓰지 않는다

if start_run:
    if RUN is not None:
        RUN.stop()  # 이전 측정이 아직 돌고 있으면 멈춘다
    ws = WEATHER
    new_run = GraphRun(
        initial_weather_state(now),
        inputs=inputs,
        # 직전 측정이 경고였으면 요약을 남겨 두고, 이번 측정이 경고 없이 끝나면 '경고 해제'를 띄운다
        # 직전 측정이 경고였으면 요약을 넘긴다. 직전이 관측 오류였으면 그 앞의 경고를 이어받는다
        prev_alert=carry_prev_alert(RUN.state, RUN.prev_alert) if RUN else None,
        settings=ws,
        notifier=make_notifier(MODE, ws),  # 경고 발생·판독 결과·경고 해제 메일 (시뮬레이션은 [시험])
    )
    nodes = WeatherNodes(
        source,
        chat if npu_ready else None,
        chat_settings if npu_ready else None,
        ws,
        rng=FixedImageChoice(None if MODE == REAL or photo == "무작위" else photo),
        # '정지'를 누르면 영상 감시기가 프레임 판정을 바로 멈추게 감싼다 (기본 감시기와 같은 설정·깊이 판정 모델)
        video_monitor_factory=new_run.monitor_factory(
            lambda src, ptype, ws=ws: VideoDepthMonitor.from_settings(
                chat, chat_settings.aux_max_tokens, ws, source=src, ptype=ptype,
                model=chat_settings.depth_model)
        ) if npu_ready else None,
    )
    app = build_weather_graph(nodes, rag_nodes if rag_ready else None)
    new_run.edges = graph_edges(app)
    new_run.start(
        lambda app=app, now=now, mode=MODE: stream_traced(
            app, initial_weather_state(now),
            metadata={"feature": "dashboard", "mode": "real" if mode == REAL else "simulation"}),
        video_enabled=npu_ready,
    )
    RUN = runs[MODE] = new_run

VIEW = st.session_state.view
if VIEW == VIDEO_VIEW:
    st.title(f"🎥 비디오 판독 · {MODE}")
else:
    st.title("PreciGuard 날씨 감시" + (" · 실제 날씨" if MODE == REAL else " · 시뮬레이션"))

# ---------------------------------------------------------------------------
# 실행 중 화면 갱신: 1초마다 다시 읽는 조각(fragment)
# ---------------------------------------------------------------------------

RUNNING = RUN is not None and RUN.running
ALERTED = RUN is not None and RUN.alerted
POLL = "1s" if RUNNING else None


def live(fn):
    """실행 중이면 1초마다 다시 그리는 조각. 실행이 끝나면 다시 그리지 않는다."""
    return st.fragment(run_every=POLL)(fn)


def sync_whole_page() -> None:
    """실행이 끝났거나, 경고가 났거나, ⚠ 표시가 바뀌면 화면 전체를 다시 그린다.

    조각은 사이드바를 다시 그리지 못한다. ⚠와 1초 갱신 여부는 화면 전체를 다시 그려야 바뀐다.
    """
    if AUDIT:  # 사진 전체 점검 중에는 화면 전체를 다시 그리지 않는다 (점검이 끊김). 점검이 끝나면 다시 그린다
        return
    if RUN.running != RUNNING or RUN.alerted != ALERTED or RUN.unseen != st.session_state.badge_drawn:
        st.rerun()


# ---------------------------------------------------------------------------
# ⓪ 실제 날씨 (실제 날씨 메인 화면에서만)
# ---------------------------------------------------------------------------

if MODE == REAL and VIEW == MAIN_VIEW:
    head, refresh = st.columns([5, 1])
    head.subheader("실제 날씨 · 기상청 초단기실황")
    if refresh.button("실제 날씨 새로고침", width="stretch", disabled=AUDIT):
        st.session_state.real_key = datetime.now().isoformat()
    real, place, real_error = get_real_weather(st.session_state.get("real_key", "first"))
    st.caption(f"성남시 가천대학교 ({place or '격자 -'}) · 10분마다 갱신 · 10분 캐시 (측정 버튼은 그 시각에 새로 조회)")
    if real is None:
        st.warning(f"실제 날씨를 가져오지 못했습니다: {real_error}")
    else:
        r = st.columns(4)
        r[0].metric("관측 기준", real["observed_at"])
        r[1].metric("강수형태", real["ptype"])
        r[2].metric("시간당 강수량", real["rn1"])
        r[3].metric("적설 환산", real["snow"])
        st.caption(f"기상청 기준 참고: {real['note']}")

    st.divider()

if RUN is None:
    st.info("기상청 설정이 없어 실제 날씨로 측정할 수 없습니다. 루트 .env의 KMA_API_KEY를 확인하세요.")
    st.stop()

if stale:
    st.warning("시뮬레이션 설정이 바뀌었습니다. 이전 결과(경고·영상·상황 보고)는 숨겼습니다. "
               "사이드바의 '측정 실행'을 누르면 새 설정으로 측정합니다.")
    st.stop()

# ---------------------------------------------------------------------------
# 비디오 판독 화면: 실시간 영상, 판정 프레임·수치, 추이 그래프, 기록 표, 상황 보고, 사례·추천 조치
# ---------------------------------------------------------------------------

if VIEW == VIDEO_VIEW:
    render_run_problems()
    state = RUN.state
    if not state.get("alert"):

        @live
        def video_waiting() -> None:
            sync_whole_page()
            if RUN.running:
                st.info("측정 중입니다. 경고가 나면 여기서 영상 판독이 시작됩니다.")
            else:
                st.info("이번 측정에서는 경고가 없어 영상 판독을 하지 않았습니다.")

        video_waiting()
        st.stop()

    ws = RUN.settings or WEATHER
    video = RUN.video
    source = state.get("video_source") or ws.video_source
    watching = video["status"] == "running"
    head, ctrl, again = st.columns([4, 1, 1])
    head.subheader("🎥 실시간 영상 감시 · 차오르는 높이 (watch_video)")
    if watching and not RUN.stopped and ctrl.button("정지", width="stretch", disabled=AUDIT):
        RUN.stop()
        st.rerun()
    if MODE == SIM and again.button(
        "🔁 다시 보기", width="stretch", disabled=not npu_ready or AUDIT,
        help="영상을 처음부터 다시 재생하고 NPU 판정, 상황 보고, 사례 기반 조치 추천을 처음부터 다시 합니다. "
             "날씨·사진 판정과 경고는 이전 결과를 그대로 쓰고, 영상 설정은 지금 사이드바 값을 따릅니다."
             + ("" if npu_ready else " (NPU를 켜야 쓸 수 있습니다)"),
    ):
        if RUN.running:
            RUN.stop()  # 지금 판독을 멈추고 처음부터 다시
        ws = WEATHER
        replay = GraphRun(replay_state(RUN.state, ws.video_source), edges=RUN.edges, inputs=RUN.inputs,
                          prev_alert=RUN.prev_alert, settings=ws)
        replay_nodes = WeatherNodes(
            None, chat, chat_settings, ws,
            video_monitor_factory=replay.monitor_factory(
                lambda src, ptype, ws=ws: VideoDepthMonitor.from_settings(
                    chat, chat_settings.aux_max_tokens, ws, source=src, ptype=ptype,
                    model=chat_settings.depth_model)
            ),
        )
        replay_app = build_video_graph(replay_nodes, rag_nodes if rag_ready else None)
        replay.start(
            lambda app=replay_app, state=dict(replay.state): stream_traced(
                app, state, metadata={"feature": "dashboard", "mode": "simulation", "replay": True}),
            video_enabled=True, replay=True,
        )
        runs[MODE] = replay
        st.rerun()
    st.caption(video_caption(source, ws))
    left, right = st.columns([3, 2])
    with left:
        if not is_stream(source) and Path(source).is_file():
            # 원본은 브라우저에서 실제 속도로 재생한다. 늦게 열었으면 판독이 진행된 위치부터 재생한다
            st.video(source, autoplay=watching, muted=True,
                     start_time=int(RUN.video_elapsed()) if watching else 0)
            st.caption("원본 영상 (실시간 재생)")
        elif is_stream(source):
            st.caption("스트림은 브라우저에서 바로 재생할 수 없어 판정한 프레임만 보여줍니다.")
        else:
            st.error(f"영상 파일이 없습니다: {source}")
    with right:

        @live
        def video_side() -> None:
            render_video_side(RUN.video, ws)

        video_side()

    @live
    def video_body() -> None:
        sync_whole_page()
        render_video_body(RUN.video, RUN.state)

    video_body()
    st.stop()

# ---------------------------------------------------------------------------
# 메인 화면 ①~③: 판정 결과, 영상 판독 안내, 조치 추천, 사진 판정, 그래프 경로
# ---------------------------------------------------------------------------


@live
def main_results() -> None:
    sync_whole_page()
    state = RUN.state
    render_run_problems()
    render_sim(st.empty(), state)
    render_banner(st.empty(), state)
    render_schedule(st.empty(), state)
    render_video_notice(st.empty(), state)
    render_guide(st.empty(), state)
    render_photo(st.empty(), state)
    render_graph(st.empty(), state)


main_results()

# ---------------------------------------------------------------------------
# ④ 사진 전체 점검 (시뮬레이션 화면에서만)
# ---------------------------------------------------------------------------

if MODE == SIM:
    st.divider()
    st.subheader("사진 전체 점검")
    st.caption("폭우 사진은 물 깊이, 폭설 사진은 눈 깊이로 추정합니다. 사진 한 장당 NPU를 한 번 호출합니다.")
    if st.button("점검 중…" if AUDIT else "전체 사진 추정 실행", disabled=chat is None or AUDIT):
        # 바로 추정하지 않고 '점검 중'을 켜고 다시 그린다 → 이번 실행에서 모든 버튼·입력이 잠긴 채로 추정한다
        st.session_state.audit_running = True
        st.session_state.audit_started = datetime.now()
        st.rerun()
    if AUDIT:
        st.warning("사진 전체 점검 중입니다. 끝날 때까지 버튼과 설정을 바꿀 수 없습니다.")
        try:
            with st.spinner("NPU로 사진을 추정하는 중..."):
                st.session_state.all_rows = estimate_all_images(
                    chat, chat_settings.aux_max_tokens, WEATHER.image_dir
                )
        finally:
            st.session_state.audit_running = False  # 오류가 나도 잠금을 푼다
        st.rerun()

    rows = st.session_state.get("all_rows")
    if rows:
        alerts = sum(1 for r in rows if depth_badge(r["depth_cm"], r["confidence"])[0] == "경고")
        st.markdown(f"**{len(rows)}장 중 경고 {alerts}장**")
        per_row = 4
        for i in range(0, len(rows), per_row):
            cols = st.columns(per_row)
            for col, r in zip(cols, rows[i : i + per_row]):
                with col:
                    st.image(str(r["path"]), width="stretch")
                    text, color = depth_badge(r["depth_cm"], r["confidence"])
                    depth = f"{r['depth_cm']:g}cm" if r["depth_cm"] is not None else "-"
                    st.markdown(
                        f"**{r['folder']}/{r['path'].name}** · {depth} {badge(text, color)}",
                        unsafe_allow_html=True,
                    )
                    st.caption(f"신뢰도 {r['confidence'] or '-'} · {r['reason'] or r['note']}")
    elif chat is None:
        st.info("RNGD 설정이 없어 사진 전체 점검을 할 수 없습니다.")
    else:
        st.info("버튼을 누르면 모든 사진의 깊이를 추정해 한눈에 보여줍니다.")
