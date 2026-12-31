"""대시보드 도우미 (Streamlit 없이 테스트할 수 있는 순수 함수와 시뮬레이션 객체).

- SimulatedWeather: 사용자가 고른 강수형태·강수량을 기상청 클라이언트와 같은 모양으로 돌려준다.
- FixedImageChoice: WeatherNodes의 rng 자리에 넣어 특정 사진을 고르게 한다 (preciguard 수정 없이).
- verdict_view / depth_badge / graph_dot: 그래프 결과를 화면 표시용 값으로 바꾼다.
- schedule_view / monitor_schedule_view: 앞으로의 조회 일정 4회 (첫 회는 정해진 시각, 나머지는 예상).
- replay_state: '다시 보기'용 시작 State (경고까지의 결과는 두고 영상 감시 이후 결과만 지움).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

from preciguard import tracing
from preciguard.cases import case_id, rule_kind, short_source, split_final_answer
from preciguard.situation import situation_text
from preciguard.prompts import build_depth_messages
from preciguard.config import WeatherSettings
from preciguard.weather import (
    ALERT,
    IMAGE_EXTENSIONS,
    Level,
    WeatherObservation,
    align_to_data_minute,
    depth_level,
    ncst_base,
    next_slot,
    parse_depth,
    upcoming_checks,
)

# 화면의 강수형태 선택지 → 초단기실황 PTY 코드
PTY_OPTIONS: dict[str, int] = {"맑음": 0, "비": 1, "눈": 3, "진눈깨비": 2}
PTYPE_LABEL = {"rain": "비", "snow": "눈", "mixed": "진눈깨비", "none": "맑음"}
JUDGED_BY_LABEL = {
    "kma": "기상청 강수량 (40mm 이상)",
    "image": "사진 깊이 추정 (NPU)",
    "kma_fallback": "기상청 기준표 (사진 판정 불가)",
}

COLORS = {"alert": "#d93025", "watch": "#f29900", "normal": "#188038", "error": "#5f6368"}


# ---------------------------------------------------------------------------
# 시뮬레이션
# ---------------------------------------------------------------------------


@dataclass
class SimulatedWeather:
    """KmaClient 대신 쓰는 시뮬레이션 날씨. fetch(now)는 now 기준 초단기실황 정시를 관측 시각으로 쓴다."""

    pty: int
    rn1_mm: float

    def fetch(self, now: datetime) -> WeatherObservation:
        rn1 = self.rn1_mm if self.pty else 0.0
        return WeatherObservation(observed_at=ncst_base(now), pty=self.pty, rn1_mm=rn1)


class FixedImageChoice:
    """random.Random처럼 choice()만 제공한다. 지정한 파일 이름이 있으면 그것을, 없으면 무작위."""

    def __init__(self, name: str | None, rng: random.Random | None = None) -> None:
        self.name = name
        self.rng = rng or random.Random()

    def choice(self, files: list[Path]) -> Path:
        for f in files:
            if f.name == self.name:
                return f
        return self.rng.choice(files)


def mask_key(text: str, key: str) -> str:
    """오류 문구에서 기상청 키(원문·URL 인코딩)를 가린다."""
    from urllib.parse import quote, quote_plus

    for secret in sorted({key, quote(key, safe=""), quote_plus(key)} - {""}, key=len, reverse=True):
        text = text.replace(secret, "***")
    return text


def real_weather_view(obs: WeatherObservation, snow_ratio: float = 1.0) -> dict[str, str]:
    """실제 초단기실황을 화면 표시용 문구로. 판정은 기상청 기준(40mm·기준표)만 참고로 보여준다."""
    from preciguard.weather import KMA_ALERT_MM, kma_table_level, precip_type

    ptype = precip_type(obs.pty)
    snow = obs.rn1_mm * snow_ratio if ptype in ("snow", "mixed") else 0.0
    if ptype == "none":
        note = "강수 없음 → 정시 측정"
    elif obs.rn1_mm >= KMA_ALERT_MM:
        note = f"{KMA_ALERT_MM:g}mm 이상 → 경고 (activate live CCTV)"
    else:
        level = kma_table_level(ptype, obs.rn1_mm, snow)
        table = "경고" if level == ALERT else f"{interval_text(level)} 간격"
        note = f"{KMA_ALERT_MM:g}mm 미만 → 사진 판정 필요 (기상청 기준표로는 {table})"
    return {
        "observed_at": obs.observed_at.strftime("%m-%d %H:%M"),
        "ptype": PTYPE_LABEL[ptype],
        "rn1": f"{obs.rn1_mm:g} mm",
        "snow": f"{snow:g} cm" if ptype in ("snow", "mixed") else "-",
        "note": note,
    }


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


# ---------------------------------------------------------------------------
# 표시용 변환
# ---------------------------------------------------------------------------


def interval_text(minutes: int | None) -> str:
    if minutes is None:
        return "정시"
    if minutes % 60 == 0:
        return f"{minutes // 60}시간"
    return f"{minutes}분"


def verdict_view(state: dict[str, Any]) -> dict[str, str]:
    """판정 배너: kind(alert|watch|normal|error), title, detail, color."""
    nxt = state.get("next_check_at")
    nxt_text = nxt.strftime("%m-%d %H:%M") if isinstance(nxt, datetime) else "-"
    judged = JUDGED_BY_LABEL.get(state.get("judged_by", ""), "-")

    if state.get("alert"):
        kind, title = "alert", f"⚠ {state.get('alert_message') or 'activate live CCTV'}"
        detail = f"경고 원인: {state.get('alert_reason') or '-'} · 다음 측정 {nxt_text}"
    elif state.get("error"):
        kind, title = "error", "기상 데이터 수신 실패"
        detail = f"{state['error']} · 재시도 {nxt_text}"
    elif state.get("interval_min"):
        kind = "watch"
        title = f"주의 · {interval_text(state['interval_min'])} 간격 측정"
        detail = f"판정 근거: {judged} · 다음 측정 {nxt_text}"
    else:
        kind, title = "normal", "정상 · 정시 측정"
        detail = (
            f"판정 근거: {judged} · 다음 측정 {nxt_text}"
            if state.get("judged_by")
            else f"강수 없음 · 다음 측정 {nxt_text}"
        )
    return {"kind": kind, "title": title, "detail": detail, "color": COLORS[kind]}


def alert_brief(state: dict[str, Any] | None) -> dict[str, Any] | None:
    """경고였던 측정의 요약 (다음 측정에서 해제를 알릴 때 쓴다). 경고가 아니면 None."""
    if not state or not state.get("alert"):
        return None
    return {"alert_reason": state.get("alert_reason") or "-", "checked_at": state.get("checked_at")}


def carry_prev_alert(prev_state: dict[str, Any] | None, prev_prev_alert: dict[str, Any] | None) -> dict[str, Any] | None:
    """새 측정에 넘길 '직전 경고' 요약. 직전 측정이 관측 오류였으면 그 앞의 경고 요약을 이어받는다
    (경고 → 오류 → 정상이어도 정상 측정에서 해제를 알린다)."""
    if prev_state is None:
        return None
    return alert_brief(prev_state) or (prev_prev_alert if prev_state.get("error") else None)


def release_view(prev_alert: dict[str, Any] | None, state: dict[str, Any]) -> dict[str, str] | None:
    """직전 측정이 경고였고 이번 측정이 끝까지 경고 없이 끝났으면 '경고 해제' 배너 정보.

    이번 측정이 관측 오류면 날씨를 알 수 없어 해제로 보지 않는다. 실행 중(다음 측정 시각 없음)이면 None.
    """
    if not prev_alert or state.get("alert") or state.get("error") or not state.get("next_check_at"):
        return None
    when = prev_alert.get("checked_at")
    when_text = when.strftime("%m-%d %H:%M") if isinstance(when, datetime) else "-"
    ptype = state.get("precip_type", "none")
    now_text = "맑음" if ptype == "none" else f"{PTYPE_LABEL.get(ptype, '-')} {state.get('rn1_mm', 0):g}mm"
    level = "정시 측정" if not state.get("interval_min") else f"{interval_text(state['interval_min'])} 간격 측정"
    return {
        "title": "✅ 경고 해제",
        "detail": f"이전 경고: {prev_alert['alert_reason']} ({when_text} 측정) → 이번 측정: {now_text}, {level}",
        "color": COLORS["normal"],
    }


def depth_badge(depth_cm: float | None, confidence: str | None) -> tuple[str, str]:
    """사진 한 장의 판정 배지: (문구, 색)."""
    if depth_cm is None:
        return "추정 실패", COLORS["error"]
    if confidence == "낮음":
        return "신뢰도 낮음 → 기상청 기준표", COLORS["error"]
    level = depth_level(depth_cm)
    if level == ALERT:
        return "경고", COLORS["alert"]
    if level is None:
        return "정상", COLORS["normal"]
    return f"{interval_text(level)} 간격", COLORS["watch"]


def depth_bar_html(depth_cm: float | None, threshold: float = 4.0, scale: float = 12.0) -> str:
    """추정 깊이 막대 + 4cm 기준선 (HTML)."""
    depth = depth_cm or 0.0
    pct = min(depth / scale, 1.0) * 100
    th = threshold / scale * 100
    color = COLORS["alert"] if depth >= threshold else COLORS["watch"] if depth >= 1 else COLORS["normal"]
    return (
        '<div style="position:relative;height:22px;background:#eceff1;border-radius:6px;">'
        f'<div style="width:{pct:.1f}%;height:100%;background:{color};border-radius:6px;"></div>'
        f'<div style="position:absolute;left:{th:.1f}%;top:-4px;bottom:-4px;width:2px;background:#202124;"></div>'
        f'<div style="position:absolute;left:{th:.1f}%;top:24px;font-size:12px;transform:translateX(-50%);">'
        f"경고 {threshold:g}cm</div></div>"
        f'<div style="display:flex;justify-content:space-between;font-size:11px;color:#5f6368;margin-top:16px;">'
        f"<span>0cm</span><span>{scale:g}cm+</span></div>"
    )


def graph_dot(edges: Iterable[tuple[str, str, bool]], route: list[str]) -> str:
    """그래프 그림(DOT). 이번 측정에서 지나간 노드와 선을 강조한다.

    edges: (출발, 도착, 조건부 여부). 컴파일된 그래프의 get_graph().edges에서 만든다.
    """
    path = ["__start__", *route, "__end__"]
    visited = set(path)
    walked = set(zip(path, path[1:]))
    edges = list(edges)
    nodes: list[str] = []
    for a, b, _ in edges:
        for n in (a, b):
            if n not in nodes:
                nodes.append(n)

    lines = [
        "digraph G {",
        "  rankdir=LR;",
        '  node [shape=box, style="rounded,filled", fontname="Malgun Gothic", fontsize=11];',
        '  edge [fontname="Malgun Gothic", fontsize=9];',
    ]
    for n in nodes:
        label = {"__start__": "START", "__end__": "END"}.get(n, n)
        if n == "alert" and n in visited:
            fill, font = COLORS["alert"], "white"
        elif n in visited:
            fill, font = "#1a73e8", "white"
        else:
            fill, font = "#f1f3f4", "#9aa0a6"
        lines.append(f'  "{n}" [label="{label}", fillcolor="{fill}", fontcolor="{font}", color="{fill}"];')
    for a, b, conditional in edges:
        if (a, b) in walked:
            attrs = 'color="#1a73e8", penwidth=2.5'
        else:
            attrs = 'color="#dadce0"'
        if conditional:
            attrs += ", style=dashed"
        lines.append(f'  "{a}" -> "{b}" [{attrs}];')
    lines.append("}")
    return "\n".join(lines)


def graph_edges(app: Any) -> list[tuple[str, str, bool]]:
    return [(e.source, e.target, bool(e.conditional)) for e in app.get_graph().edges]


# ---------------------------------------------------------------------------
# 경고 뒤 영상 감시
# ---------------------------------------------------------------------------

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def list_videos(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)


def video_metrics(sample: Any, alert_sec: float, threshold: float = 4.0) -> dict[str, Any]:
    """최신 판정을 화면 숫자로: 현재(중앙값)·직전 대비·상승 속도·기준 대비·기준 이상 지속·원래 값·지연."""
    smoothed = sample.smoothed_cm
    delta = sample.delta_cm
    rate = sample.rate_cm_per_min
    gap = sample.to_threshold_cm
    if gap is None:
        gap_text = "-"
    elif gap > 0:
        gap_text = f"{gap:.1f} cm 남음"
    else:
        gap_text = f"{-gap:.1f} cm 초과"
    raw = f"{sample.depth_cm:g} cm" if sample.depth_cm is not None else "-"
    return {
        "current": f"{smoothed:.1f} cm" if smoothed is not None else "-",
        "delta": f"{delta:+.1f} cm" if delta is not None else None,
        "rate": f"{rate:+.2f} cm/분" if rate is not None else "-",
        "gap": gap_text,
        "over": f"{sample.over_sec:.1f} / {alert_sec:g}초",
        "latency": f"{sample.latency_sec:.1f}초" if sample.latency_sec is not None else "-",
        "raw": raw,
        "trend": ("▲ 상승" if delta > 0 else "▼ 하강" if delta < 0 else "― 유지") if delta is not None else "-",
        "kind": "alert" if sample.alert else (
            "alert" if smoothed is not None and smoothed >= threshold else
            "watch" if smoothed is not None and smoothed >= 1 else
            "normal" if smoothed is not None else "error"
        ),
    }


def video_chart_data(samples: Iterable[Any], threshold: float = 4.0) -> dict[str, list]:
    """추이 그래프용 열: 영상 시간, 원래 추정, 중앙값, 기준선. 쓸 수 없는 값은 None(빈칸)."""
    samples = list(samples)
    return {
        "영상 시간(초)": [round(s.t_sec, 1) for s in samples],
        "원래 추정(cm)": [s.depth_cm if s.used else None for s in samples],
        "중앙값(cm)": [s.smoothed_cm for s in samples],
        f"기준 {threshold:g}cm": [threshold for _ in samples],
    }


def video_status_text(status: str, state: dict[str, Any], n_samples: int, skipped: int) -> tuple[str, str]:
    """영상 감시 상태 문구와 종류(caption|warn|error). status는 화면 상태 또는 State의 video_status."""
    if status == "running":
        text, kind = "감시 중 (watch_video)", "caption"
    elif status == "confirmed":
        t = state.get("video_confirmed_at")
        when = f" (영상 {t:.1f}초)" if t is not None else ""
        text, kind = f"침수 확인{when} → 감시를 멈추고 상황 보고(describe_scene)로 넘어갔습니다.", "caption"
    elif status == "not_confirmed":
        text, kind = f"침수 미확인: {state.get('video_note') or '-'}", "warn"
    elif status == "error":
        text, kind = state.get("video_note") or "영상 감시 오류", "error"
    elif status == "skipped":
        text, kind = "NPU를 쓸 수 없어 영상 판정을 하지 않았습니다 (사이드바 'NPU 사용' 확인).", "warn"
    elif status == "stopped":
        text, kind = "감시가 중단되었습니다 (정지 버튼). 다시 보려면 '측정 실행'을 누르세요.", "warn"
    else:
        text, kind = "", "caption"
    if n_samples:
        text += f" · 판정 {n_samples}장"
    if skipped:
        text += f" · NPU가 바빠 건너뛴 프레임 {skipped}장"
    return text, kind


VIDEO_NAV = "🎥 비디오 판독"
VIDEO_UNSEEN_MARK = "⚠"


def video_nav_label(unseen: bool) -> str:
    """사이드바 '비디오 판독' 버튼 문구. 아직 확인하지 않은 영상 판독이 있으면 경고 표시를 붙인다."""
    return f"{VIDEO_NAV} {VIDEO_UNSEEN_MARK}" if unseen else VIDEO_NAV


def video_notice(state: dict[str, Any], video_enabled: bool, status_text: str) -> str:
    """메인 화면에서 영상 자리에 띄우는 안내. 경고가 아니면 빈 문자열."""
    if not state.get("alert"):
        return ""
    if not video_enabled:
        return "NPU를 쓰지 않아 영상 판독을 하지 않았습니다 (사이드바 'NPU 사용' 확인)."
    tail = f" · {status_text}" if status_text else ""
    return f"🎥 경고로 영상 판독으로 넘어갔습니다{tail}. 사이드바 '{VIDEO_NAV}'에서 영상과 상황 보고를 확인하세요."


def scene_report_markdown(report: str) -> str:
    """상황 보고 텍스트를 화면용 마크다운으로: [제목] 줄은 굵은 소제목, 나머지 줄바꿈은 유지."""
    out = []
    for line in report.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            out.append(f"\n**{stripped}**\n")
        elif stripped.startswith(("- ", "* ")):
            out.append(stripped)
        elif stripped:
            out.append(stripped + "  ")  # 마크다운 줄바꿈
        else:
            out.append("")
    return "\n".join(out).strip()


def case_rows(docs: Iterable[Any]) -> list[dict[str, Any]]:
    """검색 사례 → 화면 표 행 (사례 번호·강수·유사도·상황·대응·출처)."""
    rows = []
    for d in docs:
        m = getattr(d, "metadata", {}) or {}
        rows.append({
            "사례": case_id(d),
            "강수": PTYPE_LABEL.get(m.get("precip_type"), m.get("precip_type") or "-"),
            "유사도": round(getattr(d, "similarity", 0.0), 3),
            "상황": getattr(d, "content", ""),
            "대응": m.get("response", ""),
            "출처": short_source(m.get("source", "")),
        })
    return rows


def rule_rows(docs: Iterable[Any]) -> list[dict[str, Any]]:
    """검색 규정·지침 → 화면 표 행 (규정 번호·구분·유사도·내용·적용 범위·출처)."""
    rows = []
    for d in docs:
        m = getattr(d, "metadata", {}) or {}
        scope = str(m.get("scope") or "").split(" · ", 1)
        rows.append({
            "규정": case_id(d),
            "구분": rule_kind(d) or "-",
            "유사도": round(getattr(d, "similarity", 0.0), 3),
            "내용": getattr(d, "content", ""),
            "적용 범위": scope[1].strip() if len(scope) > 1 else "",
            "출처": short_source(m.get("source", "")),
        })
    return rows


def guide_view(state: dict[str, Any]) -> dict[str, Any] | None:
    """사례 기반 조치 추천 화면 값. 사례 검색이 끝나지 않았으면(retrieve 전) None.

    status: running(진행 중) | ok(사례·규정 + 추천) | error(검색 오류)
    ok여도 추천 생성에 실패했으면 recommendation 자리에 오류 문장, recommend_error에 이유가 있다 (사례는 보여준다).
    unsourced: 기준을 넘는 사례·규정이 없어 출처 없이 만든 권고. rejected: 유사도 미달로 버린 문서.
    """
    route = state.get("route") or []
    if "retrieve" not in route:
        return None
    docs = list(state.get("documents") or [])
    view: dict[str, Any] = {
        "status": "running",
        "situation": state.get("question") or situation_text(state),
        "cases": case_rows(docs),
        "rules": rule_rows(state.get("rules") or []),
        "rejected": [{"번호": r["doc_id"], "종류": "사례" if r["kind"] == "case" else "규정", "유사도": r["similarity"]}
                     for r in state.get("rejected") or []],
        "unsourced": bool(state.get("no_evidence")),
        "unsourced_items": state.get("unsourced_items") or 0,
        "recommendation": "",
        "message": "",
        "caption": "",
        "recommend_error": state.get("recommend_error") or "",
    }
    final = state.get("final_answer")
    if not final:
        return view

    parts = [f"검색 문장: {state.get('search_query') or '-'}"]
    if state.get("top_similarity") is not None:
        parts.append(f"최고 유사도 {state['top_similarity']:.2f}")
    view["caption"] = " · ".join(parts)

    if "guide_fallback" in route:
        view.update(status="error", message=f"{final} ({state.get('rag_error') or '검색 오류'})")
    else:
        _, recommendation = split_final_answer(final)
        view.update(status="ok", recommendation=scene_report_markdown(recommendation))
    return view


def video_table_rows(samples: Iterable[Any]) -> list[dict[str, Any]]:
    rows = []
    for s in samples:
        rows.append({
            "영상 시간(초)": round(s.t_sec, 1),
            "원래 추정(cm)": s.depth_cm,
            "신뢰도": s.confidence or "-",
            "중앙값(cm)": None if s.smoothed_cm is None else round(s.smoothed_cm, 2),
            "직전 대비(cm)": None if s.delta_cm is None else round(s.delta_cm, 2),
            "속도(cm/분)": None if s.rate_cm_per_min is None else round(s.rate_cm_per_min, 2),
            "기준 이상(초)": round(s.over_sec, 1),
            "영상 경고": "경고" if s.alert else "",
            "NPU(초)": None if s.npu_seconds is None else round(s.npu_seconds, 2),
            "지연(초)": None if s.latency_sec is None else round(s.latency_sec, 2),
            "비고": s.note or s.reason,
        })
    return rows


# ---------------------------------------------------------------------------
# 사진 전체 점검 (NPU)
# ---------------------------------------------------------------------------


def estimate_image(chat: Any, max_tokens: int, path: Path, ptype: str) -> dict[str, Any]:
    """사진 한 장 깊이 추정. 실패해도 예외를 내지 않고 note에 적는다."""
    row: dict[str, Any] = {"path": path, "ptype": ptype, "depth_cm": None, "confidence": None,
                           "reason": "", "note": "", "seconds": None}
    try:
        result = chat.complete(
            build_depth_messages(ptype, path, path.name), max_tokens=max_tokens, reasoning=False,
            trace_name="estimate-photo-depth",
        )
    except Exception as exc:  # 키·주소가 섞일 수 있어 예외 종류만 남긴다
        row["note"] = f"NPU 오류: {type(exc).__name__}"
        return row
    row["seconds"] = result.total_time
    parsed = parse_depth(result.content)
    if parsed is None:
        row["note"] = "응답을 읽을 수 없음"
        return row
    row.update(depth_cm=parsed["depth_cm"], confidence=parsed["confidence"], reason=parsed["reason"])
    return row


def estimate_all_images(chat: Any, max_tokens: int, image_dir: Path) -> list[dict[str, Any]]:
    """폭우(비로 추정)·폭설(눈으로 추정) 폴더의 모든 사진을 추정한다. 트레이싱이 켜져 있으면 trace 하나로 묶는다."""
    rows = []
    with tracing.trace_run("audit-all-photos", metadata={"feature": "photo-audit"}) as root:
        for folder, ptype in (("폭우", "rain"), ("폭설", "snow")):
            for path in list_images(Path(image_dir) / folder):
                row = estimate_image(chat, max_tokens, path, ptype)
                row["folder"] = folder
                rows.append(row)
        root.update(output=[{"photo": f"{r['folder']}/{r['path'].name}", "depth_cm": r["depth_cm"],
                             "confidence": r["confidence"], "note": r["note"]} for r in rows])
    return rows


# ---------------------------------------------------------------------------
# 사이드바: 자동 감시 (scripts/weather_monitor.py 상태·기록)
# ---------------------------------------------------------------------------

LEVEL_TEXT = {"normal": "정상 · 정시 측정", "alert": "경고"}


def level_text(level: str | None) -> str:
    if not level:
        return "-"
    if level in LEVEL_TEXT:
        return LEVEL_TEXT[level]
    if level.endswith("m") and level[:-1].isdigit():
        return f"주의 · {interval_text(int(level[:-1]))} 간격"
    return level


# '다시 보기'에서 다시 실행하는 노드와 그 노드들이 채우는 값
REPLAY_NODES = ("watch_video", "describe_scene", "retrieve", "generate", "finalize", "guide_fallback")
REPLAY_KEYS = (
    "video_status", "video_confirmed", "video_confirmed_at", "video_depth_cm", "video_max_depth_cm",
    "video_rate_cm_per_min", "video_samples", "video_skipped", "video_note",
    "scene_frame", "scene_report", "scene_source", "scene_note",
    "top_similarity", "rejected", "answer", "reasoning", "finish_reason", "final_answer", "no_evidence",
    "unsourced_items",
    "recommend_error", "rag_error",
)


MAIL_KIND_TEXT = {"alert_started": "경고 발생", "alert_result": "판독 결과", "release": "경고 해제"}


def mail_line(mails: Iterable[Any], sending: bool = False) -> str:
    """이번 측정에서 보낸 메일 한 줄. 예: '📧 [시험] 메일 · 경고 발생 ✅ · 판독 결과 ❌(SMTPAuthenticationError)'."""
    items = [f"{MAIL_KIND_TEXT.get(m.kind, m.kind)} " + ("✅" if m.ok else f"❌({m.error or '실패'})") for m in mails]
    if sending:
        items.append("보내는 중…")
    return " · ".join(items)


def replay_state(state: dict[str, Any], video_source: str) -> dict[str, Any]:
    """'다시 보기' 시작 State: 경고까지의 결과(관측·판정·사진·경고)는 그대로 두고, 영상 감시 이후 값과
    그 노드들의 경로·시간·LLM 기록만 지운다. 감시할 영상은 video_source로 바꾼다."""
    out = {k: v for k, v in state.items() if k not in REPLAY_KEYS}
    out.update(question="", search_query="", documents=[], rules=[], video_source=video_source)
    out["route"] = [n for n in state.get("route", []) if n not in REPLAY_NODES]
    out["timings"] = [t for t in state.get("timings", []) if t.get("node") not in REPLAY_NODES]
    out["llm_calls"] = [c for c in state.get("llm_calls", []) if c.get("node") not in REPLAY_NODES]
    return out


def _step_reason(prev: datetime, at: datetime, level: Level, error: bool, settings: WeatherSettings) -> str:
    """prev 다음 측정이 at인 이유: 재시도 / 경고 1시간 / 주의 간격 / 정시."""
    if error:
        return f"재시도 {settings.error_retry_minutes}분"
    if level is not None:
        minutes = settings.alert_recheck_minutes if level == ALERT else int(level)
        if at == align_to_data_minute(prev, prev + timedelta(minutes=minutes), settings.data_minute):
            return f"경고 {interval_text(minutes)}" if level == ALERT else f"{interval_text(minutes)} 간격"
    return "정시"


def schedule_state_text(level: Level, error: bool, settings: WeatherSettings) -> str:
    if error:
        return f"조회 오류 · {settings.error_retry_minutes}분 뒤 재시도"
    if level == ALERT:
        return f"경고 · {interval_text(settings.alert_recheck_minutes)}마다 다시 측정"
    if level is not None:
        return f"주의 · {interval_text(int(level))} 간격"
    return "정상 · 정시 조회"


def upcoming_view(first: datetime | None, level: Level, error: bool, settings: WeatherSettings,
                  now: datetime, first_label: str, n: int = 4) -> dict[str, Any] | None:
    """앞으로의 조회 일정 n회. 첫 회는 first_label(정해진 시각), 나머지는 지금 판정이 이어질 때의 예상."""
    times = upcoming_checks(first, level, settings, n, error=error)
    if not times:
        return None
    items = []
    for i, at in enumerate(times):
        reason = first_label if i == 0 else "예상 · " + _step_reason(times[i - 1], at, level, error, settings)
        items.append({"at": at, "time": at.strftime("%m-%d %H:%M"), "reason": reason,
                      "left": remaining_text(at, now)})
    return {"state": schedule_state_text(level, error, settings), "items": items}


def schedule_view(state: dict[str, Any], settings: WeatherSettings, now: datetime,
                  n: int = 4) -> dict[str, Any] | None:
    """그래프 결과(State)의 조회 일정. 경고면 경고 간격, 관측 오류면 재시도, 아니면 interval_min(없으면 정시)."""
    error = bool(state.get("error"))
    level: Level = ALERT if state.get("alert") else (None if error else state.get("interval_min"))
    return upcoming_view(state.get("next_check_at"), level, error, settings, now, "그래프가 정함", n)


def _level_from_text(text: str | None) -> Level:
    """기록의 level 문자열("alert" | "60m" | "normal") → 판정 값."""
    if text == "alert":
        return ALERT
    if text and text.endswith("m") and text[:-1].isdigit():
        return int(text[:-1])
    return None


def monitor_schedule_view(status: dict[str, Any] | None, settings: WeatherSettings, now: datetime,
                          n: int = 4) -> dict[str, Any] | None:
    """자동 감시 상태 파일의 조회 일정 (다음 조회 시각 + 마지막 판정). 다음 조회가 없으면 None."""
    if not status:
        return None
    error = bool(status.get("last_error"))
    level: Level = ALERT if status.get("last_alert") else (None if error else _level_from_text(status.get("last_level")))
    return upcoming_view(_t(status.get("next_check_at")), level, error, settings, now, "자동 감시가 정함", n)


def remaining_text(target: datetime | None, now: datetime) -> str:
    """'2시간 58분 후' / '3분 후' / '곧' / '12분 지남'."""
    if target is None:
        return "-"
    minutes = int((target - now).total_seconds() // 60)
    if minutes < 0:
        return f"{-minutes}분 지남"
    if minutes == 0:
        return "곧"
    h, m = divmod(minutes, 60)
    return (f"{h}시간 {m}분 후" if m else f"{h}시간 후") if h else f"{m}분 후"


def _t(value: Any) -> datetime | None:
    from preciguard.monitor import parse_time

    return parse_time(value)


def _hm(value: Any, with_date: bool = True) -> str:
    t = _t(value)
    if t is None:
        return "-"
    return t.strftime("%m-%d %H:%M" if with_date else "%H:%M")


def monitor_view(status: dict[str, Any] | None, records: list[dict[str, Any]], now: datetime,
                 heartbeat_sec: float = 60.0, measure_timeout_min: float = 15.0) -> dict[str, Any]:
    """자동 감시 창에 보여줄 값.

    실행 여부: 상태 파일의 updated_at이 최근이면 실행 중으로 본다
    (대기 중엔 heartbeat_sec마다 갱신, 측정 중엔 영상 감시로 길어질 수 있어 measure_timeout_min까지 기다림).
    """
    guide = next((r for r in reversed(records) if r.get("final_answer")), None)
    guide_view_ = {"checked": _hm(guide.get("checked_at")), "text": guide["final_answer"]} if guide else None
    if not status:
        return {"running": False, "state": "⚪ 꺼짐", "last_checked": "-", "last_observed": "-",
                "next": "-", "next_in": "-", "verdict": "-", "rows": [], "guide": guide_view_}
    updated = _t(status.get("updated_at"))
    age = (now - updated).total_seconds() if updated else float("inf")
    state = status.get("state")
    if state == "stopped":
        running, text = False, f"⚪ 꺼짐 (종료 {_hm(updated)})"
    elif state == "measuring" and age <= measure_timeout_min * 60:
        running, text = True, "🟢 측정 중"
    elif state in ("waiting", "starting") and age <= heartbeat_sec * 3:
        running, text = True, "🟢 실행 중 · 다음 조회 대기"
    else:
        running, text = False, f"🟠 응답 없음 (마지막 신호 {_hm(updated)})"

    if status.get("last_error"):
        verdict = f"관측 오류: {status['last_error']}"
    elif status.get("last_alert"):
        verdict = "⚠ 경고"
    else:
        verdict = level_text(status.get("last_level"))
    event = {"alert": " · 경고 발생", "alert_continue": " · 경고 지속", "release": " · ✅ 경고 해제"}.get(
        status.get("last_event") or "", "")
    nxt = _t(status.get("next_check_at"))
    rows = []
    for r in reversed(records):
        rows.append({
            "조회": _hm(r.get("checked_at")),
            "관측 기준": _hm(r.get("observed_at"), with_date=False),
            "강수": "오류" if r.get("error") else
                    f"{PTYPE_LABEL.get(r.get('precip_type', 'none'), '-')} {r.get('rn1_mm') or 0:g}mm",
            "판정": "경고" if r.get("alert") else level_text(r.get("level")),
            "이벤트": {"alert": "경고 발생", "alert_continue": "경고 지속", "release": "경고 해제"}.get(
                r.get("event") or "", ""),
            "다음 조회": _hm(r.get("next_check_at")),
        })
    return {
        "running": running,
        "state": text,
        "last_checked": _hm(status.get("last_checked_at")),
        "last_observed": _hm(status.get("last_observed_at")),
        "next": _hm(nxt) if running else f"{_hm(nxt)} (감시 꺼짐)",
        "next_in": remaining_text(nxt, now) if running and nxt else "-",
        "verdict": verdict + event,
        "rows": rows,
        "guide": guide_view_,  # 가장 최근 조치 추천 {"checked", "text"} 또는 None
    }
