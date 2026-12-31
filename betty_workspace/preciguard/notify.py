"""담당자 메일 알림 (SMTP). 자동 감시(monitor.WeatherMonitor)와 대시보드(test_frontend/runner.GraphRun)가 부른다.
대시보드는 경고 발생·판독 결과·경고 해제만 보내고, 시뮬레이션 메일은 test_tag로 제목에 [시험]을 붙인다.

보내는 메일:
1. 경고 발생 (즉시): 그래프가 경고를 내자마자, 영상 판독 전. 강수량·경고 근거.
2. 판독 결과: 측정이 끝난 뒤. 영상 판정, 상황 보고, 비슷한 사례·관련 규정과 추천 조치, 침수 확인 화면(JPEG) 첨부.
3. 경고 해제: 경고였다가 정상이 되면.
4. 시스템 오류: 연결·시스템 오류(기상청 관측, NPU 호출, 영상 감시, 사례 검색, 그래프 실행 예외).
   Langfuse trace id와 링크를 함께 보낸다. 같은 종류의 오류는 한 번만 보내고, 그 오류가 없는 측정이
   나오면 '보냄' 표시만 지운다 (복구 메일은 보내지 않음).
경고 지속 중에는 보내지 않는다.

설정 (루트 .env): ALERT_SMTP_USERNAME, ALERT_SMTP_PASSWORD, ALERT_EMAIL_TO(쉼표로 여러 명)가 모두 있어야 켜진다.
선택: ALERT_SMTP_HOST(기본 smtp.gmail.com), ALERT_SMTP_PORT(기본 587, STARTTLS / 465면 SSL).
Gmail은 계정 비밀번호가 아니라 앱 비밀번호를 쓴다.

메일 전송이 실패해도 감시는 멈추지 않는다. 결과(MailResult)를 기록에 남긴다.
메일 본문의 오류 문구는 노드가 이미 키·주소를 가린 것이고, 여기서 한 번 더 가린다.
"""

from __future__ import annotations

import os
import smtplib
import ssl
from dataclasses import dataclass, field
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from dotenv import load_dotenv

from .cases import split_final_answer
from .config import find_dotenv_upward
from .tracing import mask_text, secret_values

PREFIX = "[PreciGuard]"
TEST_TAG = "[시험]"
TEST_NOTICE = "※ 대시보드 시뮬레이션 시험 메일입니다. 실제 상황이 아닙니다."
PTYPE_TEXT = {"rain": "비", "snow": "눈", "mixed": "진눈깨비", "none": "맑음"}
VIDEO_TEXT = {
    "confirmed": "침수 확인",
    "not_confirmed": "침수 미확인",
    "error": "영상 감시 오류",
    "skipped": "영상 판정 안 함 (NPU 없음)",
}

# 오류 종류 (같은 종류는 한 번만 알림)
ERR_WEATHER = "weather-api"  # 기상청 관측 실패
ERR_NPU = "npu"  # NPU(채팅) 호출 예외
ERR_VIDEO = "video"  # 영상 감시 오류 (영상 열기 실패 등)
ERR_CASE_SEARCH = "case-search"  # 사례 검색(임베딩·Chroma) 실패
ERR_GRAPH = "graph"  # 노드 밖 그래프 실행 예외
ERROR_TEXT = {
    ERR_WEATHER: "기상청 관측 실패",
    ERR_NPU: "NPU 호출 실패",
    ERR_VIDEO: "영상 감시 오류",
    ERR_CASE_SEARCH: "사례 검색 실패",
    ERR_GRAPH: "그래프 실행 오류",
}
NPU_ERROR_PREFIX = "NPU 오류: "


# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MailSettings:
    username: str
    password: str = field(repr=False)
    to: tuple[str, ...]
    host: str = "smtp.gmail.com"
    port: int = 587
    timeout: float = 20.0

    @property
    def sender(self) -> str:
        return self.username


def load_mail_settings(env: Mapping[str, str] | None = None) -> MailSettings | None:
    """루트 .env의 메일 설정. 세 값 중 하나라도 없으면 None (메일 끔)."""
    if env is None:
        path = find_dotenv_upward()
        if path is not None:
            load_dotenv(path, override=False)
        env = os.environ
    username = (env.get("ALERT_SMTP_USERNAME") or "").strip()
    password = (env.get("ALERT_SMTP_PASSWORD") or "").strip()
    to = tuple(a.strip() for a in (env.get("ALERT_EMAIL_TO") or "").split(",") if a.strip())
    if not (username and password and to):
        return None
    port_text = (env.get("ALERT_SMTP_PORT") or "").strip()
    return MailSettings(
        username=username,
        password=password,
        to=to,
        host=(env.get("ALERT_SMTP_HOST") or "").strip() or "smtp.gmail.com",
        port=int(port_text) if port_text.isdigit() else 587,
    )


# ---------------------------------------------------------------------------
# 보내기
# ---------------------------------------------------------------------------


class Sender(Protocol):
    def send(self, message: EmailMessage) -> None: ...


class SmtpSender:
    """실제 SMTP 전송. 587은 STARTTLS, 465는 SSL. 서버 인증서를 검증한다 (가짜 서버에 비밀번호를 보내지 않게)."""

    def __init__(self, settings: MailSettings, smtp_factory: Callable[..., Any] | None = None) -> None:
        self.settings = settings
        self.smtp_factory = smtp_factory

    def send(self, message: EmailMessage) -> None:
        s = self.settings
        context = ssl.create_default_context()
        if self.smtp_factory is not None:
            smtp_cm = self.smtp_factory(s.host, s.port, timeout=s.timeout)
        elif s.port == 465:
            smtp_cm = smtplib.SMTP_SSL(s.host, s.port, timeout=s.timeout, context=context)
        else:
            smtp_cm = smtplib.SMTP(s.host, s.port, timeout=s.timeout)
        with smtp_cm as smtp:
            if s.port != 465:
                smtp.starttls(context=context)
            smtp.login(s.username, s.password)
            smtp.send_message(message)


class OutboxSender:
    """시험용: 보내지 않고 .eml 파일로 저장한다 (--mail-dry-run)."""

    def __init__(self, folder: Path, clock: Callable[[], datetime] = datetime.now) -> None:
        self.folder = Path(folder)
        self.clock = clock
        self.saved: list[Path] = []

    def send(self, message: EmailMessage) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"mail_{self.clock():%Y%m%d_%H%M%S_%f}.eml"
        path.write_bytes(bytes(message))
        self.saved.append(path)


@dataclass
class MailResult:
    kind: str
    ok: bool
    error: str = ""

    def as_record(self) -> dict[str, Any]:
        return {"kind": self.kind, "ok": self.ok, **({"error": self.error} if self.error else {})}


# ---------------------------------------------------------------------------
# 시스템 오류 분류
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SystemFault:
    category: str
    node: str
    message: str

    @property
    def key(self) -> str:
        return f"{self.category}:{self.node}"


def _node_of(message: str, default: str) -> str:
    head = message.split(":", 1)[0].strip()
    return head if head and " " not in head else default


def classify_errors(state: Mapping[str, Any], graph_error: str = "") -> list[SystemFault]:
    """연결·시스템 오류만 고른다. 신뢰도 낮음·침수 미확인·빈 답변 같은 판정 결과는 오류가 아니다."""
    errors: list[SystemFault] = []
    if graph_error:
        errors.append(SystemFault(ERR_GRAPH, "graph", graph_error))
    if state.get("error") and not graph_error:
        errors.append(SystemFault(ERR_WEATHER, _node_of(state["error"], "get_weather"), state["error"]))
    for key, node in (("depth_note", "estimate_depth"), ("scene_note", "describe_scene")):
        note = state.get(key) or ""
        if note.startswith(NPU_ERROR_PREFIX):
            errors.append(SystemFault(ERR_NPU, node, note[len(NPU_ERROR_PREFIX):]))
    if state.get("video_status") == "error":
        errors.append(SystemFault(ERR_VIDEO, "watch_video", state.get("video_note") or "영상 감시 오류"))
    if state.get("rag_error"):
        node = _node_of(state["rag_error"], "retrieve")
        errors.append(SystemFault(ERR_NPU if node == "generate" else ERR_CASE_SEARCH, node, state["rag_error"]))
    return errors


# ---------------------------------------------------------------------------
# 메일 내용
# ---------------------------------------------------------------------------


def _t(value: Any, fmt: str = "%Y-%m-%d %H:%M") -> str:
    if isinstance(value, datetime):
        return value.strftime(fmt)
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value).strftime(fmt)
        except ValueError:
            return value
    return "-"


def weather_line(state: Mapping[str, Any]) -> str:
    ptype = PTYPE_TEXT.get(state.get("precip_type") or "none", "-")
    text = f"{ptype} · 시간당 강수량 {state.get('rn1_mm') or 0:g}mm"
    if state.get("precip_type") in ("snow", "mixed"):
        text += f" · 적설 환산 {state.get('snow_cm') or 0:g}cm"
    return text


def build_alert_started(state: Mapping[str, Any], place: str) -> tuple[str, str]:
    subject = f"{PREFIX} ⚠ 침수 경고 발생 · {_t(state.get('checked_at'), '%m-%d %H:%M')} · {weather_line(state)}"
    body = "\n".join([
        "지하차도 침수 경고가 발생했습니다. CCTV 영상 판독을 시작합니다.",
        "판독 결과(침수 확인 여부, 상황 보고, 추천 조치)는 다음 메일로 보내드립니다.",
        "",
        f"- 위치: {place}",
        f"- 측정 시각: {_t(state.get('checked_at'))} (관측 기준 {_t(state.get('observed_at'), '%H:%M')})",
        f"- 날씨: {weather_line(state)}",
        f"- 경고 근거: {state.get('alert_reason') or '-'}",
    ])
    return subject, body


def build_alert_result(state: Mapping[str, Any], place: str) -> tuple[str, str]:
    status = state.get("video_status") or ""
    video = VIDEO_TEXT.get(status, status or "영상 판독 없음")
    if status == "confirmed":
        video += f" (영상 {state.get('video_confirmed_at') or 0:.1f}초, 수위 약 {state.get('video_depth_cm') or 0:.1f}cm"
        rate = state.get("video_rate_cm_per_min")
        video += f", 분당 {rate:+.1f}cm)" if rate is not None else ")"
    elif state.get("video_note"):
        video += f" ({state['video_note']})"
    subject = f"{PREFIX} 침수 경고 판독 결과 · {video.split(' (')[0]} · {_t(state.get('checked_at'), '%m-%d %H:%M')}"
    lines = [
        "침수 경고의 CCTV 영상 판독이 끝났습니다.",
        "",
        f"- 위치: {place}",
        f"- 측정 시각: {_t(state.get('checked_at'))}",
        f"- 날씨: {weather_line(state)}",
        f"- 경고 근거: {state.get('alert_reason') or '-'}",
        f"- 영상 판독: {video}",
    ]
    if state.get("scene_report"):
        lines += ["", "■ 상황 보고 (침수 처음 확인 시점)", state["scene_report"].strip()]
    final = state.get("final_answer") or ""
    if final:
        cases, recommendation = split_final_answer(final)
        if cases:
            lines += ["", "■ 비슷한 과거 사례·관련 규정", cases.strip()]
        if recommendation:
            lines += ["", "■ 추천 조치", recommendation.strip()]
    if state.get("recommend_error"):
        lines += ["", f"(추천 조치를 만들지 못한 이유: {state['recommend_error']})"]
    if state.get("scene_frame"):
        lines += ["", "첨부: 침수가 처음 확인된 CCTV 화면"]
    return subject, "\n".join(lines)


def build_release(state: Mapping[str, Any], place: str) -> tuple[str, str]:
    subject = f"{PREFIX} ✅ 침수 경고 해제 · {_t(state.get('checked_at'), '%m-%d %H:%M')}"
    body = "\n".join([
        "침수 경고가 해제되었습니다 (이번 측정은 경고 기준 아래).",
        "",
        f"- 위치: {place}",
        f"- 측정 시각: {_t(state.get('checked_at'))} (관측 기준 {_t(state.get('observed_at'), '%H:%M')})",
        f"- 날씨: {weather_line(state)}",
        f"- 다음 측정: {_t(state.get('next_check_at'))}",
    ])
    return subject, body


def build_system_error(errors: list[SystemFault], state: Mapping[str, Any], place: str,
                       trace_id: str | None, trace_url: str | None) -> tuple[str, str]:
    kinds = ", ".join(dict.fromkeys(ERROR_TEXT.get(e.category, e.category) for e in errors))
    subject = f"{PREFIX} ❗ 시스템 오류 · {kinds} · {_t(state.get('checked_at'), '%m-%d %H:%M')}"
    lines = [
        "자동 감시 중 연결·시스템 오류가 발생했습니다. 같은 오류는 해결될 때까지 다시 알리지 않습니다.",
        "",
        f"- 위치: {place}",
        f"- 측정 시각: {_t(state.get('checked_at'))}",
        f"- Langfuse trace id: {trace_id or '없음 (트레이싱 꺼짐)'}",
    ]
    if trace_url:
        lines.append(f"- Langfuse trace: {trace_url}")
    lines.append("")
    for i, e in enumerate(errors, 1):
        lines += [f"{i}. {ERROR_TEXT.get(e.category, e.category)} (단계: {e.node})", f"   {e.message}"]
    if state.get("alert"):
        lines += ["", "※ 이번 측정은 경고 상태입니다. 경고 메일을 함께 확인하세요."]
    return subject, "\n".join(lines)


# ---------------------------------------------------------------------------
# 알림
# ---------------------------------------------------------------------------


class Notifier:
    def __init__(self, sender: Sender, settings: MailSettings, place: str = "-", *, test_tag: bool = False) -> None:
        self.sender = sender
        self.settings = settings
        self.place = place
        self.test_tag = test_tag  # 시뮬레이션 메일: 제목 앞 [시험], 본문 첫 줄 안내
        self._secrets = secret_values() + [settings.password]

    def _message(self, subject: str, body: str, attachment: bytes | None = None) -> EmailMessage:
        if self.test_tag:
            subject, body = f"{TEST_TAG} {subject}", f"{TEST_NOTICE}\n\n{body}"
        msg = EmailMessage()
        msg["Subject"] = mask_text(subject, self._secrets)
        msg["From"] = self.settings.sender
        msg["To"] = ", ".join(self.settings.to)
        msg.set_content(mask_text(body, self._secrets))
        if attachment:
            msg.add_attachment(attachment, maintype="image", subtype="jpeg", filename="flood_scene.jpg")
        return msg

    def _send(self, kind: str, subject: str, body: str, attachment: bytes | None = None) -> MailResult:
        try:
            self.sender.send(self._message(subject, body, attachment))
            return MailResult(kind, True)
        except Exception as exc:  # 감시는 계속한다. 메시지에 계정 정보가 섞일 수 있어 종류만 남긴다
            return MailResult(kind, False, type(exc).__name__)

    def alert_started(self, state: Mapping[str, Any]) -> MailResult:
        return self._send("alert_started", *build_alert_started(state, self.place))

    def alert_result(self, state: Mapping[str, Any]) -> MailResult:
        return self._send("alert_result", *build_alert_result(state, self.place), attachment=state.get("scene_frame"))

    def released(self, state: Mapping[str, Any]) -> MailResult:
        return self._send("release", *build_release(state, self.place))

    def system_errors(self, errors: list[SystemFault], state: Mapping[str, Any],
                      trace_id: str | None = None, trace_url: str | None = None) -> MailResult:
        return self._send("system_error", *build_system_error(errors, state, self.place, trace_id, trace_url))

    def test(self) -> MailResult:
        return self._send("test", f"{PREFIX} 메일 설정 시험",
                          f"PreciGuard 자동 감시 메일 설정 시험입니다.\n- 위치: {self.place}\n"
                          f"- 보낸 시각: {datetime.now():%Y-%m-%d %H:%M:%S}")
