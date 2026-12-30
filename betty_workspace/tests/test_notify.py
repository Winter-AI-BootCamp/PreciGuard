"""담당자 메일 알림 테스트. SMTP와 그래프는 가짜를 쓰고 실제 메일은 보내지 않는다."""

import threading
from datetime import datetime, timedelta
from email import message_from_bytes, policy

import pytest

from preciguard import notify
from preciguard.cases import compose_final_answer
from preciguard.ingest import RetrievedDoc
from preciguard.monitor import WeatherMonitor, read_records, read_status
from preciguard.notify import (
    ERR_CASE_SEARCH,
    ERR_GRAPH,
    ERR_NPU,
    ERR_VIDEO,
    ERR_WEATHER,
    MailSettings,
    Notifier,
    OutboxSender,
    SmtpSender,
    classify_errors,
    load_mail_settings,
)

T0 = datetime(2026, 12, 31, 9, 10)
MAIL = MailSettings(username="bot@example.com", password="app-pass-1234", to=("a@example.com", "b@example.com"))
FRAME = b"\xff\xd8\xff" + b"0" * 50
DOCS = [RetrievedDoc("CASE-002", "지하차도 침수 35cm",
                     {"case_id": "CASE-002", "precip_type": "rain", "depth_cm": 35, "response": "진입 통제"}, 0.73)]
RECOMMEND = "지금 상황에서는 다음과 같이 대응하기를 추천합니다.\n[통제 여부]\n- 진입 통제 (CASE-002)"


class RecordingSender:
    def __init__(self, fail=False):
        self.messages = []
        self.fail = fail
        self.sent = threading.Event()

    def send(self, message):
        if self.fail:
            raise ConnectionRefusedError("smtp.example.com app-pass-1234")
        self.messages.append(message)
        self.sent.set()

    def subjects(self):
        return [m["Subject"] for m in self.messages]


def body(message):
    part = message.get_body(("plain",))
    return part.get_content()


def alert_state(now, **extra):
    s = {"checked_at": now, "observed_at": now.replace(minute=0), "precip_type": "rain", "rn1_mm": 45.0,
         "alert": True, "level": "alert", "judged_by": "kma", "alert_reason": "기상청 강수량 45mm (40mm 이상)",
         "route": ["get_weather", "assess_rain", "alert", "watch_video"], "next_check_at": now + timedelta(hours=1)}
    s.update(extra)
    return s


def normal_state(now, **extra):
    s = {"checked_at": now, "observed_at": now.replace(minute=0), "precip_type": "none", "rn1_mm": 0.0,
         "alert": False, "level": "normal", "route": ["get_weather", "schedule"],
         "next_check_at": now + timedelta(hours=6)}
    s.update(extra)
    return s


# ---------------------------------------------------------------------------
# 설정·보내기
# ---------------------------------------------------------------------------


def test_load_mail_settings():
    assert load_mail_settings({"ALERT_SMTP_USERNAME": "u", "ALERT_EMAIL_TO": "a@x"}) is None  # 비밀번호 없음
    s = load_mail_settings({"ALERT_SMTP_USERNAME": "bot@x", "ALERT_SMTP_PASSWORD": "pw",
                            "ALERT_EMAIL_TO": " a@x , b@x ,"})
    assert s.to == ("a@x", "b@x") and (s.host, s.port) == ("smtp.gmail.com", 587)
    assert "pw" not in repr(s)
    s = load_mail_settings({"ALERT_SMTP_USERNAME": "u", "ALERT_SMTP_PASSWORD": "p", "ALERT_EMAIL_TO": "a@x",
                            "ALERT_SMTP_HOST": "smtp.corp", "ALERT_SMTP_PORT": "465"})
    assert (s.host, s.port) == ("smtp.corp", 465)


class FakeSMTP:
    created = []

    def __init__(self, host, port, timeout):
        self.args, self.calls = (host, port, timeout), []
        FakeSMTP.created.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self, context=None):
        assert context is not None and context.verify_mode.name == "CERT_REQUIRED"  # 인증서 검증
        self.calls.append("starttls")

    def login(self, user, password):
        self.calls.append(("login", user, password))

    def send_message(self, message):
        self.calls.append(("send", message["To"]))


@pytest.mark.parametrize("port, tls", [(587, True), (465, False)])
def test_smtp_sender(port, tls):
    FakeSMTP.created.clear()
    settings = MailSettings("bot@x", "pw", ("a@x",), port=port)
    notifier = Notifier(SmtpSender(settings, smtp_factory=FakeSMTP), settings)
    assert notifier.test().ok
    (smtp,) = FakeSMTP.created
    assert smtp.args == ("smtp.gmail.com", port, 20.0)
    assert ("starttls" in smtp.calls) is tls
    assert ("login", "bot@x", "pw") in smtp.calls and ("send", "a@x") in smtp.calls


def test_outbox_sender_saves_eml(tmp_path):
    sender = OutboxSender(tmp_path / "out")
    Notifier(sender, MAIL, "격자 62,124").alert_result(alert_state(T0, scene_frame=FRAME))
    (path,) = sender.saved
    msg = message_from_bytes(path.read_bytes(), policy=policy.default)
    assert "판독 결과" in msg["Subject"]
    assert [a.get_filename() for a in msg.iter_attachments()] == ["flood_scene.jpg"]


def test_send_failure_keeps_only_exception_type():
    result = Notifier(RecordingSender(fail=True), MAIL).test()
    assert not result.ok and result.error == "ConnectionRefusedError"


# ---------------------------------------------------------------------------
# 오류 분류
# ---------------------------------------------------------------------------


def test_classify_errors():
    state = {
        "error": "get_weather: KmaApiError: HTTP 500",
        "depth_note": "NPU 오류: estimate_depth: APITimeoutError: timed out",
        "scene_note": "NPU 오류: describe_scene: APIConnectionError: Connection error.",
        "video_status": "error", "video_note": "영상 감시 오류: watch_video: VideoOpenError: cctv.mp4",
        "rag_error": "retrieve: ConnectionError: embed",
    }
    errors = classify_errors(state)
    assert [(e.category, e.node) for e in errors] == [
        (ERR_WEATHER, "get_weather"), (ERR_NPU, "estimate_depth"), (ERR_NPU, "describe_scene"),
        (ERR_VIDEO, "watch_video"), (ERR_CASE_SEARCH, "retrieve")]
    assert errors[1].message == "estimate_depth: APITimeoutError: timed out"
    assert classify_errors({"rag_error": "generate: APIConnectionError: x"})[0].category == ERR_NPU
    assert [e.key for e in classify_errors({}, "graph: RuntimeError")] == [f"{ERR_GRAPH}:graph"]


def test_judgement_results_are_not_errors():
    state = {"depth_note": "사진 추정 신뢰도 낮음", "scene_note": "NPU 응답이 비어 있음",
             "video_status": "not_confirmed", "video_note": "모든 프레임 판정 실패 (NPU 오류·신뢰도 낮음)",
             "recommend_error": "빈 답변"}
    assert classify_errors(state) == []


# ---------------------------------------------------------------------------
# 메일 내용
# ---------------------------------------------------------------------------


def test_alert_started_mail():
    sender = RecordingSender()
    Notifier(sender, MAIL, "기상청 격자 62,124").alert_started(alert_state(T0))
    (msg,) = sender.messages
    assert msg["Subject"].startswith("[PreciGuard] ⚠ 침수 경고 발생 · 12-31 09:10 · 비 · 시간당 강수량 45mm")
    assert msg["To"] == "a@example.com, b@example.com" and msg["From"] == "bot@example.com"
    text = body(msg)
    assert "기상청 격자 62,124" in text and "기상청 강수량 45mm (40mm 이상)" in text and "다음 메일" in text


def test_alert_result_mail_has_scene_cases_recommendation_and_frame():
    state = alert_state(T0, video_status="confirmed", video_confirmed_at=33.0, video_depth_cm=5.0,
                        video_rate_cm_per_min=3.75, scene_report="[침수 상황]\n차로가 잠김", scene_frame=FRAME,
                        final_answer=compose_final_answer(DOCS, RECOMMEND))
    sender = RecordingSender()
    Notifier(sender, MAIL).alert_result(state)
    (msg,) = sender.messages
    assert "침수 확인" in msg["Subject"]
    text = body(msg)
    assert "침수 확인 (영상 33.0초, 수위 약 5.0cm, 분당 +3.8cm)" in text
    assert "■ 상황 보고" in text and "차로가 잠김" in text
    assert "■ 비슷한 과거 사례" in text and "CASE-002" in text
    assert "■ 추천 조치" in text and "- 진입 통제 (CASE-002)" in text
    (attachment,) = list(msg.iter_attachments())
    assert attachment.get_filename() == "flood_scene.jpg" and attachment.get_content() == FRAME


def test_test_tag_marks_subject_and_body():
    sender = RecordingSender()
    notifier = Notifier(sender, MAIL, "격자 62,124", test_tag=True)
    notifier.alert_started(alert_state(T0))
    notifier.released(normal_state(T0))
    for msg in sender.messages:
        assert msg["Subject"].startswith("[시험] [PreciGuard] ")
        assert body(msg).startswith(notify.TEST_NOTICE)
    Notifier(sender, MAIL).alert_started(alert_state(T0))
    assert sender.messages[-1]["Subject"].startswith("[PreciGuard] ")  # 기본은 표시 없음
    assert notify.TEST_NOTICE not in body(sender.messages[-1])


def test_release_mail():
    sender = RecordingSender()
    Notifier(sender, MAIL).released(normal_state(T0))
    assert sender.messages[0]["Subject"].startswith("[PreciGuard] ✅ 침수 경고 해제")


def test_system_error_mail_has_trace_and_masks_secrets(monkeypatch):
    monkeypatch.setenv("FURIOSA_RNGD_API", "secret-key-123456")
    sender = RecordingSender()
    errors = classify_errors({"scene_note": "NPU 오류: describe_scene: AuthError: key secret-key-123456"})
    Notifier(sender, MAIL).system_errors(errors, alert_state(T0), "abc123",
                                         "https://jp.cloud.langfuse.com/project/p/traces/abc123")
    (msg,) = sender.messages
    assert "시스템 오류 · NPU 호출 실패" in msg["Subject"]
    text = body(msg)
    assert "Langfuse trace id: abc123" in text and "traces/abc123" in text
    assert "단계: describe_scene" in text and "secret-key-123456" not in text and "***" in text
    assert "경고 상태" in text


def test_system_error_mail_without_tracing():
    sender = RecordingSender()
    Notifier(sender, MAIL).system_errors(classify_errors({}, "graph: RuntimeError"), {"checked_at": T0})
    assert "Langfuse trace id: 없음 (트레이싱 꺼짐)" in body(sender.messages[0])


# ---------------------------------------------------------------------------
# 자동 감시와 함께
# ---------------------------------------------------------------------------


class ScriptApp:
    """stream마다 scripts의 다음 함수(now → State)를 부른다. 경고 State는 영상 판독 전 단계를 먼저 내보낸다."""

    def __init__(self, *scripts, before_end=None):
        self.scripts = list(scripts)
        self.calls = 0
        self.before_end = before_end  # 마지막 State를 내보내기 직전에 부름 (경고 발생 메일 시점 확인)

    def stream(self, initial, stream_mode=None):
        fn = self.scripts[min(self.calls, len(self.scripts) - 1)]
        self.calls += 1
        final = fn(initial["checked_at"])
        yield "values", initial
        if final.get("alert"):
            yield "values", {**initial, **{k: final[k] for k in ("alert", "alert_reason", "rn1_mm", "precip_type")}}
            if self.before_end:
                self.before_end()
        yield "values", final


def make(tmp_path, app, sender, **kwargs):
    clock = {"now": T0}
    mon = WeatherMonitor(app, tmp_path / "log.jsonl", tmp_path / "status.json", tmp_path / "scenes",
                         clock=lambda: clock["now"], sleep=lambda s: None,
                         notifier=Notifier(sender, MAIL, "격자 62,124"), **kwargs)
    return mon, clock


def kinds(record):
    return [m["kind"] for m in record.get("mail", [])]


def test_monitor_mails_alert_started_result_and_release_not_continue(tmp_path):
    sender = RecordingSender()
    seen_before_end = []
    app = ScriptApp(
        lambda now: normal_state(now),
        lambda now: alert_state(now, video_status="confirmed", scene_frame=FRAME,
                                final_answer=compose_final_answer(DOCS, RECOMMEND)),
        lambda now: alert_state(now),
        lambda now: normal_state(now),
        before_end=lambda: seen_before_end.append(sender.sent.wait(5)),
    )
    mon, clock = make(tmp_path, app, sender)
    records = []
    for i in range(4):
        clock["now"] = T0 + timedelta(hours=i)
        records.append(mon.run_once())
    assert [kinds(r) for r in records] == [[], ["alert_started", "alert_result"], [], ["release"]]
    assert all(m["ok"] for r in records for m in r.get("mail", []))
    # '경고 발생'은 그래프가 끝나기 전(영상 판독 중)에 이미 보냈다
    assert seen_before_end[0] is True
    assert ["경고 발생" in s for s in sender.subjects()] == [True, False, False]
    assert read_records(tmp_path / "log.jsonl")[1]["mail"][0] == {"kind": "alert_started", "ok": True}


def test_monitor_error_mail_once_until_cleared_with_trace_id(tmp_path, monkeypatch):
    monkeypatch.setattr("preciguard.weather_graph.tracing.trace_link",
                        lambda root: ("abc123", "https://lf/traces/abc123"))
    kma = lambda now: normal_state(now, error="get_weather: KmaApiError: HTTP 500")  # noqa: E731
    sender = RecordingSender()
    mon, clock = make(tmp_path, ScriptApp(kma, kma, lambda now: normal_state(now), kma), sender)
    records = []
    for i in range(4):
        clock["now"] = T0 + timedelta(hours=i)
        records.append(mon.run_once())
    assert [kinds(r) for r in records] == [["system_error"], [], [], ["system_error"]]
    assert records[0]["trace_id"] == "abc123" and records[0]["trace_url"] == "https://lf/traces/abc123"
    assert "Langfuse trace id: abc123" in body(sender.messages[0])
    assert read_status(tmp_path / "status.json")["notified_errors"] == ["weather-api:get_weather"]


def test_notified_errors_survive_restart(tmp_path):
    kma = lambda now: normal_state(now, error="get_weather: KmaApiError: HTTP 500")  # noqa: E731
    first = RecordingSender()
    make(tmp_path, ScriptApp(kma), first)[0].run_once()
    second = RecordingSender()
    record = make(tmp_path, ScriptApp(kma), second)[0].run_once()  # 다시 켜도 같은 오류는 보내지 않음
    assert len(first.messages) == 1 and second.messages == [] and kinds(record) == []


def test_failed_error_mail_is_retried_next_run(tmp_path):
    kma = lambda now: normal_state(now, error="get_weather: KmaApiError: HTTP 500")  # noqa: E731
    sender = RecordingSender(fail=True)
    mon, _ = make(tmp_path, ScriptApp(kma), sender)
    first = mon.run_once()
    assert first["mail"] == [{"kind": "system_error", "ok": False, "error": "ConnectionRefusedError"}]
    sender.fail = False
    assert kinds(mon.run_once()) == ["system_error"]


def test_graph_exception_sends_error_mail(tmp_path):
    class Broken:
        def stream(self, initial, stream_mode=None):
            yield "values", initial
            raise RuntimeError("boom with secret")

    sender = RecordingSender()
    record = make(tmp_path, Broken(), sender)[0].run_once()
    assert record["error"] == "graph: RuntimeError" and kinds(record) == ["system_error"]
    text = body(sender.messages[0])
    assert "그래프 실행 오류" in text and "boom" not in text


def test_no_notifier_no_mail_field(tmp_path):
    mon = WeatherMonitor(ScriptApp(lambda now: alert_state(now)), tmp_path / "log.jsonl",
                         tmp_path / "status.json", tmp_path / "scenes", clock=lambda: T0, sleep=lambda s: None)
    assert "mail" not in mon.run_once()


def test_notify_module_has_no_builtin_shadowing():
    assert not hasattr(notify, "SystemError") or notify.SystemError is SystemError
