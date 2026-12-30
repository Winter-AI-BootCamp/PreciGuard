"""test_frontend/runner.py 테스트: 백그라운드 실행, 비디오 판독 ⚠, 정지. NPU·영상은 가짜를 쓴다."""

import threading
import time
from datetime import datetime

import numpy as np

from preciguard.clients import ChatResult
from preciguard.config import Settings, WeatherSettings
from preciguard.state import initial_weather_state
from preciguard.video import DepthTracker, VideoStep
from preciguard.weather import WeatherObservation
from preciguard.weather_graph import build_video_graph, build_weather_graph
from preciguard.weather_nodes import WeatherNodes
from test_frontend.runner import GraphRun, StoppableMonitor
from test_frontend.view import mail_line, replay_state

NOW = datetime(2026, 12, 30, 13, 25)
CHAT_SETTINGS = Settings(api_key="secret-key", chat_base_url="https://npu.invalid/v1",
                         embed_base_url="https://npu.invalid/v1", chat_model="m", embed_model="e")
SCENE_TEXT = "[침수 상황]\n차로가 잠김\n\n[주변 상황]\n비가 강함\n\n[주변 구조물]\n- 옹벽"


class Rain:
    def __init__(self, mm):
        self.mm = mm

    def fetch(self, now):
        return WeatherObservation(datetime(2026, 12, 30, 13, 0), 1, self.mm)


class SceneNpu:
    def complete(self, messages, **kwargs):
        return ChatResult(content=SCENE_TEXT, finish_reason="stop", t_start=0.0, t_end=1.0)


def step(tracker, i, depth):
    sample = tracker.add(i * 0.5, {"depth_cm": depth, "confidence": "보통"})
    return VideoStep(frame=np.zeros((8, 8, 3), dtype=np.uint8), sample=sample, raw_frame=None)


class ScriptedMonitor:
    """depths를 0.5초 간격 판정 결과로 내보낸다."""

    skipped = 1

    def __init__(self, depths):
        self.depths = depths
        self.kwargs = None

    def run(self, **kwargs):
        self.kwargs = kwargs
        tracker = DepthTracker(smooth_sec=0.1, alert_sec=1.0)
        for i, d in enumerate(self.depths):
            if kwargs["stop"]():
                return
            s = step(tracker, i, d)
            yield s
            if kwargs.get("stop_on_alert") and s.sample.alert:
                return


class EndlessMonitor:
    """stop()이 참이 될 때까지 침수 아님(1cm)을 계속 내보낸다."""

    skipped = 0

    def __init__(self):
        self.started = threading.Event()

    def run(self, **kwargs):
        tracker = DepthTracker(smooth_sec=0.1, alert_sec=1.0)
        for i in range(5000):
            if kwargs["stop"]():
                return
            yield step(tracker, i, 1)
            self.started.set()
            time.sleep(0.005)
        raise AssertionError("정지가 감시기에 전달되지 않음")


def start_run(mm, monitor=None, chat=None, background=True, notifier=None, prev_alert=None):
    run = GraphRun(initial_weather_state(NOW), notifier=notifier, prev_alert=prev_alert)
    ws = WeatherSettings(api_key="x", video_source="cctv.mp4")
    nodes = WeatherNodes(Rain(mm), chat, CHAT_SETTINGS if chat else None, ws,
                         video_monitor_factory=run.monitor_factory(lambda source, ptype: monitor),
                         video_realtime=False)
    app = build_weather_graph(nodes)
    run.start(lambda: app.stream(initial_weather_state(NOW), stream_mode=["custom", "values"]),
              video_enabled=chat is not None, background=background)
    return run


def test_background_run_collects_state_video_and_marks_unseen():
    monitor = ScriptedMonitor([1, 2, 5, 5, 5, 9])
    run = start_run(45.0, monitor, chat=SceneNpu())
    assert run.join(5)
    assert not run.running and not run.stopped and run.error == ""
    assert run.state["route"][-2:] == ["watch_video", "describe_scene"]
    assert run.video["status"] == "confirmed"
    assert [s.t_sec for s in run.video["samples"]] == [0, 0.5, 1.0, 1.5, 2.0]
    assert run.video["frame"] is not None and run.video["skipped"] == 1
    assert run.alerted and run.unseen  # 영상 판독이 시작됐고 아직 비디오 판독 화면을 열지 않음
    assert run.video_started_at is not None
    assert "stop" in monitor.kwargs  # 감싸개가 stop을 끼워 넣었다
    run.mark_seen()
    assert not run.unseen


def test_runs_in_another_thread():
    seen = {}

    def stream():
        seen["thread"] = threading.current_thread().name
        yield "values", {"route": ["get_weather"]}

    run = GraphRun({})
    run.start(stream, video_enabled=False)
    assert run.join(5)
    assert seen["thread"] == "preciguard-graph" != threading.current_thread().name
    assert run.state == {"route": ["get_weather"]}


def test_no_alert_leaves_video_idle_and_no_mark():
    run = start_run(5.0, background=False)  # 약한 비, NPU 없음 → 사진 판정 없이 정시 측정
    assert run.join(0)
    assert not run.alerted and not run.unseen
    assert run.video["status"] == "idle" and run.video_started_at is None


def test_alert_without_npu_does_not_mark_unseen():
    run = start_run(45.0, background=False)
    assert run.alerted and not run.video_enabled
    assert run.video["status"] == "skipped"
    assert not run.unseen  # NPU가 없어 영상 판독을 하지 않았다


def test_stop_halts_watch_video_and_skips_later_nodes():
    monitor = EndlessMonitor()
    run = start_run(45.0, monitor, chat=SceneNpu())
    assert monitor.started.wait(5)
    assert run.running and run.video["status"] == "running"
    run.stop()
    assert run.join(5)
    assert run.stopped and run.video["status"] == "stopped"
    assert "describe_scene" not in run.state.get("route", [])
    assert run.unseen  # 정지해도 판독 결과는 아직 확인하지 않은 상태


def test_stream_error_keeps_only_exception_type():
    def stream():
        yield "values", {"route": ["get_weather"], "alert": True}
        raise RuntimeError("https://npu.invalid/v1?key=secret-key")

    run = GraphRun({})
    run.start(stream, video_enabled=True, background=False)
    assert run.error == "그래프 실행 오류: RuntimeError"
    assert "secret" not in run.error
    assert run.video["status"] == "stopped"  # 감시 중에 끝났다


def test_video_elapsed_uses_clock():
    now = [100.0]
    run = GraphRun({}, clock=lambda: now[0])
    assert run.video_elapsed() == 0.0
    run.start(lambda: iter([("values", {"alert": True})]), video_enabled=True, background=False)
    now[0] = 112.5
    assert run.video_elapsed() == 12.5


def test_stoppable_monitor_combines_stop_and_keeps_skipped():
    class Inner:
        skipped = 3

        def run(self, **kwargs):
            self.kwargs = kwargs
            return iter(())

    inner = Inner()
    flag = {"stop": False}
    mon = StoppableMonitor(inner, lambda: flag["stop"])
    mon.run(stop=lambda: False, realtime=False)
    assert mon.skipped == 3 and inner.kwargs["realtime"] is False
    assert inner.kwargs["stop"]() is False
    flag["stop"] = True
    assert inner.kwargs["stop"]() is True


# ---------------------------------------------------------------------------
# 다시 보기
# ---------------------------------------------------------------------------


def start_replay(prev, monitor, background=True, notifier=None):
    run = GraphRun(replay_state(prev.state, "cctv.mp4"), notifier=notifier)
    ws = WeatherSettings(api_key="x", video_source="cctv.mp4")
    nodes = WeatherNodes(None, SceneNpu(), CHAT_SETTINGS, ws,
                         video_monitor_factory=run.monitor_factory(lambda source, ptype: monitor),
                         video_realtime=False)
    app = build_video_graph(nodes)
    run.start(lambda: app.stream(dict(run.state), stream_mode=["custom", "values"]),
              video_enabled=True, background=background, replay=True)
    return run


def test_replay_reruns_video_from_start_with_fresh_samples():
    first = start_run(45.0, ScriptedMonitor([1, 2, 5, 5, 5, 9]), chat=SceneNpu())
    assert first.join(5) and len(first.video["samples"]) == 5
    replay = start_replay(first, ScriptedMonitor([5, 5, 5]))
    assert replay.join(5) and replay.error == ""
    assert len(replay.video["samples"]) == 3  # 이전 판정에 이어 붙이지 않고 새로 쌓는다
    assert replay.video["status"] == "confirmed" and not replay.unseen
    assert replay.state["route"] == ["get_weather", "assess_rain", "alert", "watch_video", "describe_scene"]
    assert first.video["status"] == "confirmed" and len(first.video["samples"]) == 5  # 이전 실행은 그대로


def test_replay_marks_video_running_at_start_and_can_stop():
    first = start_run(45.0, ScriptedMonitor([1, 2, 5, 5, 5, 9]), chat=SceneNpu())
    assert first.join(5)
    monitor = EndlessMonitor()
    replay = start_replay(first, monitor)
    assert replay.video["status"] == "running" and replay.video_started_at is not None
    assert monitor.started.wait(5)
    replay.stop()
    assert replay.join(5) and replay.video["status"] == "stopped"


# ---------------------------------------------------------------------------
# 담당자 메일 (가짜 Notifier, 실제로 보내지 않음)
# ---------------------------------------------------------------------------


class FakeNotifier:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def _result(self, kind, state):
        from preciguard.notify import MailResult
        self.calls.append((kind, state))
        return MailResult(kind, not self.fail, "SMTPAuthenticationError" if self.fail else "")

    def alert_started(self, state):
        return self._result("alert_started", state)

    def alert_result(self, state):
        return self._result("alert_result", state)

    def released(self, state):
        return self._result("release", state)


PREV_ALERT = {"alert_reason": "기상청 강수량 45mm", "checked_at": NOW}


def kinds(notifier):
    return [k for k, _ in notifier.calls]


def test_alert_sends_started_then_result_in_order():
    notifier = FakeNotifier()
    run = start_run(45.0, ScriptedMonitor([1, 2, 5, 5, 5, 9]), chat=SceneNpu(), notifier=notifier)
    assert run.join(5)
    assert kinds(notifier) == ["alert_started", "alert_result"]
    started, result = (s for _, s in notifier.calls)
    assert started["alert"] and "video_status" not in started  # 영상 판독 전에 보냄
    assert result["video_status"] == "confirmed" and result["scene_report"]
    assert [m.kind for m in run.mails] == ["alert_started", "alert_result"] and not run.mail_sending
    assert mail_line(run.mails) == "경고 발생 ✅ · 판독 결과 ✅"


def test_release_mail_after_alert_and_none_for_normal():
    notifier = FakeNotifier()
    run = start_run(5.0, background=False, notifier=notifier, prev_alert=PREV_ALERT)
    assert kinds(notifier) == ["release"] and run.mails[0].ok
    quiet = FakeNotifier()
    start_run(5.0, background=False, notifier=quiet)
    assert quiet.calls == []


def test_continuing_alert_sends_nothing():
    notifier = FakeNotifier()
    start_run(45.0, background=False, notifier=notifier, prev_alert=PREV_ALERT)
    assert notifier.calls == []  # 경고 지속: 자동 감시와 같이 보내지 않는다


def test_stopped_run_sends_started_but_not_result():
    notifier = FakeNotifier()
    monitor = EndlessMonitor()
    run = start_run(45.0, monitor, chat=SceneNpu(), notifier=notifier)
    assert monitor.started.wait(5)
    run.stop()
    assert run.join(5)
    assert kinds(notifier) == ["alert_started"]


def test_graph_error_sends_no_result():
    notifier = FakeNotifier()

    def stream():
        yield "values", {"route": ["get_weather"], "alert": True}
        raise RuntimeError("boom")

    run = GraphRun({}, notifier=notifier)
    run.start(stream, video_enabled=False, background=False)
    assert kinds(notifier) == ["alert_started"]


def test_replay_sends_no_mail():
    first = start_run(45.0, ScriptedMonitor([1, 2, 5, 5, 5, 9]), chat=SceneNpu())
    assert first.join(5)
    notifier = FakeNotifier()
    replay = start_replay(first, ScriptedMonitor([5, 5, 5]), notifier=notifier)
    assert replay.join(5) and replay.video["status"] == "confirmed"
    assert notifier.calls == [] and replay.mails == []


def test_failed_mail_is_shown_without_stopping_run():
    run = start_run(45.0, background=False, notifier=FakeNotifier(fail=True))
    assert run.error == "" and run.state["next_check_at"]
    assert mail_line(run.mails) == "경고 발생 ❌(SMTPAuthenticationError) · 판독 결과 ❌(SMTPAuthenticationError)"
    assert mail_line([], sending=True) == "보내는 중…"
