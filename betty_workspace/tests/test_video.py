"""경고 뒤 영상 감시 테스트. 작은 영상을 직접 만들고 NPU는 가짜를 쓴다."""

import base64
import json
import threading
from dataclasses import replace
from datetime import datetime

import cv2
import numpy as np
import pytest

from preciguard.clients import ChatResult
from preciguard.config import WORKSPACE_DIR, WeatherSettings, load_weather_settings, resolve_video_source
from preciguard.prompts import DEPTH_SYSTEM
from preciguard.state import initial_weather_state
from preciguard.video import (
    DepthTracker,
    VideoDepthMonitor,
    VideoOpenError,
    VideoSource,
    draw_overlay,
    encode_jpeg,
    estimate_frame,
    resize_frame,
    sample_color,
)
from preciguard.weather_nodes import WeatherNodes

FPS = 10
FRAMES = 50  # 5초


@pytest.fixture
def video(tmp_path):
    """프레임 번호 i의 밝기가 i*5인 5초짜리 영상 (가로 320)."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (320, 240))
    assert writer.isOpened()
    for i in range(FRAMES):
        writer.write(np.full((240, 320, 3), i * 5, dtype=np.uint8))
    writer.release()
    return str(path)


def frame_index(frame):
    return int(round(frame.mean() / 5))


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        assert seconds > 0
        self.now += seconds


class ScriptedNpu:
    """depths를 차례로 답한다. 값이 Exception이면 그 예외를 낸다. lag만큼 시계를 흘린다."""

    def __init__(self, depths, confidence="보통", clock=None, lag=0.0):
        self.depths = list(depths)
        self.confidence = confidence
        self.clock = clock
        self.lag = lag
        self.calls = 0
        self.models = []

    def complete(self, messages, **kwargs):
        self.models.append(kwargs.get("model"))
        assert messages[0]["content"] == DEPTH_SYSTEM
        assert kwargs.get("reasoning") is False
        assert messages[1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        if self.clock is not None:
            self.clock.now += self.lag
        value = self.depths[min(self.calls, len(self.depths) - 1)]
        self.calls += 1
        if isinstance(value, Exception):
            raise value
        body = json.dumps({"depth_cm": value, "confidence": self.confidence, "reason": "연석 대비"},
                          ensure_ascii=False)
        return ChatResult(content=body, t_start=0.0, t_end=0.5)


# ---------------------------------------------------------------------------
# 설정·그래프 연결
# ---------------------------------------------------------------------------


def test_resolve_video_source():
    assert resolve_video_source("rtsp://cam/1") == "rtsp://cam/1"
    assert resolve_video_source("data/test_video/test_2.mp4") == str(WORKSPACE_DIR / "data/test_video/test_2.mp4")


def test_video_settings_from_env(monkeypatch):
    monkeypatch.setenv("KMA_API_KEY", "k")
    monkeypatch.setenv("WEATHER_VIDEO_SOURCE", "rtsp://cam/1")
    monkeypatch.setenv("WEATHER_VIDEO_INTERVAL_SEC", "5")
    monkeypatch.setenv("WEATHER_VIDEO_MAX_IN_FLIGHT", "2")
    s = load_weather_settings(use_dotenv=False)
    assert s.video_source == "rtsp://cam/1"
    assert s.video_interval_sec == 5.0 and s.video_max_in_flight == 2


def test_default_video_is_test_2():
    assert WeatherSettings(api_key="x").video_source.endswith("test_2.mp4")


def test_alert_node_hands_over_video_source():
    settings = WeatherSettings(api_key="x", video_source="rtsp://cam/1")
    nodes = WeatherNodes(None, None, None, settings)
    state = initial_weather_state(datetime(2026, 12, 30, 13, 25))
    update = nodes.alert(state)
    assert update["alert"] is True
    assert update["video_source"] == "rtsp://cam/1"


# ---------------------------------------------------------------------------
# 영상 읽기
# ---------------------------------------------------------------------------


def test_frame_at_seeks_forward(video):
    with VideoSource(video) as src:
        assert src.fps == pytest.approx(FPS)
        assert src.duration == pytest.approx(5.0)
        assert frame_index(src.frame_at(0.0)) == 0
        assert frame_index(src.frame_at(1.0)) == 10
        assert frame_index(src.frame_at(2.5)) == 25
        assert frame_index(src.frame_at(0.0)) == 26  # 뒤로 가지 않는다
        assert src.frame_at(10.0) is None


def test_open_error(tmp_path):
    with pytest.raises(VideoOpenError):
        VideoSource(str(tmp_path / "none.mp4"))


def test_resize_and_encode():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    small = resize_frame(frame, 768)
    assert small.shape[:2] == (432, 768)
    assert resize_frame(small, 1000) is small
    assert encode_jpeg(small)[:2] == b"\xff\xd8"


# ---------------------------------------------------------------------------
# 프레임 추정
# ---------------------------------------------------------------------------


def test_estimate_frame_ok():
    out = estimate_frame(ScriptedNpu([2.5]), 256, b"\xff\xd8fake", "rain")
    assert out["depth_cm"] == 2.5 and out["confidence"] == "보통" and out["seconds"] == 0.5


def test_estimate_frame_passes_model():
    npu = ScriptedNpu([1.0])
    estimate_frame(npu, 256, b"\xff\xd8fake", "rain", model="test/depth")
    estimate_frame(npu, 256, b"\xff\xd8fake", "rain")
    assert npu.models == ["test/depth", None]  # None이면 클라이언트 기본 모델


def test_estimate_frame_error_hides_message():
    out = estimate_frame(ScriptedNpu([RuntimeError("https://secret-host key=abc")]), 256, b"x", "rain")
    assert out["depth_cm"] is None
    assert out["note"] == "NPU 오류: RuntimeError"


def test_estimate_frame_unreadable():
    class Bad:
        def complete(self, messages, **kwargs):
            return ChatResult(content="잘 모르겠습니다")

    assert estimate_frame(Bad(), 256, b"x", "rain")["note"] == "응답을 읽을 수 없음"


def test_estimate_frame_low_confidence_noted():
    out = estimate_frame(ScriptedNpu([0], confidence="낮음"), 256, b"x", "rain")
    assert "신뢰도 낮음" in out["note"]


# ---------------------------------------------------------------------------
# 추세 계산
# ---------------------------------------------------------------------------


def est(depth, confidence="보통"):
    return {"depth_cm": depth, "confidence": confidence}


def test_tracker_median_over_recent_seconds_and_delta():
    tr = DepthTracker(smooth_sec=6)
    s1 = tr.add(0, est(1))
    assert s1.smoothed_cm == 1 and s1.delta_cm is None and s1.to_threshold_cm == 3
    s2 = tr.add(3, est(9))  # 튀는 값
    assert s2.smoothed_cm == 5  # median(1, 9)
    s3 = tr.add(6, est(2))
    assert s3.smoothed_cm == 2 and s3.delta_cm == -3  # median(1, 9, 2)
    s4 = tr.add(9, est(3))
    assert s4.smoothed_cm == 3  # 6초 창: t=0 값은 빠지고 median(9, 2, 3)


def test_tracker_window_is_time_based_not_count_based():
    """판정 간격이 달라도 같은 초 단위 창을 쓴다."""
    fast = DepthTracker(smooth_sec=2)
    for i, d in enumerate([1, 1, 1, 1, 9, 9, 9, 9, 9]):  # 0.5초 간격
        last = fast.add(i * 0.5, est(d))
    assert last.smoothed_cm == 9  # 최근 2초(t>=2.0)는 모두 9


def test_tracker_rate_per_minute():
    tr = DepthTracker(smooth_sec=0.1, rate_window_sec=60)
    tr.add(0, est(1))
    assert tr.add(30, est(2)).rate_cm_per_min == pytest.approx(2.0)
    # 60초 창: t=0 값은 빠지고 30→90 사이로 계산
    assert tr.add(90, est(5)).rate_cm_per_min == pytest.approx(3.0)


def test_tracker_alert_needs_seconds_over_threshold_and_latches():
    tr = DepthTracker(alert_sec=3)
    assert not tr.add(0, est(5)).alert
    assert tr.add(1, est(1)).over_sec == 0  # 끊김 → 처음부터
    assert tr.add(2, est(4)).over_sec == 0
    s = tr.add(4, est(6))
    assert s.over_sec == 2 and not s.alert
    s = tr.add(5, est(4.5))
    assert s.over_sec == 3 and s.alert
    assert tr.add(6, est(0)).alert  # 자동 해제 없음


def test_tracker_skips_unusable_samples():
    tr = DepthTracker(alert_sec=2, smooth_sec=0.1)
    tr.add(0, est(5))
    bad = tr.add(1, {"depth_cm": None, "confidence": None, "note": "NPU 오류: X"})
    assert not bad.used and bad.smoothed_cm == 5 and bad.over_sec == 1  # 직전 값 유지, 지속 유지
    low = tr.add(1.5, est(0, "낮음"))
    assert not low.used and low.smoothed_cm == 5 and not low.alert
    assert tr.add(3, est(6)).alert


def test_tracker_no_values_yet():
    s = DepthTracker().add(0, {"depth_cm": None, "confidence": None})
    assert s.smoothed_cm is None and s.to_threshold_cm is None and s.rate_cm_per_min is None
    assert sample_color(s) == "none"


def test_sample_color():
    tr = DepthTracker(smooth_sec=0.1)
    assert sample_color(tr.add(0, est(0.5))) == "normal"
    assert sample_color(tr.add(3, est(2))) == "watch"
    assert sample_color(tr.add(6, est(4))) == "alert"


def test_draw_overlay_keeps_shape():
    frame = np.zeros((432, 768, 3), dtype=np.uint8)
    sample = DepthTracker().add(1.5, est(3.2))
    sample.latency_sec = 1.1
    out = draw_overlay(frame, sample)
    assert out.shape == frame.shape and out.any() and not frame.any()


# ---------------------------------------------------------------------------
# 감시 루프
# ---------------------------------------------------------------------------


class FrameNpu:
    """받은 프레임의 밝기로 프레임 번호를 읽어 깊이 = 번호/10 cm로 답한다 (동시 호출에도 결정적)."""

    def __init__(self, fail_index=None):
        self.fail_index = fail_index
        self.lock = threading.Lock()
        self.calls = 0

    def complete(self, messages, **kwargs):
        assert kwargs.get("reasoning") is False
        url = messages[1]["content"][0]["image_url"]["url"]
        data = base64.b64decode(url.split(",", 1)[1])
        index = frame_index(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR))
        with self.lock:
            self.calls += 1
        if index == self.fail_index:
            raise RuntimeError("boom")
        return ChatResult(content=json.dumps({"depth_cm": index / 10, "confidence": "보통"}),
                          t_start=0.0, t_end=1.0)


class FakeFuture:
    def __init__(self, clock, ready_at, value):
        self.clock, self.ready_at, self.value = clock, ready_at, value

    def done(self):
        return self.clock.now >= self.ready_at - 1e-9

    def result(self):
        self.clock.now = max(self.clock.now, self.ready_at)
        return self.value


class FakeExecutor:
    """제출 즉시 계산하고, 가짜 시계로 lag초 뒤에 끝난 것으로 보이게 한다."""

    def __init__(self, clock, lag):
        self.clock, self.lag = clock, lag
        self.shut = False

    def submit(self, fn, *args):
        return FakeFuture(self.clock, self.clock.now + self.lag, fn(*args))

    def shutdown(self, wait=True, cancel_futures=False):
        self.shut = True


def realtime_monitor(video, clock, lag, **kwargs):
    executors = []

    def factory(n):
        executors.append(FakeExecutor(clock, lag))
        return executors[-1]

    mon = VideoDepthMonitor(FrameNpu(), 256, video, clock=clock, sleep=clock.sleep,
                            executor_factory=factory, **kwargs)
    return mon, executors


def test_monitor_parallel_keeps_video_order(video):
    npu = FrameNpu()
    mon = VideoDepthMonitor(npu, 256, video, interval_sec=0.5, max_in_flight=4, max_width=160)
    steps = list(mon.run(realtime=False))
    times = [s.sample.t_sec for s in steps]
    assert times == [i * 0.5 for i in range(10)]  # 5초 영상, 빠짐없이
    assert [s.sample.depth_cm for s in steps] == [i * 5 / 10 for i in range(10)]  # 순서 보장
    assert steps[0].frame.shape[1] == 160
    assert all(s.sample.latency_sec is not None for s in steps)


def test_monitor_keeps_going_after_npu_error(video):
    npu = FrameNpu(fail_index=20)  # t=2초 프레임
    steps = list(VideoDepthMonitor(npu, 256, video, interval_sec=1.0, max_in_flight=2).run(realtime=False))
    assert len(steps) == 5
    assert steps[2].sample.note == "NPU 오류: RuntimeError" and steps[2].sample.depth_cm is None
    assert steps[3].sample.depth_cm == 3.0


def test_monitor_stop_and_max_samples(video):
    mon = VideoDepthMonitor(FrameNpu(), 256, video, interval_sec=0.5, max_in_flight=3)
    assert len(list(mon.run(realtime=False, max_samples=2))) == 2
    seen = []
    mon2 = VideoDepthMonitor(FrameNpu(), 256, video, interval_sec=0.5, max_in_flight=1)
    for step in mon2.run(realtime=False, stop=lambda: len(seen) >= 3):
        seen.append(step)
    assert len(seen) == 3


def test_monitor_realtime_parallel_no_skip(video):
    """NPU 1초, 0.5초 간격, 동시 4개 → 건너뛰지 않고 0.5초마다 판정, 지연은 약 1초."""
    clock = FakeClock()
    mon, executors = realtime_monitor(video, clock, lag=1.0, interval_sec=0.5, max_in_flight=4)
    steps = list(mon.run(realtime=True))
    assert [s.sample.t_sec for s in steps] == pytest.approx([i * 0.5 for i in range(10)])
    assert mon.skipped == 0
    assert all(s.sample.latency_sec == pytest.approx(1.0, abs=0.05) for s in steps)
    assert executors[0].shut


def test_monitor_realtime_skips_when_full(video):
    """동시 1개, NPU 1.2초, 0.5초 간격 → 꽉 찬 동안의 프레임은 건너뛴다."""
    clock = FakeClock()
    mon, _ = realtime_monitor(video, clock, lag=1.2, interval_sec=0.5, max_in_flight=1)
    steps = list(mon.run(realtime=True))
    assert [s.sample.t_sec for s in steps] == pytest.approx([0.0, 1.5, 3.0, 4.5])
    assert mon.skipped > 0
    assert [s.sample.depth_cm for s in steps] == [0.0, 1.5, 3.0, 4.5]  # 그 시각의 프레임


def test_monitor_realtime_max_samples_stops_early(video):
    clock = FakeClock()
    mon, executors = realtime_monitor(video, clock, lag=1.0, interval_sec=0.5, max_in_flight=4)
    assert len(list(mon.run(realtime=True, max_samples=3))) == 3
    assert executors[0].shut


def test_monitor_from_settings(video):
    settings = WeatherSettings(api_key="x", video_source=video, video_interval_sec=0.25,
                               video_max_in_flight=6, video_smooth_sec=4, video_alert_sec=2)
    mon = VideoDepthMonitor.from_settings(FrameNpu(), 256, settings, ptype="snow")
    assert mon.source == video and mon.interval == 0.25 and mon.max_in_flight == 6
    assert mon.ptype == "snow"
    assert mon.tracker.smooth_sec == 4 and mon.tracker.alert_sec == 2
    assert VideoDepthMonitor(None, 1, video, ptype="none").ptype == "rain"
    assert mon.model is None
    assert VideoDepthMonitor.from_settings(FrameNpu(), 256, settings, model="test/depth").model == "test/depth"


def test_weather_nodes_use_depth_model_for_video(video):
    settings = replace(CHAT_SETTINGS, depth_model="test/depth")
    nodes = WeatherNodes(Rain45(), FrameNpu(), settings, WeatherSettings(api_key="x", video_source=video))
    mon = nodes._make_monitor(video, "rain")
    assert isinstance(mon, VideoDepthMonitor) and mon.model == "test/depth"


def test_default_video_settings_are_realtime():
    s = WeatherSettings(api_key="x")
    assert s.video_interval_sec == 0.5 and s.video_max_in_flight == 4


def test_monitor_rejects_bad_arguments(video):
    with pytest.raises(ValueError):
        VideoDepthMonitor(None, 1, video, interval_sec=0)
    with pytest.raises(ValueError):
        VideoDepthMonitor(None, 1, video, max_in_flight=0)


def test_monitor_stops_right_after_alert(video):
    tracker = DepthTracker(smooth_sec=0.1, alert_sec=0.5)
    mon = VideoDepthMonitor(FrameNpu(), 256, video, interval_sec=0.25, max_in_flight=2, tracker=tracker)
    steps = list(mon.run(realtime=False, stop_on_alert=True))
    # 깊이 = 프레임 번호/10 → t=4.0초부터 4cm, 0.5초 지속된 t=4.5에서 확인 후 멈춤
    assert steps[-1].sample.t_sec == 4.5 and steps[-1].sample.alert
    assert not any(s.sample.alert for s in steps[:-1])
    assert steps[-1].raw_frame is not None and frame_index(steps[-1].raw_frame) == 45


def test_monitor_max_duration(video):
    mon = VideoDepthMonitor(FrameNpu(), 256, video, interval_sec=1.0, max_in_flight=2)
    assert [s.sample.t_sec for s in mon.run(realtime=False, max_duration_sec=2.0)] == [0, 1, 2]


# ---------------------------------------------------------------------------
# watch_video / describe_scene 노드와 그래프 경로
# ---------------------------------------------------------------------------

from preciguard.config import Settings  # noqa: E402
from preciguard.prompts import SCENE_SYSTEM  # noqa: E402
from preciguard.video import VideoStep  # noqa: E402
from preciguard.weather import WeatherObservation  # noqa: E402
from preciguard.weather_graph import (  # noqa: E402
    DESCRIBE,
    build_video_graph,
    build_weather_graph,
    route_after_watch,
)
from preciguard.weather_nodes import VIDEO_STREAM_KEY, clean_scene_report, scene_facts  # noqa: E402

CHAT_SETTINGS = Settings(api_key="secret-key", chat_base_url="https://npu.invalid/v1",
                         embed_base_url="https://npu.invalid/v1", chat_model="m", embed_model="e")
NOW = datetime(2026, 12, 30, 13, 25)
SCENE_TEXT = "보고드립니다.\n[침수 상황]\n차로가 잠김. 약 5.0cm\n\n[주변 상황]\n비가 강함\n\n[주변 구조물]\n- 옹벽"


class ScriptedMonitor:
    """depths를 0.5초 간격 판정 결과로 내보내는 가짜 영상 감시기. 받은 옵션을 기록한다."""

    def __init__(self, depths, alert_sec=1.0):
        self.depths, self.alert_sec = depths, alert_sec
        self.kwargs = None
        self.skipped = 2

    def run(self, **kwargs):
        self.kwargs = kwargs
        tracker = DepthTracker(smooth_sec=0.1, alert_sec=self.alert_sec)
        for i, d in enumerate(self.depths):
            est = {"depth_cm": d, "confidence": "보통"} if d is not None else {"depth_cm": None, "note": "NPU 오류: X"}
            sample = tracker.add(i * 0.5, est)
            sample.latency_sec = 1.0
            raw = np.full((48, 64, 3), i * 10, dtype=np.uint8)
            yield VideoStep(frame=draw_overlay(raw, sample), sample=sample, raw_frame=raw)
            if kwargs.get("stop_on_alert") and sample.alert:
                return


class SceneNpu:
    def __init__(self, content=SCENE_TEXT, exc=None, finish_reason="stop"):
        self.content, self.exc, self.finish_reason = content, exc, finish_reason
        self.messages = None

    def complete(self, messages, **kwargs):
        assert messages[0]["content"] == SCENE_SYSTEM and kwargs.get("reasoning") is False
        self.messages, self.kwargs = messages, kwargs
        if self.exc:
            raise self.exc
        return ChatResult(content=self.content, finish_reason=self.finish_reason, t_start=0.0, t_end=2.0)


class Rain45:
    def fetch(self, now):
        return WeatherObservation(datetime(2026, 12, 30, 13, 0), 1, 45.0)


def nodes_with(monitor=None, chat=None, factory=None, **settings):
    ws = WeatherSettings(api_key="x", video_source="cctv.mp4", **settings)
    factory = factory or (lambda source, ptype: monitor)
    return WeatherNodes(Rain45(), chat, CHAT_SETTINGS if chat else None, ws,
                        video_monitor_factory=factory, video_realtime=False)


def run_graph(nodes):
    app = build_weather_graph(nodes)
    events, final = [], None
    for mode, chunk in app.stream(initial_weather_state(NOW), stream_mode=["custom", "values"]):
        if mode == "custom":
            events.append(chunk)
        else:
            final = chunk
    return events, final


def test_graph_confirmed_flood_goes_to_describe_scene():
    monitor = ScriptedMonitor([1, 2, 5, 5, 5, 9, 9])  # t=1.0 부터 4cm 이상, 1초 지속된 t=2.0에서 확인
    npu = SceneNpu()
    events, s = run_graph(nodes_with(monitor, chat=npu))
    assert s["route"] == ["get_weather", "assess_rain", "alert", "watch_video", "describe_scene"]
    assert monitor.kwargs == {"realtime": False, "stop_on_alert": True, "max_duration_sec": 600.0}
    assert s["video_status"] == "confirmed" and s["video_confirmed"] is True
    assert s["video_confirmed_at"] == 2.0 and s["video_depth_cm"] == 5
    assert len(s["video_samples"]) == 5  # 확인 즉시 멈춤 (뒤의 9, 9는 보지 않음)
    assert s["video_skipped"] == 2 and s["video_max_depth_cm"] == 5
    assert s["scene_frame"][:2] == b"\xff\xd8"
    # 스트림: 판정 한 장마다 이벤트
    steps = [e[VIDEO_STREAM_KEY]["step"] for e in events]
    assert [st.sample.t_sec for st in steps] == [0, 0.5, 1.0, 1.5, 2.0]
    # 상황 보고: 머리말은 버리고 세 제목부터
    assert s["scene_report"].startswith("[침수 상황]") and "[주변 구조물]" in s["scene_report"]
    assert s["scene_source"] == "npu" and s["scene_note"] == ""
    text = npu.messages[1]["content"][1]["text"]
    assert "영상 2.0초" in text and "약 5.0cm" in text and "45mm" in text
    assert npu.messages[1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg")
    assert npu.kwargs["max_tokens"] == 700
    assert [c["node"] for c in s["llm_calls"]] == ["describe_scene"]


def test_graph_not_confirmed_ends_after_watch():
    _, s = run_graph(nodes_with(ScriptedMonitor([1, 2, 3, 5, 2]), chat=SceneNpu()))
    assert s["route"][-2:] == ["alert", "watch_video"]
    assert s["video_status"] == "not_confirmed" and s["video_confirmed"] is False
    assert s["video_depth_cm"] == 2 and s["video_max_depth_cm"] == 5
    assert "확인되지 않음" in s["video_note"] and s.get("scene_report") is None
    assert s["alert"] is True  # 날씨 경고는 그대로


def test_watch_video_all_frames_failed():
    _, s = run_graph(nodes_with(ScriptedMonitor([None, None]), chat=SceneNpu()))
    assert s["video_status"] == "not_confirmed" and "모든 프레임 판정 실패" in s["video_note"]


def test_watch_video_error_does_not_set_graph_error():
    def boom(source, ptype):
        raise VideoOpenError("영상을 열 수 없습니다: https://npu.invalid/v1")

    _, s = run_graph(nodes_with(chat=SceneNpu(), factory=boom))
    assert s["route"][-1] == "watch_video"
    assert s["video_status"] == "error" and "VideoOpenError" in s["video_note"]
    assert "npu.invalid" not in s["video_note"]  # 비밀 값 가림
    assert not s.get("error")


def test_watch_video_skipped_without_npu():
    _, s = run_graph(nodes_with(ScriptedMonitor([9, 9, 9])))
    assert s["video_status"] == "skipped" and s["route"][-1] == "watch_video"


def test_watch_video_called_directly_outside_graph():
    nodes = nodes_with(ScriptedMonitor([5, 5, 5]), chat=SceneNpu())
    u = nodes.watch_video({**initial_weather_state(NOW), "video_source": "cctv.mp4"})
    assert u["video_status"] == "confirmed" and u["route"] == ["watch_video"]


def scene_state(**extra):
    return {**initial_weather_state(NOW), "precip_type": "rain", "rn1_mm": 12.0,
            "alert_reason": "사진 추정 깊이 6cm (4cm 이상)", "video_confirmed_at": 31.5,
            "video_depth_cm": 8.0, "video_rate_cm_per_min": 3.25, "scene_frame": b"\xff\xd8fake", **extra}


def test_describe_scene_npu_error_uses_template():
    nodes = nodes_with(chat=SceneNpu(exc=RuntimeError("https://npu.invalid/v1 secret-key")))
    u = nodes.describe_scene(scene_state())
    assert u["scene_source"] == "template"
    assert u["scene_note"].startswith("NPU 오류: describe_scene: RuntimeError")
    assert "secret-key" not in u["scene_note"] and "npu.invalid" not in u["scene_note"]
    assert u["scene_report"].startswith("[침수 상황]") and "약 8.0cm" in u["scene_report"]
    assert "확인 어려움" in u["scene_report"]


def test_describe_scene_uses_scene_model():
    npu = SceneNpu()
    ws = WeatherSettings(api_key="x", video_source="cctv.mp4")
    nodes = WeatherNodes(Rain45(), npu, replace(CHAT_SETTINGS, scene_model="test/scene"), ws)
    assert nodes.describe_scene(scene_state())["scene_source"] == "npu"
    assert npu.kwargs["model"] == "test/scene"


def test_describe_scene_empty_or_cut():
    u = nodes_with(chat=SceneNpu(content="   ")).describe_scene(scene_state())
    assert u["scene_source"] == "template" and u["scene_note"] == "NPU 응답이 비어 있음"
    u = nodes_with(chat=SceneNpu(finish_reason="length")).describe_scene(scene_state())
    assert u["scene_source"] == "npu" and u["scene_note"] == "설명이 길어 중간에 잘림"


def test_describe_scene_without_frame():
    u = nodes_with(chat=SceneNpu()).describe_scene(scene_state(scene_frame=None))
    assert u["scene_source"] == "template" and u["scene_note"] == "확인 시점 프레임 없음"


def test_scene_facts_and_clean():
    facts = scene_facts(scene_state(), 5.0)
    assert facts.splitlines() == [
        "- 침수 확인 시점: 영상 31.5초",
        "- 측정 수위 (최근 5초 중앙값): 약 8.0cm",
        "- 상승 속도: 분당 +3.2cm",
        "- 기상청 시간당 강수량: 12mm",
        "- 경고 원인: 사진 추정 깊이 6cm (4cm 이상)",
    ]
    assert clean_scene_report("```text\n[침수 상황]\nA\n```") == "[침수 상황]\nA"
    assert clean_scene_report("제목 없는 설명") == "제목 없는 설명"
    assert clean_scene_report("") is None


def test_route_after_watch():
    assert route_after_watch({"video_confirmed": True}) == DESCRIBE
    assert route_after_watch({"video_confirmed": False}) == "__end__"
    assert route_after_watch({}) == "__end__"


def test_video_max_sec_from_env(monkeypatch):
    monkeypatch.setenv("KMA_API_KEY", "k")
    monkeypatch.setenv("WEATHER_VIDEO_MAX_SEC", "120")
    assert load_weather_settings(use_dotenv=False).video_max_sec == 120.0
    assert WeatherSettings(api_key="x").video_max_sec == 600.0


# ---------------------------------------------------------------------------
# watch_video 뒤 사례 기반 조치 추천 (retrieve → generate → finalize | guide_fallback)
# ---------------------------------------------------------------------------

from preciguard.cases import CASES_HEADING, RECOMMEND_HEADING, split_final_answer, unsourced_notice  # noqa: E402
from preciguard.ingest import RetrievedDoc  # noqa: E402
from preciguard.monitor import WeatherMonitor  # noqa: E402
from preciguard.nodes import RECOMMEND_ERROR_MESSAGE, RAGNodes  # noqa: E402
from preciguard.prompts import GUIDE_INTRO, GUIDE_SYSTEM, GUIDE_SYSTEM_UNSOURCED  # noqa: E402
from preciguard.situation import case_query  # noqa: E402
from preciguard.weather_nodes import GUIDE_ERROR_MESSAGE  # noqa: E402

CONFIRMED = [1, 2, 5, 5, 5, 9, 9]  # t=2.0에서 침수 확인, 수위 5cm
NOT_CONFIRMED = [1, 2, 1]
GUIDE_ANSWER = f"{GUIDE_INTRO}\n[통제 여부]\n- 진입차단설비를 작동한다 (CASE-001)\n[즉시 조치]\n- 배수펌프 추가 가동 (CASE-001)\n[보고·전파]\n- 재난상황실에 전파 (CASE-001)"
RAG_TAIL = ["retrieve", "generate", "finalize"]


def case(case_id, sim):
    return RetrievedDoc(id=case_id, content=f"{case_id} 상황",
                        metadata={"case_id": case_id, "precip_type": "rain", "depth_cm": 5.0,
                                  "response": f"{case_id} 대응", "source": "가상 사례(시연용) · 실제 사건 아님"},
                        similarity=sim)


THREE_CASES = [case("CASE-001", 0.81), case("CASE-004", 0.72), case("CASE-003", 0.40)]


class CountingSceneNpu:
    """describe_scene(상황 보고)만 받는 가짜 NPU. 다른 프롬프트로 부르면 실패한다 (검색 문장 LLM 없음)."""

    def __init__(self):
        self.calls = 0

    def complete(self, messages, **kwargs):
        assert messages[0]["content"] == SCENE_SYSTEM
        self.calls += 1
        return ChatResult(content=SCENE_TEXT, finish_reason="stop", t_start=0.0, t_end=2.0)


class GuideChat:
    """RAG 노드용 가짜 채팅: generate(stream)만 쓴다."""

    def __init__(self, answer=GUIDE_ANSWER, exc=None):
        self.answer, self.exc = answer, exc
        self.generate_messages = []

    def complete(self, messages, **kwargs):
        raise AssertionError("RAG 노드는 complete를 부르지 않는다 (재작성 없음)")

    def stream(self, messages, **kwargs):
        self.generate_messages.append(messages)
        if self.exc:
            raise self.exc
        return ChatResult(content=self.answer, finish_reason="stop", t_start=0.0, t_end=3.0)


class FakeRetriever:
    def __init__(self, docs=THREE_CASES, exc=None):
        self.docs, self.exc = list(docs), exc
        self.calls = []

    def search_knowledge(self, query, precip_type=None, case_k=None, rule_k=2):
        self.calls.append(([query], case_k, precip_type))
        if self.exc:
            raise self.exc
        return list(self.docs), []


def rag_graph(depths, retriever, guide_chat=None, npu=None):
    nodes = nodes_with(ScriptedMonitor(depths), chat=npu or CountingSceneNpu())
    rag = RAGNodes(guide_chat or GuideChat(), retriever, CHAT_SETTINGS)
    return build_weather_graph(nodes, rag)


def run_rag(depths, retriever, guide_chat=None, npu=None):
    return rag_graph(depths, retriever, guide_chat, npu).invoke(initial_weather_state(NOW))


def test_graph_confirmed_flood_recommends_from_cases():
    npu, retriever, chat = CountingSceneNpu(), FakeRetriever(), GuideChat()
    s = run_rag(CONFIRMED, retriever, chat, npu)
    assert s["route"][-4:] == ["describe_scene", *RAG_TAIL]
    assert npu.calls == 1  # 상황 보고만. 검색 문장을 만드는 LLM 호출은 없다
    query = case_query(s)
    assert s["search_query"] == query and query and "[" not in query  # 상황 보고의 [침수 상황] + [주변 상황]
    assert s["question"].startswith("[상황] ") and "[영상 감시] 침수 확인" in s["question"]
    assert retriever.calls == [([query], CHAT_SETTINGS.top_k, "rain")]  # 검색 문장 + 강수형태로 검색
    cases, recommendation = split_final_answer(s["final_answer"])
    assert cases.startswith(CASES_HEADING) and all(c in cases for c in ("CASE-001", "CASE-004"))
    assert "CASE-003" not in cases  # 유사도 0.40 < 0.55 → 근거로 쓰지 않는다
    assert s["rejected"] == [{"doc_id": "CASE-003", "kind": "case", "similarity": 0.4}]
    assert recommendation == GUIDE_ANSWER and s["unsourced_items"] == 0
    assert s.get("rag_error") is None and s["error"] is None and s["no_evidence"] is False


def test_generate_gets_cases_and_situation_without_image():
    chat = GuideChat()
    s = run_rag(CONFIRMED, FakeRetriever(), chat)
    messages = chat.generate_messages[0]
    assert messages[0]["content"] == GUIDE_SYSTEM
    user = messages[1]["content"]
    assert isinstance(user, str)  # 이미지가 붙으면 list가 된다
    assert user.startswith("[과거 사례]\n[CASE-001 · 비 · 침수심 5cm · 유사도 0.81]")
    assert user.endswith(f"[현재 상황]\n{s['question']}")


def test_graph_not_confirmed_still_recommends():
    retriever = FakeRetriever()
    s = run_rag(NOT_CONFIRMED, retriever)
    assert s["route"][-4:] == ["watch_video", *RAG_TAIL]
    assert "영상에서 침수는 확인되지 않음" in retriever.calls[0][0][0]  # 상황 보고가 없으면 측정값 문장
    assert "describe_scene" not in s["route"]
    assert "[영상 감시] 침수 확인 안 됨" in s["question"] and "[상황 보고]" not in s["question"]
    assert RECOMMEND_HEADING in s["final_answer"]


@pytest.mark.parametrize("docs", [[], [case("CASE-003", 0.40)]])
def test_graph_without_evidence_generates_unsourced(docs):
    chat = GuideChat()  # 모델이 그래도 번호(CASE-001)를 붙여도 지운다
    s = run_rag(CONFIRMED, FakeRetriever(docs=docs), chat)
    assert s["route"][-3:] == ["retrieve", "generate", "finalize"]  # 근거 0건이어도 생성한다
    assert chat.generate_messages[0][0]["content"] == GUIDE_SYSTEM_UNSOURCED
    assert chat.generate_messages[0][1]["content"].startswith("[현재 상황]\n")
    cases, recommendation = split_final_answer(s["final_answer"])
    assert cases == ""  # 사례·규정 블록 없음
    assert recommendation.startswith(unsourced_notice(0.55) + "\n" + GUIDE_INTRO)
    assert "CASE-001" not in recommendation and "(출처 없음)" not in recommendation  # 맨 위 안내로 밝힌다
    assert s["no_evidence"] is True and s.get("rag_error") is None


def test_graph_retrieve_error_goes_to_fallback():
    s = run_rag(CONFIRMED, FakeRetriever(exc=RuntimeError("chroma down")))
    assert s["route"][-3:] == ["describe_scene", "retrieve", "guide_fallback"]
    assert s["rag_error"].startswith("retrieve: RuntimeError") and s["error"] is None
    assert s["final_answer"] == GUIDE_ERROR_MESSAGE and s["no_evidence"] is False


def test_graph_generate_error_still_shows_cases():
    s = run_rag(CONFIRMED, FakeRetriever(), GuideChat(exc=RuntimeError("npu down")))
    assert s["route"][-2:] == ["generate", "finalize"]
    assert s["rag_error"].startswith("generate: RuntimeError") and s["error"] is None
    cases, recommendation = split_final_answer(s["final_answer"])
    assert "CASE-001" in cases and recommendation == RECOMMEND_ERROR_MESSAGE
    assert s["recommend_error"] == f"생성 오류: {s['rag_error']}"


def test_monitor_records_recommend_error(tmp_path):
    monitor = WeatherMonitor(rag_graph(CONFIRMED, FakeRetriever(), GuideChat(answer="")), tmp_path / "log.jsonl",
                             tmp_path / "status.json", tmp_path / "scenes")
    r = monitor.run_once(NOW)
    assert r["recommend_error"] == "빈 답변" and RECOMMEND_ERROR_MESSAGE in r["final_answer"]


def test_monitor_records_recommendation(tmp_path):
    monitor = WeatherMonitor(rag_graph(CONFIRMED, FakeRetriever()), tmp_path / "log.jsonl",
                             tmp_path / "status.json", tmp_path / "scenes")
    r = monitor.run_once(NOW)
    assert r["search_query"] and r.get("rag_error") is None
    assert r["documents"][0] == {"case_id": "CASE-001", "precip_type": "rain", "similarity": 0.81}
    assert r["rules"] == []  # 규정·지침 요약도 함께 남긴다 (이 가짜 검색기는 규정 0건)
    assert [d["case_id"] for d in r["documents"]] == ["CASE-001", "CASE-004"]
    assert r["rejected"] == [{"doc_id": "CASE-003", "kind": "case", "similarity": 0.4}]
    assert r["no_evidence"] is False and r["unsourced_items"] == 0
    assert r["final_answer"].startswith(CASES_HEADING) and r["recommend_error"] == ""
    for removed in ("doc_sufficient", "answer_sufficient", "retry_count", "grade_reason", "query_source"):
        assert removed not in r
    logged = json.loads((tmp_path / "log.jsonl").read_text(encoding="utf-8"))
    assert logged["final_answer"] == r["final_answer"]


def test_monitor_without_rag_has_no_rag_fields(tmp_path):
    monitor = WeatherMonitor(build_weather_graph(nodes_with(ScriptedMonitor(CONFIRMED), chat=SceneNpu())),
                             tmp_path / "log.jsonl", tmp_path / "status.json", tmp_path / "scenes")
    r = monitor.run_once(NOW)
    assert "documents" not in r and "search_query" not in r and "final_answer" not in r


# ---------------------------------------------------------------------------
# 다시 보기: watch_video부터 다시 실행 (build_video_graph)
# ---------------------------------------------------------------------------


def alerted_state(**extra):
    """경고까지 끝난 State (날씨·판정·경고 노드는 다시 실행하지 않는다)."""
    return {**initial_weather_state(NOW), "precip_type": "rain", "rn1_mm": 45.0, "alert": True,
            "alert_reason": "기상청 강수량 45mm", "video_source": "cctv.mp4",
            "route": ["get_weather", "assess_rain", "alert"], **extra}


def test_video_graph_starts_at_watch_video_and_runs_rag():
    nodes = nodes_with(ScriptedMonitor(CONFIRMED), chat=CountingSceneNpu())
    app = build_video_graph(nodes, RAGNodes(GuideChat(), FakeRetriever(), CHAT_SETTINGS))
    assert "get_weather" not in app.get_graph().nodes and "alert" not in app.get_graph().nodes
    s = app.invoke(alerted_state())
    assert s["route"] == ["get_weather", "assess_rain", "alert",
                          "watch_video", "describe_scene", "retrieve", "generate", "finalize"]
    assert s["video_status"] == "confirmed" and s["scene_source"] == "npu"
    assert "CASE-001" in split_final_answer(s["final_answer"])[0]


def test_video_graph_branches_like_weather_graph():
    s = build_video_graph(nodes_with(ScriptedMonitor(NOT_CONFIRMED), chat=SceneNpu())).invoke(alerted_state())
    assert s["route"][-1] == "watch_video" and s["video_status"] == "not_confirmed"  # RAG 없음: 미확인이면 끝
    nodes = nodes_with(ScriptedMonitor(NOT_CONFIRMED), chat=CountingSceneNpu())
    s = build_video_graph(nodes, RAGNodes(GuideChat(), FakeRetriever(), CHAT_SETTINGS)).invoke(alerted_state())
    assert s["route"][-4:] == ["watch_video", "retrieve", "generate", "finalize"]  # 미확인이면 상황 보고 생략
