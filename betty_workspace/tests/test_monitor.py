"""날씨 자동 감시 테스트. 그래프와 시계는 가짜를 쓴다."""

import json
from datetime import datetime, timedelta

import pytest

from preciguard.monitor import (
    EVENT_ALERT,
    EVENT_CONTINUE,
    EVENT_RELEASE,
    WeatherMonitor,
    decide_event,
    read_records,
    read_status,
)
from scripts.weather_monitor import format_record, parse_args

T0 = datetime(2026, 12, 30, 13, 25)


def dt(minutes):
    return T0 + timedelta(minutes=minutes)


class FakeClock:
    def __init__(self, start=T0):
        self.now = start
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += timedelta(seconds=seconds)


def weather_state(now, *, alert=False, error=None, next_in=60, ptype="rain", rn1=12.0, level="180m", **extra):
    s = {"checked_at": now, "observed_at": now.replace(minute=0), "precip_type": ptype, "rn1_mm": rn1,
         "level": "alert" if alert else level, "alert": alert, "route": ["get_weather", "schedule"],
         "next_check_at": now + timedelta(minutes=next_in) if next_in is not None else None}
    if alert:
        s["alert_reason"] = "기상청 강수량 45mm (40mm 이상)"
    if error:
        s["error"] = error
    s.update(extra)
    return s


class FakeApp:
    """stream(안에서 invoke)마다 scripts의 다음 함수(now → State)를 부른다."""

    def __init__(self, *scripts):
        self.scripts = list(scripts)
        self.calls = []

    def invoke(self, initial):
        now = initial["checked_at"]
        self.calls.append(now)
        fn = self.scripts[min(len(self.calls) - 1, len(self.scripts) - 1)]
        return fn(now)

    def stream(self, initial, stream_mode=None):
        """감시는 stream으로 실행한다: 시작 State → 최종 State."""
        yield "values", initial
        yield "values", self.invoke(initial)


def make(tmp_path, app, clock=None, **kwargs):
    clock = clock or FakeClock()
    mon = WeatherMonitor(app, tmp_path / "log.jsonl", tmp_path / "status.json", tmp_path / "scenes",
                         clock=clock, sleep=clock.sleep, **kwargs)
    return mon, clock


# ---------------------------------------------------------------------------
# 이벤트
# ---------------------------------------------------------------------------


def test_decide_event():
    assert decide_event(False, {"alert": True}) == EVENT_ALERT
    assert decide_event(True, {"alert": True}) == EVENT_CONTINUE
    assert decide_event(True, {"alert": False}) == EVENT_RELEASE
    assert decide_event(True, {"alert": False, "error": "get_weather: X"}) is None  # 날씨 모름
    assert decide_event(False, {"alert": False}) is None


# ---------------------------------------------------------------------------
# 측정 1회
# ---------------------------------------------------------------------------


def test_run_once_writes_log_and_status(tmp_path):
    app = FakeApp(lambda now: weather_state(now, next_in=165))
    mon, _ = make(tmp_path, app)
    r = mon.run_once()
    assert app.calls == [T0]
    assert r["checked_at"] == "2026-12-30T13:25:00" and r["next_check_at"] == "2026-12-30T16:10:00"
    assert r["event"] is None and "duration_sec" in r
    assert read_records(tmp_path / "log.jsonl") == [r]
    st = read_status(tmp_path / "status.json")
    assert st["state"] == "waiting"
    assert st["last_checked_at"] == "2026-12-30T13:25:00"
    assert st["last_observed_at"] == "2026-12-30T13:00:00"
    assert st["next_check_at"] == "2026-12-30T16:10:00" and st["last_level"] == "180m"


def test_event_sequence_alert_continue_release(tmp_path):
    app = FakeApp(
        lambda now: weather_state(now),
        lambda now: weather_state(now, alert=True),
        lambda now: weather_state(now, alert=True),
        lambda now: weather_state(now, error="get_weather: KmaApiError"),  # 오류는 해제가 아님
        lambda now: weather_state(now, ptype="none", rn1=0.0, level="normal"),
    )
    mon, clock = make(tmp_path, app)
    events = []
    for i in range(5):
        clock.now = dt(60 * i)
        events.append(mon.run_once()["event"])
    assert events == [None, EVENT_ALERT, EVENT_CONTINUE, None, EVENT_RELEASE]
    # 오류 측정은 날씨를 모르므로 직전 경고 상태를 그대로 두고, 다음 정상 측정에서 해제를 알린다
    assert read_status(tmp_path / "status.json")["last_alert"] is False


def test_error_keeps_alert_state_and_status(tmp_path):
    app = FakeApp(lambda now: weather_state(now, alert=True),
                  lambda now: weather_state(now, error="get_weather: KmaApiError"),
                  lambda now: weather_state(now, error="get_weather: KmaApiError"),
                  lambda now: weather_state(now, alert=True))
    mon, clock = make(tmp_path, app)
    mon.run_once()
    for i in (1, 2):
        clock.now = dt(30 * i)
        assert mon.run_once()["event"] is None
        assert mon.prev_alert is True and read_status(tmp_path / "status.json")["last_alert"] is True
    clock.now = dt(90)
    assert mon.run_once()["event"] == EVENT_CONTINUE  # 오류 뒤 다시 경고면 '지속' (발생 메일이 또 가지 않음)


def test_prev_alert_restored_past_error_records(tmp_path):
    lines = [{"checked_at": "2026-12-30T12:10:00", "alert": True, "level": "alert"},
             {"checked_at": "2026-12-30T12:40:00", "alert": False, "error": "get_weather: KmaApiError"}]
    (tmp_path / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    mon, _ = make(tmp_path, FakeApp(lambda now: weather_state(now)))
    assert mon.prev_alert is True  # 마지막 기록이 오류여도 그 앞의 경고를 이어받는다
    assert mon.status["last_checked_at"] == "2026-12-30T12:40:00"  # 마지막 조회 시각은 오류 기록 그대로
    assert mon.run_once()["event"] == EVENT_RELEASE


def test_release_right_after_alert(tmp_path):
    app = FakeApp(lambda now: weather_state(now, alert=True),
                  lambda now: weather_state(now, ptype="none", rn1=0.0, level="normal"))
    mon, _ = make(tmp_path, app)
    mon.run_once()
    r = mon.run_once()
    assert r["event"] == EVENT_RELEASE
    assert read_status(tmp_path / "status.json")["last_event"] == EVENT_RELEASE


def test_prev_alert_restored_from_log(tmp_path):
    (tmp_path / "log.jsonl").write_text(
        json.dumps({"checked_at": "2026-12-30T12:10:00", "alert": True, "level": "alert"}) + "\n", encoding="utf-8")
    mon, _ = make(tmp_path, FakeApp(lambda now: weather_state(now)))
    assert mon.prev_alert is True and mon.status["last_checked_at"] == "2026-12-30T12:10:00"
    assert mon.run_once()["event"] == EVENT_RELEASE


def test_scene_frame_saved_and_big_fields_left_out(tmp_path):
    app = FakeApp(lambda now: weather_state(now, alert=True, scene_frame=b"\xff\xd8jpeg",
                                            scene_report="[침수 상황]\nA", video_samples=[{"t_sec": 0}],
                                            video_status="confirmed", video_confirmed_at=31.5))
    mon, _ = make(tmp_path, app)
    r = mon.run_once()
    assert r["scene_frame_path"].endswith("scene_20261230_132500.jpg")
    assert (tmp_path / "scenes" / "scene_20261230_132500.jpg").read_bytes() == b"\xff\xd8jpeg"
    assert "scene_frame" not in r and "video_samples" not in r
    assert r["scene_report"] == "[침수 상황]\nA" and r["video_confirmed_at"] == 31.5


def test_graph_exception_recorded_and_retried(tmp_path):
    def boom(now):
        raise RuntimeError("https://secret.invalid key=abc")

    mon, _ = make(tmp_path, FakeApp(boom), error_retry_minutes=30)
    r = mon.run_once()
    assert r["error"] == "graph: RuntimeError" and "secret" not in json.dumps(r)
    assert r["next_check_at"] == "2026-12-30T13:55:00"


def test_clear_weather_level_is_normal(tmp_path):
    def clear(now):
        s = weather_state(now, ptype="none", rn1=0.0)
        del s["level"]  # 맑음은 판정 노드를 거치지 않는다
        return s

    mon, _ = make(tmp_path, FakeApp(clear))
    assert mon.run_once()["level"] == "normal"
    assert read_status(tmp_path / "status.json")["last_level"] == "normal"


def test_missing_next_check_uses_retry(tmp_path):
    mon, _ = make(tmp_path, FakeApp(lambda now: weather_state(now, next_in=None)))
    assert mon.run_once()["next_check_at"] == "2026-12-30T13:55:00"


def test_read_records_skips_broken_lines(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_text('{"a": 1}\nnot json\n\n{"a": 2}\n{"a": 3}\n', encoding="utf-8")
    assert [r["a"] for r in read_records(path)] == [1, 2, 3]
    assert [r["a"] for r in read_records(path, limit=2)] == [2, 3]
    assert read_records(tmp_path / "none.jsonl") == []
    assert read_status(tmp_path / "none.json") is None


# ---------------------------------------------------------------------------
# 반복
# ---------------------------------------------------------------------------


def test_run_forever_waits_until_next_check_with_heartbeat(tmp_path):
    app = FakeApp(lambda now: weather_state(now, next_in=3))  # 3분 뒤 다음 측정
    mon, clock = make(tmp_path, app, heartbeat_sec=60)
    assert mon.run_forever(max_runs=3) == 3
    assert app.calls == [T0, dt(3), dt(6)]
    assert clock.slept == [60, 60, 60, 60, 60, 60]  # 3분을 1분씩 (heartbeat) 두 번
    assert read_status(tmp_path / "status.json")["state"] == "stopped"
    assert len(read_records(tmp_path / "log.jsonl")) == 3


def test_run_forever_partial_wait_and_stop(tmp_path):
    app = FakeApp(lambda now: weather_state(now, next_in=1.5))  # 90초
    mon, clock = make(tmp_path, app, heartbeat_sec=60)
    mon.run_forever(stop=lambda: len(app.calls) >= 2 and clock.now >= dt(1.5))
    assert app.calls == [T0, dt(1.5)]
    assert clock.slept[:2] == [60, 30]


def test_run_forever_once_does_not_wait(tmp_path):
    mon, clock = make(tmp_path, FakeApp(lambda now: weather_state(now, next_in=300)))
    assert mon.run_forever(max_runs=1) == 1
    assert clock.slept == []


def test_run_forever_marks_stopped_on_interrupt(tmp_path):
    clock = FakeClock()

    def interrupt(seconds):
        raise KeyboardInterrupt

    mon = WeatherMonitor(FakeApp(lambda now: weather_state(now)), tmp_path / "log.jsonl",
                         tmp_path / "status.json", tmp_path / "scenes", clock=clock, sleep=interrupt)
    with pytest.raises(KeyboardInterrupt):
        mon.run_forever()
    assert read_status(tmp_path / "status.json")["state"] == "stopped"


# ---------------------------------------------------------------------------
# CLI 출력
# ---------------------------------------------------------------------------


def test_format_record():
    r = {"checked_at": "2026-12-30T13:25:00", "observed_at": "2026-12-30T13:00:00", "precip_type": "rain",
         "rn1_mm": 45.0, "alert": True, "level": "alert", "next_check_at": "2026-12-30T14:10:00",
         "duration_sec": 38.2, "event": EVENT_ALERT, "alert_reason": "기상청 강수량 45mm (40mm 이상)",
         "video_status": "confirmed", "video_confirmed_at": 33.0, "video_depth_cm": 5.0,
         "scene_report": "[침수 상황]\n잠김"}
    text = format_record(r)
    assert text.startswith("[2026-12-30 13:25] 관측 13:00 · 비 45mm · 판정 경고 · 다음 조회 2026-12-30 14:10")
    assert "⚠ 경고 발생 (기상청 강수량 45mm" in text
    assert "영상 33.0초에 침수 확인, 수위 약 5.0cm" in text and "      [침수 상황]\n      잠김" in text
    err = format_record({"checked_at": "2026-12-30T13:25:00", "error": "get_weather: KmaApiError",
                         "next_check_at": "2026-12-30T13:55:00", "duration_sec": 0.3})
    assert "관측 오류: get_weather: KmaApiError" in err


def test_cli_level_text():
    from scripts.weather_monitor import level_text

    assert level_text("normal") == "정상(정시 측정)" and level_text("120m") == "주의(2시간 간격)"
    assert level_text("90m") == "주의(90분 간격)" and level_text(None) == "-"


def test_parse_args():
    assert parse_args(["--once", "--no-npu"]).once is True
    assert parse_args([]).once is False
