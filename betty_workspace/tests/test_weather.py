"""날씨 감시 테스트. 기상청 API·NPU(LLM)는 모두 가짜를 쓴다."""

import json
import random
from dataclasses import replace
from datetime import datetime

import pytest

from preciguard.clients import ChatResult
from preciguard.config import Settings, WeatherSettings, parse_check_times
from preciguard.prompts import DEPTH_SYSTEM
from preciguard.weather import (
    ALERT,
    KmaApiError,
    KmaClient,
    WeatherObservation,
    depth_level,
    ncst_base,
    next_check_at,
    parse_depth,
    parse_rn1,
    pick_image,
    precip_type,
    rain_level,
    shorter_level,
    snow_level,
    upcoming_checks,
)
from preciguard.weather_graph import (
    ASSESS_MIXED,
    ASSESS_RAIN,
    ASSESS_SNOW,
    ESTIMATE,
    SCHEDULE,
    route_after_assess,
    route_after_estimate,
    build_weather_graph,
    route_after_weather,
    invoke_traced,
)
from preciguard.state import initial_weather_state
from preciguard.situation import case_query, scene_sections, situation_text
from preciguard.weather_nodes import ALERT_MESSAGE, WeatherNodes

KEY = "abc+/=KEY"
WEATHER = WeatherSettings(api_key=KEY)


def dt(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M")


# ---------------------------------------------------------------------------
# 판정 기준
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mm, expected",
    [(0, None), (9.9, None), (10, 180), (19.9, 180), (20, 120), (29.9, 120),
     (30, 60), (39.9, 60), (40, ALERT), (80, ALERT)],
)
def test_rain_level(mm, expected):
    assert rain_level(mm) == expected


@pytest.mark.parametrize(
    "cm, expected",
    [(0, None), (0.9, None), (1, 180), (1.9, 180), (2, 120), (2.9, 120),
     (3, 60), (3.9, 60), (4, ALERT), (10, ALERT)],
)
def test_snow_level(cm, expected):
    assert snow_level(cm) == expected


@pytest.mark.parametrize(
    "a, b, expected",
    [(None, None, None), (None, 180, 180), (120, None, 120), (180, 60, 60), (60, ALERT, ALERT)],
)
def test_shorter_level(a, b, expected):
    assert shorter_level(a, b) == expected


@pytest.mark.parametrize(
    "pty, expected",
    [(0, "none"), (1, "rain"), (5, "rain"), (3, "snow"), (7, "snow"), (2, "mixed"), (6, "mixed")],
)
def test_precip_type(pty, expected):
    assert precip_type(pty) == expected


@pytest.mark.parametrize(
    "value, expected",
    [("0", 0.0), ("12.5", 12.5), ("강수없음", 0.0), ("1mm 미만", 0.5), ("3.0mm", 3.0),
     ("-998.9", None), ("999", None), ("", None), (None, None), ("abc", None)],
)
def test_parse_rn1(value, expected):
    assert parse_rn1(value) == expected


def test_parse_check_times():
    times = parse_check_times(" 18:10, 00:10,06:10,12:10,06:10 ")
    assert [t.strftime("%H:%M") for t in times] == ["00:10", "06:10", "12:10", "18:10"]
    with pytest.raises(ValueError):
        parse_check_times("24:10")
    with pytest.raises(ValueError):
        parse_check_times(" , ")


# ---------------------------------------------------------------------------
# 측정 시각
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "now, base",
    [("2026-12-30 06:09", "2026-12-30 05:00"), ("2026-12-30 06:10", "2026-12-30 06:00"),
     ("2026-12-30 00:05", "2026-12-29 23:00")],
)
def test_ncst_base(now, base):
    assert ncst_base(dt(now)) == dt(base)


@pytest.mark.parametrize(
    "now, level, expected",
    [
        ("2026-12-30 05:59", None, "2026-12-30 06:10"),  # 정시
        ("2026-12-30 06:10", None, "2026-12-30 12:10"),  # 같은 시각은 제외
        ("2026-12-30 23:30", None, "2026-12-31 00:10"),  # 다음 날
        ("2026-12-30 13:25", 60, "2026-12-30 14:10"),  # 매시 10분에 맞춤
        ("2026-12-30 13:05", 60, "2026-12-30 14:10"),
        ("2026-12-30 13:25", 120, "2026-12-30 15:10"),
        ("2026-12-30 05:00", 180, "2026-12-30 06:10"),  # 간격(08:10)보다 정시가 이르면 정시
        ("2026-12-30 13:25", ALERT, "2026-12-30 14:10"),  # 경고 뒤 1시간
        ("2026-12-30 17:40", ALERT, "2026-12-30 18:10"),
    ],
)
def test_next_check_at(now, level, expected):
    assert next_check_at(dt(now), level, WEATHER) == dt(expected)


def test_next_check_at_error_retries_after_30_minutes():
    assert next_check_at(dt("2026-12-30 13:25"), 60, WEATHER, error=True) == dt("2026-12-30 13:55")


def test_load_weather_settings_reads_env(monkeypatch):
    from preciguard.config import KMA_ULTRA_SRT_NCST_URL, load_weather_settings

    for name in ("WEATHER_NX", "WEATHER_NY", "WEATHER_CHECK_TIMES", "WEATHER_SNOW_RATIO", "KMA_NCST_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KMA_API_KEY", KEY)
    assert load_weather_settings(use_dotenv=False).base_url == KMA_ULTRA_SRT_NCST_URL

    monkeypatch.setenv("KMA_NCST_URL", "https://kma.example.invalid/ncst")
    monkeypatch.setenv("WEATHER_CHECK_TIMES", "09:10")
    monkeypatch.setenv("WEATHER_SNOW_RATIO", "0.8")
    s = load_weather_settings(use_dotenv=False)
    assert s.base_url == "https://kma.example.invalid/ncst"
    assert [t.strftime("%H:%M") for t in s.check_times] == ["09:10"]
    assert s.snow_ratio == 0.8


def test_next_check_at_custom_times():
    custom = WeatherSettings(api_key=KEY, check_times=parse_check_times("09:10,21:10"))
    assert next_check_at(dt("2026-12-30 10:00"), None, custom) == dt("2026-12-30 21:10")


# ---------------------------------------------------------------------------
# 기상청 클라이언트 (가짜 세션)
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, data=None, json_error=False):
        self.data = data
        self.json_error = json_error

    def raise_for_status(self):
        pass

    def json(self):
        if self.json_error:
            raise ValueError("not json")
        return self.data


def kma_body(code="00", items=None):
    return {
        "response": {
            "header": {"resultCode": code, "resultMsg": "MSG"},
            "body": {"items": {"item": items or []}},
        }
    }


def ncst_items(pty="0", rn1="0"):
    return [
        {"category": "PTY", "obsrValue": pty},
        {"category": "RN1", "obsrValue": rn1},
        {"category": "T1H", "obsrValue": "1.5"},
    ]


class FakeSession:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.params = []

    def get(self, url, params=None, timeout=None):
        self.params.append(params)
        return self.responses.pop(0)


def test_kma_client_parses_observation():
    session = FakeSession(FakeResponse(kma_body(items=ncst_items("1", "42.5"))))
    obs = KmaClient(WEATHER, session).fetch(dt("2026-12-30 13:25"))
    assert obs == WeatherObservation(dt("2026-12-30 13:00"), 1, 42.5)
    p = session.params[0]
    assert (p["base_date"], p["base_time"], p["nx"], p["ny"]) == ("20261230", "1300", 62, 124)
    assert p["serviceKey"] == KEY and p["dataType"] == "JSON"


def test_kma_client_falls_back_to_previous_hour_when_no_data():
    session = FakeSession(
        FakeResponse(kma_body(code="03")), FakeResponse(kma_body(items=ncst_items("3", "2")))
    )
    obs = KmaClient(WEATHER, session).fetch(dt("2026-12-30 13:15"))
    assert [p["base_time"] for p in session.params] == ["1300", "1200"]
    assert obs.observed_at == dt("2026-12-30 12:00")
    assert (obs.pty, obs.rn1_mm) == (3, 2.0)


def test_kma_client_missing_rn1_without_precip_is_zero():
    session = FakeSession(FakeResponse(kma_body(items=ncst_items("0", "-998.9"))))
    assert KmaClient(WEATHER, session).fetch(dt("2026-12-30 13:25")).rn1_mm == 0.0


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(kma_body(code="30")),  # 인증키 오류 등
        FakeResponse(json_error=True),  # XML 응답
        FakeResponse({"oops": 1}),
        FakeResponse(kma_body(items=[{"category": "RN1", "obsrValue": "0"}])),  # PTY 없음
        FakeResponse(kma_body(items=ncst_items("1", "-998.9"))),  # 비인데 RN1 결측
    ],
)
def test_kma_client_errors(response):
    with pytest.raises(KmaApiError):
        KmaClient(WEATHER, FakeSession(response)).fetch(dt("2026-12-30 13:25"))


# ---------------------------------------------------------------------------
# 사진 깊이 판정 도우미
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cm, expected",
    [(0, None), (0.9, None), (1, 180), (2, 120), (3, 60), (3.9, 60), (4, ALERT), (30, ALERT)],
)
def test_depth_level(cm, expected):
    assert depth_level(cm) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"depth_cm": 6, "confidence": "보통", "reason": "r"}', (6.0, "보통")),
        ('```json\n{"depth_cm": "2.5cm", "confidence": "high"}\n```', (2.5, "높음")),
        ('설명 {"depth_cm": 0, "confidence": "낮음"} 끝', (0.0, "낮음")),
        ('{"depth_cm": 3}', (3.0, "낮음")),  # 신뢰도 없음 → 낮음
    ],
)
def test_parse_depth(text, expected):
    d = parse_depth(text)
    assert (d["depth_cm"], d["confidence"]) == expected


@pytest.mark.parametrize(
    "text", ["", "깊이 5cm", '{"confidence": "높음"}', '{"depth_cm": -1}', '{"depth_cm": "많음"}', "{bad"]
)
def test_parse_depth_invalid(text):
    assert parse_depth(text) is None


def make_image_dir(tmp_path, rain=("1.png", "2.jpg"), snow=("1.png",)):
    for folder, names in (("폭우", rain), ("폭설", snow)):
        (tmp_path / folder).mkdir(exist_ok=True)
        for name in names:
            (tmp_path / folder / name).write_bytes(b"\x89PNG fake")
    (tmp_path / "폭우" / "memo.txt").write_text("not image", encoding="utf-8")
    return tmp_path


def test_pick_image_by_type(tmp_path):
    d = make_image_dir(tmp_path)
    assert pick_image(d, "rain", random.Random(0)).parent.name == "폭우"
    assert pick_image(d, "mixed", random.Random(0)).parent.name == "폭우"  # 진눈깨비 → 폭우
    assert pick_image(d, "snow", random.Random(0)).parent.name == "폭설"
    assert pick_image(d, "none") is None


def test_pick_image_random_and_filters_extensions(tmp_path):
    d = make_image_dir(tmp_path)
    picked = {pick_image(d, "rain", random.Random(seed)).name for seed in range(30)}
    assert picked == {"1.png", "2.jpg"}  # memo.txt 제외, 두 장 모두 뽑힘


def test_pick_image_missing_folder(tmp_path):
    assert pick_image(tmp_path, "rain") is None
    (tmp_path / "폭우").mkdir()
    assert pick_image(tmp_path, "rain") is None


# ---------------------------------------------------------------------------
# 그래프 (가짜 날씨·NPU)
# ---------------------------------------------------------------------------

CHAT_SETTINGS = Settings(
    api_key="sk-test",
    chat_base_url="https://rngd.example.invalid/v1",
    embed_base_url="https://rngd.example.invalid/v1",
    chat_model="test/chat",
    embed_model="test/embed",
)


def result(content):
    return ChatResult(content=content, finish_reason="stop", completion_tokens=5, t_start=0.0, t_end=0.1)


class FakeWeather:
    def __init__(self, obs=None, exc=None):
        self.obs = obs
        self.exc = exc
        self.calls = []

    def fetch(self, now):
        self.calls.append(now)
        if self.exc:
            raise self.exc
        return self.obs


class FakeNpu:
    """깊이 추정 호출을 받아 정해진 답을 돌려준다. 받은 사진 이름과 문구를 기록한다."""

    def __init__(self, depth=None, confidence="보통", content=None, exc=None):
        self.content = content if content is not None else json.dumps(
            {"depth_cm": depth, "confidence": confidence, "reason": "연석 대비"}, ensure_ascii=False
        )
        self.exc = exc
        self.images = []
        self.texts = []
        self.models = []

    def complete(self, messages, **kwargs):
        self.models.append(kwargs.get("model"))
        assert messages[0]["content"] == DEPTH_SYSTEM
        assert kwargs.get("reasoning") is False
        parts = messages[1]["content"]
        assert parts[0]["type"] == "image_url"
        assert parts[0]["image_url"]["url"].startswith("data:image/")
        self.texts.append(parts[1]["text"])
        if self.exc:
            raise self.exc
        return result(self.content)


NOW = dt("2026-12-30 13:25")


def run(weather, chat=None, now=NOW, weather_settings=WEATHER, image_dir=None, chat_settings=CHAT_SETTINGS):
    if image_dir is not None:
        weather_settings = WeatherSettings(**{**weather_settings.__dict__, "image_dir": image_dir})
    nodes = WeatherNodes(
        weather, chat, chat_settings if chat else None, weather_settings, rng=random.Random(0),
        video_monitor_factory=lambda source, ptype: NoVideo(),  # 실제 영상을 열지 않는다
    )
    return invoke_traced(build_weather_graph(nodes), initial_weather_state(now))


class NoVideo:
    """판정 결과 없이 바로 끝나는 영상 감시기 (경고 뒤 watch_video → 미확인 → END)."""

    skipped = 0

    def run(self, **kwargs):
        return iter(())


def obs(pty, rn1):
    return FakeWeather(WeatherObservation(dt("2026-12-30 13:00"), pty, rn1))


# -- 맑음 / 기상청 40mm 경고 ---------------------------------------------------


def test_clear_weather_goes_to_schedule_without_photo():
    npu = FakeNpu(depth=10)
    s = run(obs(0, 0.0), chat=npu)
    assert s["route"] == ["get_weather", "schedule"]
    assert s["alert"] is False
    assert s["next_check_at"] == dt("2026-12-30 18:10")
    assert npu.texts == [] and s["llm_calls"] == []


@pytest.mark.parametrize(
    "pty, assess", [(1, "assess_rain"), (3, "assess_snow"), (2, "assess_mixed")]
)
def test_kma_40mm_alerts_without_photo(pty, assess):
    npu = FakeNpu(depth=0)
    s = run(obs(pty, 40.0), chat=npu)
    assert s["route"] == ["get_weather", assess, "alert", "watch_video"]
    assert s["alert"] is True
    assert s["alert_message"] == ALERT_MESSAGE == "activate live CCTV"
    assert s["judged_by"] == "kma"
    assert s["alert_reason"] == "기상청 강수량 40mm (40mm 이상)"
    assert s["next_check_at"] == dt("2026-12-30 14:10")
    assert npu.texts == []  # 사진을 보지 않음


# -- 사진 판정 -----------------------------------------------------------------


def test_photo_4cm_alerts(tmp_path):
    npu = FakeNpu(depth=4)
    s = run(obs(1, 12.0), chat=npu, image_dir=make_image_dir(tmp_path))
    assert s["route"] == ["get_weather", "assess_rain", "estimate_depth", "alert", "watch_video"]
    assert s["alert"] is True
    assert s["judged_by"] == "image"
    assert s["depth_cm"] == 4.0 and s["depth_confidence"] == "보통"
    assert s["alert_reason"] == "사진 추정 깊이 4cm (4cm 이상)"
    assert [c["node"] for c in s["llm_calls"]] == ["estimate_depth"]
    assert npu.models == ["test/chat"]  # 깊이 판정 모델을 따로 정하지 않으면 채팅 모델


def test_photo_uses_depth_model(tmp_path):
    npu = FakeNpu(depth=4)
    settings = replace(CHAT_SETTINGS, depth_model="test/depth")
    run(obs(1, 12.0), chat=npu, image_dir=make_image_dir(tmp_path), chat_settings=settings)
    assert npu.models == ["test/depth"]


@pytest.mark.parametrize(
    "depth, level, next_at",
    [(3.9, "60m", "2026-12-30 14:10"), (2.5, "120m", "2026-12-30 15:10"),
     (1.0, "180m", "2026-12-30 16:10"), (0.5, "normal", "2026-12-30 18:10")],
)
def test_photo_decides_interval(tmp_path, depth, level, next_at):
    # 기상청 기준표로는 35mm → 1시간이지만, 사진 판정이 기준
    s = run(obs(1, 35.0), chat=FakeNpu(depth=depth), image_dir=make_image_dir(tmp_path))
    assert s["route"] == ["get_weather", "assess_rain", "estimate_depth", "schedule"]
    assert s["judged_by"] == "image"
    assert s["level"] == level
    assert s["next_check_at"] == dt(next_at)
    assert s["alert"] is False


@pytest.mark.parametrize(
    "pty, folder, word", [(1, "폭우", "물"), (3, "폭설", "눈"), (2, "폭우", "물")]
)
def test_photo_folder_by_precip_type(tmp_path, pty, folder, word):
    npu = FakeNpu(depth=0)
    s = run(obs(pty, 1.0), chat=npu, image_dir=make_image_dir(tmp_path))
    assert s["image_path"].replace("\\", "/").split("/")[-2] == folder
    assert f"쌓인 {word}의 깊이" in npu.texts[0]


# -- 사진 판정 실패 → 기상청 기준표 --------------------------------------------


@pytest.mark.parametrize(
    "npu, note",
    [
        (FakeNpu(depth=10, confidence="낮음"), "사진 추정 신뢰도 낮음"),
        (FakeNpu(content="잘 모르겠습니다"), "NPU 응답을 읽을 수 없음"),
        (FakeNpu(exc=RuntimeError("timeout sk-test")), "NPU 오류"),
    ],
)
def test_photo_failure_falls_back_to_kma_table(tmp_path, npu, note):
    s = run(obs(1, 25.0), chat=npu, image_dir=make_image_dir(tmp_path))  # 기준표: 20mm 이상 → 2시간
    assert s["route"] == ["get_weather", "assess_rain", "estimate_depth", "schedule"]
    assert s["judged_by"] == "kma_fallback"
    assert s["depth_note"].startswith(note)
    assert "sk-test" not in s["depth_note"]
    assert s["level"] == "120m"
    assert not s.get("error")  # 관측 오류가 아니므로 30분 재시도로 바뀌지 않음
    assert s["next_check_at"] == dt("2026-12-30 15:10")


def test_no_photo_falls_back_to_kma_table(tmp_path):
    npu = FakeNpu(depth=10)
    s = run(obs(1, 12.0), chat=npu, image_dir=tmp_path)  # 폴더 없음
    assert s["judged_by"] == "kma_fallback" and s["depth_note"] == "사진 없음"
    assert s["level"] == "180m"
    assert npu.texts == []


def test_no_npu_falls_back_to_kma_table():
    s = run(obs(3, 2.5))  # chat 없음, 눈 2.5cm → 기준표 2시간
    assert s["route"] == ["get_weather", "assess_snow", "estimate_depth", "schedule"]
    assert s["judged_by"] == "kma_fallback" and s["depth_note"].startswith("NPU")
    assert s["snow_cm"] == 2.5 and s["level"] == "120m"


def test_fallback_mixed_uses_shorter_interval():
    s = run(obs(2, 1.5))  # 비 1.5mm → 정시, 눈 1.5cm → 3시간
    assert s["route"] == ["get_weather", "assess_mixed", "estimate_depth", "schedule"]
    assert s["level"] == "180m"


def test_fallback_snow_ratio_is_configurable():
    s = run(obs(3, 2.5), weather_settings=WeatherSettings(api_key=KEY, snow_ratio=0.5))
    assert s["snow_cm"] == 1.25 and s["level"] == "180m"


def test_fallback_snow_table_alert_at_4cm():
    s = run(obs(3, 4.0))  # 40mm 미만이라 사진으로 가지만 NPU 없음 → 기준표 눈 4cm → 경고
    assert s["route"] == ["get_weather", "assess_snow", "estimate_depth", "alert", "watch_video"]
    assert s["alert"] is True and s["judged_by"] == "kma_fallback"
    assert s["alert_reason"].startswith("기상청 기준표")


# -- 관측 오류 / 분기 ----------------------------------------------------------


def test_weather_error_retries_in_30_minutes_and_hides_key():
    from urllib.parse import quote

    exc = RuntimeError(f"failed: https://apis.example/?serviceKey={quote(KEY, safe='')} raw={KEY}")
    s = run(FakeWeather(exc=exc))
    assert s["route"] == ["get_weather", "schedule"]
    assert s["next_check_at"] == dt("2026-12-30 13:55")
    assert s["alert"] is False
    assert KEY not in s["error"] and quote(KEY, safe="") not in s["error"]
    assert "***" in s["error"]


def test_routes():
    assert route_after_weather({"precip_type": "rain"}) == ASSESS_RAIN
    assert route_after_weather({"precip_type": "snow"}) == ASSESS_SNOW
    assert route_after_weather({"precip_type": "mixed"}) == ASSESS_MIXED
    assert route_after_weather({"precip_type": "none"}) == SCHEDULE
    assert route_after_weather({"precip_type": "rain", "error": "x"}) == SCHEDULE
    assert route_after_assess({"alert": True}) == "alert"
    assert route_after_assess({"alert": False}) == ESTIMATE
    assert route_after_estimate({"alert": True}) == "alert"
    assert route_after_estimate({"alert": False}) == SCHEDULE


# ---------------------------------------------------------------------------
# situation.py: 사례 검색 문장(상황 보고 [침수 상황] + [주변 상황]) + 추천 생성용 현재 상황 설명
# ---------------------------------------------------------------------------

ALERT_STATE = {"precip_type": "rain", "rn1_mm": 42.0, "snow_cm": 0.0}
SCENE = "[침수 상황]\n차로가 잠겼다.\n수위 약 6.0cm.\n\n[주변 상황]\n차량 2대 정차\n\n[주변 구조물]\n- 진입 차단 시설"


def test_case_query_uses_flood_and_surroundings():
    assert case_query({**ALERT_STATE, "scene_report": SCENE}) == "차로가 잠겼다. 수위 약 6.0cm. 차량 2대 정차"
    assert "진입 차단 시설" not in case_query({**ALERT_STATE, "scene_report": SCENE})  # [주변 구조물]은 뺀다


def test_case_query_skips_unknown_section_from_template_report():
    report = "[침수 상황]\n영상 감시에서 침수가 확인되었다.\n\n[주변 상황]\n확인 어려움 (NPU 오류)\n\n[주변 구조물]\n- 확인 어려움"
    assert case_query({**ALERT_STATE, "scene_report": report}) == "영상 감시에서 침수가 확인되었다."


def test_case_query_without_headings_uses_whole_report():
    assert case_query({**ALERT_STATE, "scene_report": "차로가 잠김.\n차량 없음."}) == "차로가 잠김. 차량 없음."


def test_case_query_without_report_uses_measurements():
    missed = {**ALERT_STATE, "video_status": "not_confirmed", "video_confirmed": False, "video_depth_cm": 2.0}
    assert case_query(missed) == ("집중호우, 시간당 강수량 42mm. 지하차도에 물이 얕게 고여 있음(영상 측정 약 2.0cm), "
                                  "영상에서 침수는 확인되지 않음.")
    assert case_query(ALERT_STATE) == "집중호우, 시간당 강수량 42mm. 지하차도에 물이 고이기 시작함."


def test_scene_sections():
    assert scene_sections(SCENE) == {"[침수 상황]": "차로가 잠겼다.\n수위 약 6.0cm.", "[주변 상황]": "차량 2대 정차",
                                     "[주변 구조물]": "- 진입 차단 시설"}
    assert scene_sections("제목 없음") == {}


def test_situation_text_includes_video_depth_and_report():
    text = situation_text({**ALERT_STATE, "video_depth_cm": 6.0, "video_rate_cm_per_min": 1.5, "scene_report": SCENE})
    assert text.startswith("[상황] 집중호우, 시간당 강수량 42mm, 영상 측정 침수심 약 6.0cm (분당 +1.5cm)")
    assert f"[상황 보고]\n{SCENE}" in text  # 추천 생성용 상황 설명에는 상황 보고 전체


def test_weather_nodes_has_no_build_query():
    assert not hasattr(WeatherNodes, "build_query")


def test_situation_text_marks_video_result():
    confirmed = situation_text({**ALERT_STATE, "video_status": "confirmed", "video_confirmed": True,
                                "alert_reason": "기상청 강수량 42mm (40mm 이상)"})
    assert confirmed.splitlines() == [
        "[상황] 집중호우, 시간당 강수량 42mm",
        "[경고 원인] 기상청 강수량 42mm (40mm 이상)",
        "[영상 감시] 침수 확인",
    ]
    missed = situation_text({**ALERT_STATE, "video_status": "not_confirmed", "video_note": "영상 끝"})
    assert "[영상 감시] 침수 확인 안 됨 (영상 끝)" in missed and "[상황 보고]" not in missed


# -- 앞으로의 조회 일정 (화면 표시용) ----------------------------------------------


@pytest.mark.parametrize(
    "first, level, error, expected",
    [
        ("2026-12-30 18:10", None, False,
         ["2026-12-30 18:10", "2026-12-31 00:10", "2026-12-31 06:10", "2026-12-31 12:10"]),
        ("2026-12-30 14:10", 120, False,
         ["2026-12-30 14:10", "2026-12-30 16:10", "2026-12-30 18:10", "2026-12-30 20:10"]),
        ("2026-12-30 16:10", 180, False,  # 3시간 뒤(19:10)보다 정시(18:10)가 먼저
         ["2026-12-30 16:10", "2026-12-30 18:10", "2026-12-30 21:10", "2026-12-31 00:10"]),
        ("2026-12-30 23:10", ALERT, False,  # 경고는 1시간마다, 날짜를 넘어간다
         ["2026-12-30 23:10", "2026-12-31 00:10", "2026-12-31 01:10", "2026-12-31 02:10"]),
        ("2026-12-30 13:55", None, True,
         ["2026-12-30 13:55", "2026-12-30 14:25", "2026-12-30 14:55", "2026-12-30 15:25"]),
    ],
)
def test_upcoming_checks(first, level, error, expected):
    times = upcoming_checks(dt(first), level, WeatherSettings(api_key="x"), error=error)
    assert times == [dt(t) for t in expected]


def test_upcoming_checks_count_and_empty():
    ws = WeatherSettings(api_key="x")
    assert len(upcoming_checks(dt("2026-12-30 18:10"), None, ws, n=6)) == 6
    assert upcoming_checks(None, None, ws) == []
