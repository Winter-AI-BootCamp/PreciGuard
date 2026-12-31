"""test_frontend/view.py 테스트. NPU는 가짜를 쓴다."""

import json
import random
from datetime import datetime

import pytest

from preciguard.clients import ChatResult
from preciguard.config import WeatherSettings
from preciguard.state import initial_weather_state
from preciguard.weather_graph import build_weather_graph, invoke_traced
from preciguard.weather_nodes import WeatherNodes
from test_frontend.view import (
    COLORS,
    FixedImageChoice,
    SimulatedWeather,
    depth_badge,
    depth_bar_html,
    estimate_all_images,
    graph_dot,
    graph_edges,
    interval_text,
    monitor_schedule_view,
    replay_state,
    schedule_view,
    verdict_view,
)

NOW = datetime(2026, 12, 30, 13, 25)


def make_images(tmp_path):
    for folder, names in (("폭우", ("1.png", "2.png")), ("폭설", ("1.png",))):
        (tmp_path / folder).mkdir()
        for n in names:
            (tmp_path / folder / n).write_bytes(b"\x89PNG fake")
    return tmp_path


def run_sim(pty, rn1, chat=None, image_dir=None, photo=None):
    ws = WeatherSettings(api_key="simulation", image_dir=image_dir) if image_dir else WeatherSettings(api_key="simulation")
    settings = None
    if chat is not None:
        from preciguard.config import Settings

        settings = Settings(api_key="k", chat_base_url="https://x.invalid/v1", embed_base_url="https://x.invalid/v1",
                            chat_model="m", embed_model="e")
    nodes = WeatherNodes(SimulatedWeather(pty, rn1), chat, settings, ws, rng=FixedImageChoice(photo, random.Random(0)),
                         video_monitor_factory=lambda source, ptype: NoVideo())
    app = build_weather_graph(nodes)
    return app, invoke_traced(app, initial_weather_state(NOW))


class NoVideo:
    skipped = 0

    def run(self, **kwargs):
        return iter(())


class FakeNpu:
    def __init__(self, depth=5, confidence="보통", exc=None):
        self.depth, self.confidence, self.exc = depth, confidence, exc
        self.names = []

    def complete(self, messages, **kwargs):
        self.names.append(messages[1]["content"][0]["image_url"]["url"][:20])
        if self.exc:
            raise self.exc
        content = json.dumps({"depth_cm": self.depth, "confidence": self.confidence, "reason": "r"})
        return ChatResult(content=content, finish_reason="stop", t_start=0.0, t_end=0.5)


def test_simulated_weather():
    obs = SimulatedWeather(1, 12.0).fetch(datetime(2026, 12, 30, 13, 5))
    assert obs.observed_at == datetime(2026, 12, 30, 12, 0)  # 10분 전이면 한 시간 전 정시
    assert (obs.pty, obs.rn1_mm) == (1, 12.0)
    assert SimulatedWeather(0, 12.0).fetch(NOW).rn1_mm == 0.0  # 맑음이면 강수량 0


def test_fixed_image_choice(tmp_path):
    files = sorted(make_images(tmp_path).joinpath("폭우").iterdir())
    assert FixedImageChoice("2.png").choice(files).name == "2.png"
    assert FixedImageChoice("없음.png", random.Random(0)).choice(files) in files


@pytest.mark.parametrize("m, text", [(None, "정시"), (60, "1시간"), (180, "3시간"), (30, "30분")])
def test_interval_text(m, text):
    assert interval_text(m) == text


def test_verdict_views():
    _, clear = run_sim(0, 0)
    assert verdict_view(clear)["kind"] == "normal"
    assert "강수 없음" in verdict_view(clear)["detail"]

    _, alert = run_sim(1, 45)
    v = verdict_view(alert)
    assert v["kind"] == "alert" and "activate live CCTV" in v["title"]
    assert "기상청 강수량 45mm" in v["detail"] and v["color"] == COLORS["alert"]

    _, watch = run_sim(1, 25)  # NPU 없음 → 기준표 2시간
    v = verdict_view(watch)
    assert v["kind"] == "watch" and "2시간" in v["title"] and "기상청 기준표" in v["detail"]

    assert verdict_view({"error": "get_weather: X", "checked_at": NOW})["kind"] == "error"


def test_sim_photo_alert_with_selected_photo(tmp_path):
    npu = FakeNpu(depth=6)
    _, s = run_sim(1, 10, chat=npu, image_dir=make_images(tmp_path), photo="2.png")
    assert s["image_path"].endswith("2.png")
    assert s["alert"] is True and s["judged_by"] == "image"
    assert verdict_view(s)["kind"] == "alert"


@pytest.mark.parametrize(
    "depth, conf, text, color",
    [(None, None, "추정 실패", "error"), (10, "낮음", "신뢰도 낮음 → 기상청 기준표", "error"),
     (4, "보통", "경고", "alert"), (2.5, "높음", "2시간 간격", "watch"), (0.5, "보통", "정상", "normal")],
)
def test_depth_badge(depth, conf, text, color):
    assert depth_badge(depth, conf) == (text, COLORS[color])


def test_depth_bar_html_clamps_and_colors():
    assert "width:100.0%" in depth_bar_html(30)
    assert COLORS["alert"] in depth_bar_html(4)
    assert "width:0.0%" in depth_bar_html(None)


def test_graph_dot_highlights_route():
    app, s = run_sim(1, 45)
    edges = graph_edges(app)
    dot = graph_dot(edges, s["route"])
    assert dot.startswith("digraph")
    assert '"assess_rain" -> "alert" [color="#1a73e8", penwidth=2.5' in dot
    assert '"estimate_depth" -> "schedule" [color="#dadce0"' in dot  # 지나가지 않은 선
    assert f'"alert" [label="alert", fillcolor="{COLORS["alert"]}"' in dot
    assert {"get_weather", "estimate_depth", "schedule", "alert"} <= {a for a, _, _ in edges} | {b for _, b, _ in edges}


def test_estimate_all_images(tmp_path):
    npu = FakeNpu(depth=3)
    rows = estimate_all_images(npu, 256, make_images(tmp_path))
    assert [(r["folder"], r["path"].name) for r in rows] == [("폭우", "1.png"), ("폭우", "2.png"), ("폭설", "1.png")]
    assert all(r["depth_cm"] == 3.0 for r in rows)


def test_estimate_all_images_error_hides_message(tmp_path):
    rows = estimate_all_images(FakeNpu(exc=RuntimeError("secret-key")), 256, make_images(tmp_path))
    assert all(r["depth_cm"] is None and r["note"] == "NPU 오류: RuntimeError" for r in rows)


def test_real_weather_view():
    from preciguard.weather import WeatherObservation
    from test_frontend.view import real_weather_view

    clear = real_weather_view(WeatherObservation(datetime(2026, 12, 30, 12, 0), 0, 0.0))
    assert clear == {"observed_at": "12-30 12:00", "ptype": "맑음", "rn1": "0 mm", "snow": "-",
                     "note": "강수 없음 → 정시 측정"}
    heavy = real_weather_view(WeatherObservation(datetime(2026, 12, 30, 12, 0), 1, 42.0))
    assert "경고" in heavy["note"]
    rain = real_weather_view(WeatherObservation(datetime(2026, 12, 30, 12, 0), 1, 25.0))
    assert "사진 판정 필요" in rain["note"] and "2시간" in rain["note"]
    snow = real_weather_view(WeatherObservation(datetime(2026, 12, 30, 12, 0), 3, 2.0), snow_ratio=1.0)
    assert snow["ptype"] == "눈" and snow["snow"] == "2 cm"


def test_mask_key():
    from urllib.parse import quote
    from test_frontend.view import mask_key

    key = "ab+/=c"
    text = mask_key(f"url?serviceKey={quote(key, safe='')} raw={key}", key)
    assert key not in text and quote(key, safe="") not in text and text.count("***") == 2


# ---------------------------------------------------------------------------
# 경고 뒤 영상 감시
# ---------------------------------------------------------------------------

from preciguard.video import DepthTracker  # noqa: E402
from test_frontend.view import list_videos, video_chart_data, video_metrics, video_table_rows  # noqa: E402


def tracked(*depths):
    tr = DepthTracker(smooth_sec=0.1, alert_sec=3)
    out = []
    for i, d in enumerate(depths):
        value = {"depth_cm": d, "confidence": "보통"} if d is not None else {"depth_cm": None, "note": "NPU 오류: X"}
        out.append(tr.add(i * 3.0, value))
    return out


def test_video_metrics_rising_below_threshold():
    s = tracked(1, 2.5)[-1]
    s.latency_sec = 1.23
    v = video_metrics(s, alert_sec=3)
    assert v["current"] == "2.5 cm" and v["delta"] == "+1.5 cm" and v["trend"] == "▲ 상승"
    assert v["gap"] == "1.5 cm 남음" and v["rate"] == "+30.00 cm/분"
    assert v["over"] == "0.0 / 3초" and v["kind"] == "watch" and v["latency"] == "1.2초"


def test_video_metrics_over_threshold_and_alert():
    s = tracked(5, 6)[-1]
    v = video_metrics(s, alert_sec=3)
    assert v["gap"] == "2.0 cm 초과" and v["kind"] == "alert" and s.alert and v["over"] == "3.0 / 3초"


def test_video_metrics_no_value():
    v = video_metrics(tracked(None)[-1], alert_sec=3)
    assert v["current"] == "-" and v["delta"] is None and v["gap"] == "-" and v["kind"] == "error"
    assert v["latency"] == "-"


def test_video_chart_and_table():
    samples = tracked(1, None, 3)
    data = video_chart_data(samples)
    assert data["영상 시간(초)"] == [0, 3, 6]
    assert data["원래 추정(cm)"] == [1, None, 3]
    assert data["중앙값(cm)"] == [1, 1, 3]
    assert data["기준 4cm"] == [4.0, 4.0, 4.0]
    rows = video_table_rows(samples)
    assert rows[1]["비고"] == "NPU 오류: X" and rows[2]["직전 대비(cm)"] == 2
    assert rows[0]["지연(초)"] is None and rows[0]["기준 이상(초)"] == 0


def test_list_videos(tmp_path):
    (tmp_path / "b.mp4").write_bytes(b"")
    (tmp_path / "a.AVI").write_bytes(b"")
    (tmp_path / "note.txt").write_text("x")
    assert [p.name for p in list_videos(tmp_path)] == ["a.AVI", "b.mp4"]
    assert list_videos(tmp_path / "none") == []


from test_frontend.view import scene_report_markdown, video_status_text  # noqa: E402


def test_video_status_text():
    assert video_status_text("running", {}, 3, 0) == ("감시 중 (watch_video) · 판정 3장", "caption")
    text, kind = video_status_text("confirmed", {"video_confirmed_at": 31.5}, 64, 2)
    assert "영상 31.5초" in text and "건너뛴 프레임 2장" in text and kind == "caption"
    assert video_status_text("not_confirmed", {"video_note": "영상 끝"}, 0, 0) == ("침수 미확인: 영상 끝", "warn")
    assert video_status_text("error", {"video_note": "영상 감시 오류: X"}, 0, 0)[1] == "error"
    assert video_status_text("skipped", {}, 0, 0)[1] == "warn"
    assert "측정 실행" in video_status_text("stopped", {}, 0, 0)[0]
    assert video_status_text("idle", {}, 0, 0) == ("", "caption")


def test_scene_report_markdown():
    md = scene_report_markdown("[침수 상황]\n차로가 잠김.\n수위 약 8cm.\n\n[주변 구조물]\n- 옹벽\n- 가로등")
    assert md.startswith("**[침수 상황]**")
    assert "차로가 잠김.  \n수위 약 8cm." in md
    assert "**[주변 구조물]**" in md and "- 옹벽\n- 가로등" in md


from test_frontend.view import alert_brief, carry_prev_alert, release_view  # noqa: E402


def test_carry_prev_alert_skips_error_runs():
    brief = {"alert_reason": "기상청 강수량 45mm", "checked_at": NOW}
    alert_run = {"alert": True, "alert_reason": "기상청 강수량 45mm", "checked_at": NOW}
    assert carry_prev_alert(None, None) is None  # 첫 측정
    assert carry_prev_alert(alert_run, None) == brief
    assert carry_prev_alert({"alert": False, "error": "get_weather: X"}, brief) == brief  # 오류면 앞의 경고를 이어받는다
    assert carry_prev_alert({"alert": False}, brief) is None  # 정상 측정 뒤에는 넘기지 않는다


def test_alert_brief_only_for_alert_states():
    assert alert_brief(None) is None
    assert alert_brief({"alert": False}) is None
    b = alert_brief({"alert": True, "alert_reason": "기상청 강수량 45mm (40mm 이상)", "checked_at": NOW})
    assert b == {"alert_reason": "기상청 강수량 45mm (40mm 이상)", "checked_at": NOW}


def test_release_view_after_alert_then_clear():
    prev = {"alert_reason": "기상청 강수량 45mm (40mm 이상)", "checked_at": NOW}
    clear = {"alert": False, "precip_type": "none", "rn1_mm": 0.0, "interval_min": None,
             "next_check_at": datetime(2026, 12, 30, 18, 10)}
    v = release_view(prev, clear)
    assert v["title"] == "✅ 경고 해제" and v["color"] == COLORS["normal"]
    assert "기상청 강수량 45mm" in v["detail"] and "12-30 13:25" in v["detail"]
    assert "이번 측정: 맑음, 정시 측정" in v["detail"]
    rain = {**clear, "precip_type": "rain", "rn1_mm": 12.0, "interval_min": 180}
    assert "이번 측정: 비 12mm, 3시간 간격 측정" in release_view(prev, rain)["detail"]


def test_release_view_not_shown():
    prev = {"alert_reason": "x", "checked_at": NOW}
    done = {"alert": False, "next_check_at": NOW}
    assert release_view(None, done) is None  # 직전이 경고 아님
    assert release_view(prev, {**done, "alert": True}) is None  # 여전히 경고
    assert release_view(prev, {**done, "error": "get_weather: X"}) is None  # 관측 실패는 해제 아님
    assert release_view(prev, {"alert": False}) is None  # 아직 실행 중


from test_frontend.view import level_text, monitor_view, remaining_text  # noqa: E402


def test_level_and_remaining_text():
    assert level_text("normal") == "정상 · 정시 측정" and level_text("alert") == "경고"
    assert level_text("120m") == "주의 · 2시간 간격" and level_text(None) == "-"
    assert remaining_text(datetime(2026, 12, 30, 16, 23), NOW) == "2시간 58분 후"
    assert remaining_text(datetime(2026, 12, 30, 14, 25), NOW) == "1시간 후"
    assert remaining_text(datetime(2026, 12, 30, 13, 30), NOW) == "5분 후"
    assert remaining_text(NOW, NOW) == "곧"
    assert remaining_text(datetime(2026, 12, 30, 13, 13), NOW) == "12분 지남"


def status(**kw):
    base = {"state": "waiting", "updated_at": "2026-12-30T13:24:30", "last_checked_at": "2026-12-30T12:10:00",
            "last_observed_at": "2026-12-30T12:00:00", "last_level": "180m", "last_alert": False,
            "last_event": None, "last_error": None, "next_check_at": "2026-12-30T15:10:00"}
    base.update(kw)
    return base


def test_monitor_view_running():
    rec = {"checked_at": "2026-12-30T12:10:00", "observed_at": "2026-12-30T12:00:00", "precip_type": "rain",
           "rn1_mm": 12.0, "level": "180m", "alert": False, "next_check_at": "2026-12-30T15:10:00"}
    v = monitor_view(status(), [rec], NOW)
    assert v["running"] and v["state"] == "🟢 실행 중 · 다음 조회 대기"
    assert v["last_checked"] == "12-30 12:10" and v["last_observed"] == "12-30 12:00"
    assert v["next"] == "12-30 15:10" and v["next_in"] == "1시간 45분 후"
    assert v["verdict"] == "주의 · 3시간 간격"
    assert v["rows"] == [{"조회": "12-30 12:10", "관측 기준": "12:00", "강수": "비 12mm",
                          "판정": "주의 · 3시간 간격", "이벤트": "", "다음 조회": "12-30 15:10"}]


def test_monitor_view_states():
    assert monitor_view(None, [], NOW)["state"] == "⚪ 꺼짐"
    stopped = monitor_view(status(state="stopped"), [], NOW)
    assert not stopped["running"] and stopped["state"].startswith("⚪ 꺼짐 (종료 12-30 13:24")
    assert stopped["next"].endswith("(감시 꺼짐)") and stopped["next_in"] == "-"
    stale = monitor_view(status(updated_at="2026-12-30T13:10:00"), [], NOW)  # 15분 동안 신호 없음
    assert not stale["running"] and stale["state"].startswith("🟠 응답 없음")
    measuring = monitor_view(status(state="measuring", updated_at="2026-12-30T13:15:00"), [], NOW)
    assert measuring["running"] and measuring["state"] == "🟢 측정 중"  # 영상 감시로 길어질 수 있음


def test_monitor_view_alert_release_error():
    assert monitor_view(status(last_alert=True, last_event="alert"), [], NOW)["verdict"] == "⚠ 경고 · 경고 발생"
    v = monitor_view(status(last_level="normal", last_event="release"), [], NOW)
    assert v["verdict"] == "정상 · 정시 측정 · ✅ 경고 해제"
    assert monitor_view(status(last_error="get_weather: X"), [], NOW)["verdict"] == "관측 오류: get_weather: X"


# ---------------------------------------------------------------------------
# 사례 기반 조치 추천 (guide_view, monitor_view의 마지막 조치 추천)
# ---------------------------------------------------------------------------

from preciguard.cases import compose_final_answer  # noqa: E402
from preciguard.cases import unsourced_notice  # noqa: E402
from preciguard.ingest import RetrievedDoc  # noqa: E402
from preciguard.nodes import RECOMMEND_ERROR_MESSAGE  # noqa: E402
from test_frontend.view import case_rows, guide_view, rule_rows  # noqa: E402

DOC = RetrievedDoc(id="CASE-005", content="하천 범람 우려 통보", similarity=0.8123,
                   metadata={"doc_id": "CASE-005", "kind": "case", "precip_type": "rain",
                             "response": "사전 통제, 우회도로 안내",
                             "source": "시청 · 보도자료 | 자료일 2025-07-17 | 대목 | https://city.example/1 | 과거 시행 · 비고"})
RULE = RetrievedDoc(id="홍수_039", content="침수심 15cm 상한", similarity=0.7012,
                    metadata={"doc_id": "홍수_039", "kind": "rule", "precip_type": "rain",
                              "scope": "법령·공식 지침 · 상한으로만 쓴다",
                              "source": "국토교통부 · 지침 | 시행일 2026-04-30 | 4.9.3 | https://law.example/1"})
RECOMMEND = "지금 상황에서는 다음과 같이 대응하기를 추천합니다.\n[통제 여부]\n- 진입차단설비 작동 (CASE-005, 홍수_039)"
GUIDE_FINAL = compose_final_answer([DOC], RECOMMEND, [RULE])
RAG_ROUTE = ["get_weather", "assess_rain", "alert", "watch_video", "retrieve"]


def test_guide_view_none_before_rag():
    assert guide_view({"route": ["get_weather", "assess_rain", "alert", "watch_video"]}) is None
    assert guide_view({}) is None


def test_guide_view_running_shows_cases_early():
    v = guide_view({"route": RAG_ROUTE, "question": "[상황] 집중호우", "documents": [DOC]})
    assert v["status"] == "running" and v["situation"] == "[상황] 집중호우"
    assert v["cases"][0]["사례"] == "CASE-005"  # 생성 중에도 검색된 사례는 먼저 보여줄 수 있다
    early = guide_view({"route": RAG_ROUTE, "precip_type": "rain", "rn1_mm": 45.0})
    assert early["situation"] == "[상황] 집중호우, 시간당 강수량 45mm"  # generate 전에는 코드로 만들어 보여준다


def test_case_and_rule_rows():
    assert case_rows([DOC]) == [{"사례": "CASE-005", "강수": "비", "유사도": 0.812,
                                 "상황": "하천 범람 우려 통보", "대응": "사전 통제, 우회도로 안내",
                                 "출처": "시청 · 보도자료 · 자료일 2025-07-17 · https://city.example/1"}]
    assert rule_rows([RULE]) == [{"규정": "홍수_039", "구분": "법령·공식 지침", "유사도": 0.701,
                                  "내용": "침수심 15cm 상한", "적용 범위": "상한으로만 쓴다",
                                  "출처": "국토교통부 · 지침 · 시행일 2026-04-30 · https://law.example/1"}]


def test_guide_view_ok():
    v = guide_view({"route": RAG_ROUTE + ["generate", "finalize"], "final_answer": GUIDE_FINAL,
                    "search_query": "하천 범람 우려로 물이 고임",
                    "top_similarity": 0.8123, "documents": [DOC], "rules": [RULE], "no_evidence": False})
    assert v["status"] == "ok"
    assert v["recommendation"].startswith("지금 상황에서는") and "**[통제 여부]**" in v["recommendation"]
    assert "[비슷한 과거 사례]" not in v["recommendation"] and "[관련 규정·지침]" not in v["recommendation"]
    assert [r["규정"] for r in v["rules"]] == ["홍수_039"]
    assert v["caption"] == "검색 문장: 하천 범람 우려로 물이 고임 · 최고 유사도 0.81"
    assert v["recommend_error"] == ""


def test_guide_view_generate_error_keeps_cases():
    final = compose_final_answer([DOC], RECOMMEND_ERROR_MESSAGE)
    v = guide_view({"route": RAG_ROUTE + ["generate", "finalize"], "final_answer": final, "documents": [DOC],
                    "rag_error": "generate: TimeoutError", "recommend_error": "생성 오류: generate: TimeoutError"})
    assert v["status"] == "ok" and v["cases"] and v["recommend_error"] == "생성 오류: generate: TimeoutError"
    assert "추천 조치를 만들지 못했습니다" in v["recommendation"]


def test_guide_view_unsourced_rejected_and_error():
    final = compose_final_answer([], f"{unsourced_notice(0.55)}\n{RECOMMEND}")
    nc = guide_view({"route": RAG_ROUTE + ["generate", "finalize"], "final_answer": final, "no_evidence": True,
                     "search_query": "측정값 문장", "documents": [], "rules": [], "top_similarity": 0.41,
                     "rejected": [{"doc_id": "CASE-001", "kind": "case", "similarity": 0.41},
                                  {"doc_id": "홍수_039", "kind": "rule", "similarity": 0.38}]})
    assert nc["status"] == "ok" and nc["unsourced"] is True and nc["cases"] == [] and nc["rules"] == []
    assert nc["rejected"] == [{"번호": "CASE-001", "종류": "사례", "유사도": 0.41},
                              {"번호": "홍수_039", "종류": "규정", "유사도": 0.38}]
    assert "출처 없이 만든 일반 권고" in nc["recommendation"]
    assert nc["caption"] == "검색 문장: 측정값 문장 · 최고 유사도 0.41"
    ok = guide_view({"route": RAG_ROUTE + ["generate", "finalize"], "final_answer": GUIDE_FINAL, "documents": [DOC],
                     "unsourced_items": 2})
    assert ok["unsourced"] is False and ok["unsourced_items"] == 2 and ok["rejected"] == []
    err = guide_view({"route": RAG_ROUTE + ["guide_fallback"], "final_answer": "오류 안내",
                      "rag_error": "retrieve: RuntimeError", "no_evidence": False})
    assert err["status"] == "error" and err["message"] == "오류 안내 (retrieve: RuntimeError)"


def test_monitor_view_last_guide():
    recs = [
        {"checked_at": "2026-12-30T11:10:00", "alert": True, "final_answer": "이전 안내"},
        {"checked_at": "2026-12-30T12:10:00", "alert": True, "final_answer": GUIDE_FINAL},
        {"checked_at": "2026-12-30T13:10:00", "alert": False},  # 경고 해제: 조치 안내 없음
    ]
    v = monitor_view(status(), recs, NOW)
    assert v["guide"] == {"checked": "12-30 12:10", "text": GUIDE_FINAL}
    assert monitor_view(None, recs, NOW)["guide"]["text"] == GUIDE_FINAL
    assert monitor_view(status(), [], NOW)["guide"] is None


def test_video_nav_label_shows_mark_only_when_unseen():
    from test_frontend.view import VIDEO_NAV, video_nav_label

    assert video_nav_label(False) == VIDEO_NAV
    assert video_nav_label(True) == f"{VIDEO_NAV} ⚠"


def test_video_notice():
    from test_frontend.view import VIDEO_NAV, video_notice

    assert video_notice({"alert": False}, True, "감시 중") == ""
    assert "NPU" in video_notice({"alert": True}, False, "")
    text = video_notice({"alert": True}, True, "감시 중 (watch_video) · 판정 3장")
    assert "판정 3장" in text and VIDEO_NAV in text


# ---------------------------------------------------------------------------
# 앞으로의 조회 일정 4회
# ---------------------------------------------------------------------------

WS = WeatherSettings(api_key="x")


def test_schedule_view_interval_and_slot_reasons():
    state = {"checked_at": datetime(2026, 12, 30, 13, 25), "interval_min": 180,
             "next_check_at": datetime(2026, 12, 30, 16, 10)}
    v = schedule_view(state, WS, datetime(2026, 12, 30, 13, 25))
    assert v["state"] == "주의 · 3시간 간격"
    assert [i["time"] for i in v["items"]] == ["12-30 16:10", "12-30 18:10", "12-30 21:10", "12-31 00:10"]
    assert [i["reason"] for i in v["items"]] == ["그래프가 정함", "예상 · 정시", "예상 · 3시간 간격", "예상 · 3시간 간격"]
    assert v["items"][0]["left"] == "2시간 45분 후"


def test_schedule_view_alert_error_normal():
    now = datetime(2026, 12, 30, 13, 25)
    alert = schedule_view({"alert": True, "interval_min": None, "next_check_at": datetime(2026, 12, 30, 14, 10)}, WS, now)
    assert alert["state"] == "경고 · 1시간마다 다시 측정"
    assert [i["time"] for i in alert["items"]] == ["12-30 14:10", "12-30 15:10", "12-30 16:10", "12-30 17:10"]
    assert alert["items"][1]["reason"] == "예상 · 경고 1시간"

    err = schedule_view({"error": "KmaApiError", "next_check_at": datetime(2026, 12, 30, 13, 55)}, WS, now)
    assert err["state"] == "조회 오류 · 30분 뒤 재시도"
    assert [i["reason"] for i in err["items"]][1:] == ["예상 · 재시도 30분"] * 3

    normal = schedule_view({"next_check_at": datetime(2026, 12, 30, 18, 10)}, WS, now)
    assert normal["state"] == "정상 · 정시 조회"
    assert [i["time"] for i in normal["items"]] == ["12-30 18:10", "12-31 00:10", "12-31 06:10", "12-31 12:10"]
    assert schedule_view({"checked_at": now}, WS, now) is None  # 아직 다음 시각이 없음 (측정 중)


def test_schedule_view_follows_simulated_rain():
    """시뮬레이션 강수량을 바꿔 측정하면 그래프 판정이 바뀌고 일정도 따라 바뀐다."""
    def run_sim(rn1):
        app = build_weather_graph(WeatherNodes(SimulatedWeather(1, rn1), None, None, WS))
        return invoke_traced(app, initial_weather_state(NOW))
    light, heavy, alert = run_sim(5.0), run_sim(25.0), run_sim(45.0)
    assert schedule_view(light, WS, NOW)["state"] == "정상 · 정시 조회"
    assert schedule_view(heavy, WS, NOW)["state"] == "주의 · 2시간 간격"
    assert schedule_view(alert, WS, NOW)["state"] == "경고 · 1시간마다 다시 측정"
    assert [i["time"] for i in schedule_view(heavy, WS, NOW)["items"]][:2] == ["12-30 15:10", "12-30 17:10"]


def test_monitor_schedule_view():
    now = datetime(2026, 12, 30, 13, 25)
    status = {"next_check_at": "2026-12-30T14:10:00", "last_level": "60m", "last_alert": False}
    v = monitor_schedule_view(status, WS, now)
    assert v["state"] == "주의 · 1시간 간격"
    assert [i["time"] for i in v["items"]] == ["12-30 14:10", "12-30 15:10", "12-30 16:10", "12-30 17:10"]
    assert v["items"][0]["reason"] == "자동 감시가 정함"
    assert monitor_schedule_view({**status, "last_alert": True}, WS, now)["state"].startswith("경고")
    assert monitor_schedule_view({**status, "last_error": "KmaApiError"}, WS, now)["state"].startswith("조회 오류")
    assert monitor_schedule_view({"next_check_at": None}, WS, now) is None
    assert monitor_schedule_view(None, WS, now) is None


# ---------------------------------------------------------------------------
# 다시 보기 시작 State
# ---------------------------------------------------------------------------


def test_replay_state_keeps_alert_and_clears_video_results():
    prev = {
        "checked_at": NOW, "precip_type": "rain", "rn1_mm": 45.0, "alert": True, "alert_reason": "45mm",
        "depth_cm": 6.0, "next_check_at": datetime(2026, 12, 30, 14, 10), "video_source": "old.mp4",
        "video_status": "confirmed", "video_samples": [{"t": 1}], "scene_report": "보고", "scene_frame": b"x",
        "documents": ["CASE-001"], "search_query": "q", "question": "상황", "answer": "추천",
        "final_answer": "최종", "recommend_error": "", "rag_error": None,
        "route": ["get_weather", "assess_rain", "estimate_depth", "alert", "watch_video", "describe_scene",
                  "retrieve", "generate", "finalize"],
        "timings": [{"node": "estimate_depth", "seconds": 1.0}, {"node": "watch_video", "seconds": 9.0}],
        "llm_calls": [{"node": "estimate_depth"}, {"node": "describe_scene"}, {"node": "generate"}],
    }
    s = replay_state(prev, "new.mp4")
    assert s["alert"] is True and s["depth_cm"] == 6.0 and s["next_check_at"] == prev["next_check_at"]
    assert s["video_source"] == "new.mp4"
    for key in ("video_status", "video_samples", "scene_report", "scene_frame", "answer", "final_answer"):
        assert key not in s
    assert s["documents"] == [] and s["search_query"] == "" and s["question"] == ""
    assert s["route"] == ["get_weather", "assess_rain", "estimate_depth", "alert"]
    assert [t["node"] for t in s["timings"]] == ["estimate_depth"]
    assert [c["node"] for c in s["llm_calls"]] == ["estimate_depth"]
    assert prev["video_status"] == "confirmed"  # 이전 실행 State는 건드리지 않는다
