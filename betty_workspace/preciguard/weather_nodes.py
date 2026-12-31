"""날씨 감시 그래프 노드.

nodes.py의 @node 데코레이터를 그대로 써서 시간·경로 기록, 예외 → error 처리, Langfuse 노드 span을 RAG 노드와 똑같이 한다.
영상 감시 뒤 사례 검색·추천(retrieve → generate → finalize)은 nodes.RAGNodes가 하고,
검색 문장·상황 설명은 situation.py가 코드로 만든다 (weather_graph.build_weather_graph).

판정 순서:
1. assess_*: RN1이 40mm 이상이면 강수 형태와 상관없이 바로 경고 (기상청 판정).
   아니면 기상청 기준표 판정을 kma_level에 적어 두고 estimate_depth로 간다.
2. estimate_depth: 사진(폭우/폭설 폴더에서 무작위)을 NPU에 보내 쌓인 깊이를 추정하고 사진 기준으로 판정한다.
   사진 없음, NPU 오류, 해석 실패, 신뢰도 '낮음'이면 kma_level(기상청 기준표)로 대신 판정한다.
3. alert 뒤 watch_video: 영상(CCTV)을 실시간으로 보며 차오르는 높이를 추정한다. 4cm 이상이
   video_alert_sec초 이어지면 침수 확인 → 즉시 멈추고 describe_scene으로. 영상 끝·최대 감시 시간이면 종료.
   판정 한 장마다 LangGraph 스트림(custom)으로 진행 상황을 내보낸다 (화면 실시간 표시용).
4. describe_scene: 처음 확인된 시점 프레임 1장을 NPU에 보내 침수 상황·주변 상황·주변 구조물을 텍스트로 받는다.
   실패하면 측정값만으로 만든 기본 문장을 남긴다.
5. (RAG 노드가 있을 때, 영상 침수 확인 여부와 상관없이) retrieve: 상황 보고의 [침수 상황] + [주변 상황]
   (없으면 측정값 문장)으로 비슷한 사례 3건 + 관련 규정·지침 2건 → generate(추천 조치) → finalize로
   [비슷한 과거 사례] + [관련 규정·지침] + [추천 조치]를 만든다. 검색 오류이거나 사례가 0건이면 guide_fallback.
"""

from __future__ import annotations

import random
import re
import time
from typing import Any, Callable
from urllib.parse import quote, quote_plus

from .config import NO_EVIDENCE_MESSAGE, Settings, WeatherSettings
from .nodes import RAGNodes, llm_call_record, node
from .prompts import (
    SCENE_HEADINGS,
    build_depth_messages,
    build_scene_messages,
)
from .state import WeatherGraphState
from .video import DepthSample, VideoDepthMonitor, encode_jpeg
from .weather import (
    ALERT,
    KMA_ALERT_MM,
    Level,
    depth_level,
    kma_table_level,
    level_label,
    next_check_at,
    parse_depth,
    pick_image,
    precip_type,
)

ALERT_MESSAGE = "activate live CCTV"
GUIDE_ERROR_MESSAGE = "사례 검색 중 오류로 조치 안내를 만들지 못했습니다. 재난상황실에 확인하시기 바랍니다."

# watch_video가 스트림(custom)으로 내보내는 진행 상황의 키. 값: {"step": VideoStep, "skipped": int}
VIDEO_STREAM_KEY = "watch_video"

_FENCE_EDGES = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


def _stream_writer() -> Callable[[Any], None]:
    """LangGraph 스트림 writer. 그래프 밖에서 직접 부르면 아무것도 하지 않는 함수."""
    try:
        from langgraph.config import get_stream_writer

        return get_stream_writer()
    except Exception:
        return lambda _chunk: None


def sample_record(sample: DepthSample) -> dict[str, Any]:
    """판정 한 장을 State에 남길 dict로 (프레임 이미지는 빼고 숫자만)."""
    return {
        "t_sec": sample.t_sec,
        "depth_cm": sample.depth_cm,
        "confidence": sample.confidence,
        "used": sample.used,
        "smoothed_cm": sample.smoothed_cm,
        "delta_cm": sample.delta_cm,
        "rate_cm_per_min": sample.rate_cm_per_min,
        "to_threshold_cm": sample.to_threshold_cm,
        "over_sec": sample.over_sec,
        "alert": sample.alert,
        "latency_sec": sample.latency_sec,
        "npu_seconds": sample.npu_seconds,
        "note": sample.note,
    }


def scene_facts(state: WeatherGraphState, smooth_sec: float) -> str:
    """describe_scene에 넘기는 측정값 (모델이 숫자를 새로 추정하지 않게 그대로 준다)."""
    lines = []
    t = state.get("video_confirmed_at")
    if t is not None:
        lines.append(f"- 침수 확인 시점: 영상 {t:.1f}초")
    depth = state.get("video_depth_cm")
    if depth is not None:
        lines.append(f"- 측정 수위 (최근 {smooth_sec:g}초 중앙값): 약 {depth:.1f}cm")
    rate = state.get("video_rate_cm_per_min")
    if rate is not None:
        lines.append(f"- 상승 속도: 분당 {rate:+.1f}cm")
    if state.get("rn1_mm") is not None:
        lines.append(f"- 기상청 시간당 강수량: {state.get('rn1_mm', 0.0):g}mm")
    if state.get("alert_reason"):
        lines.append(f"- 경고 원인: {state['alert_reason']}")
    return "\n".join(lines) or "- 측정값 없음"


def clean_scene_report(text: str) -> str | None:
    """모델 답에서 코드 울타리·앞뒤 공백을 지운다. 비었으면 None."""
    body = _FENCE_EDGES.sub("", (text or "").strip()).strip()
    if not body:
        return None
    first = min((body.find(h) for h in SCENE_HEADINGS if h in body), default=-1)
    return body[first:].strip() if first > 0 else body  # 제목 앞 머리말은 버린다


def template_scene_report(facts: str, note: str) -> str:
    """NPU 설명을 받지 못했을 때 측정값만으로 만든 보고."""
    reason = f" ({note})" if note else ""
    return (
        f"{SCENE_HEADINGS[0]}\n영상 감시에서 침수가 확인되었다.\n{facts}\n\n"
        f"{SCENE_HEADINGS[1]}\n확인 어려움{reason}\n\n"
        f"{SCENE_HEADINGS[2]}\n- 확인 어려움{reason}"
    )


class WeatherNodes:
    def __init__(
        self,
        weather: Any,
        chat: Any | None,  # estimate_depth·watch_video·describe_scene(NPU)에서 쓴다. None이면 사진 판정은 기준표로, 영상 감시는 skipped, 상황 보고는 기본 문장
        chat_settings: Settings | None,
        weather_settings: WeatherSettings,
        clock: Callable[[], float] = time.perf_counter,
        rng: random.Random | None = None,  # 사진 무작위 선택 (테스트에서 고정)
        # watch_video 영상 감시기 만들기 (source, ptype) → run()을 가진 객체. 기본은 VideoDepthMonitor
        video_monitor_factory: Callable[[str, str], Any] | None = None,
        video_realtime: bool = True,  # False면 영상 시간을 기다리지 않음 (확인·테스트용)
    ) -> None:
        self.weather = weather
        self.chat = chat
        self.chat_settings = chat_settings
        self.settings = weather_settings
        self.clock = clock
        self.rng = rng or random.Random()
        self.video_monitor_factory = video_monitor_factory
        self.video_realtime = video_realtime
        self._secrets = self._collect_secrets(chat_settings, weather_settings)

    # -- 오류 메시지 ----------------------------------------------------------

    @staticmethod
    def _collect_secrets(
        chat_settings: Settings | None, weather_settings: WeatherSettings
    ) -> list[str]:
        """오류 메시지에서 가릴 값. 기상청 키는 URL에 인코딩되어 찍힐 수 있어 인코딩 형태도 넣는다."""
        values = set(RAGNodes._collect_secrets(chat_settings)) if chat_settings else set()
        key = weather_settings.api_key
        if key:
            values.update({key, quote(key, safe=""), quote_plus(key)})
        return sorted((v for v in values if v), key=len, reverse=True)

    def format_error(self, node_name: str, exc: Exception) -> str:
        text = f"{node_name}: {type(exc).__name__}: {exc}"
        for secret in self._secrets:
            text = text.replace(secret, "***")
        return text

    # -- 관측 ----------------------------------------------------------------

    @node("get_weather")
    def get_weather(self, state: WeatherGraphState) -> dict[str, Any]:
        obs = self.weather.fetch(state["checked_at"])
        ptype = precip_type(obs.pty)
        snow_cm = obs.rn1_mm * self.settings.snow_ratio if ptype in ("snow", "mixed") else 0.0
        return {
            "observed_at": obs.observed_at,
            "pty": obs.pty,
            "precip_type": ptype,
            "rn1_mm": obs.rn1_mm,
            "snow_cm": snow_cm,
        }

    # -- 판정 ----------------------------------------------------------------

    @staticmethod
    def _level_update(level: Level) -> dict[str, Any]:
        return {
            "level": level_label(level),
            "interval_min": level if isinstance(level, int) else None,
            "alert": level == ALERT,
        }

    def _assess(self, state: WeatherGraphState) -> dict[str, Any]:
        """RN1 40mm 이상이면 바로 경고. 아니면 기상청 기준표 판정만 적어 두고 사진 판정으로 넘긴다."""
        ptype = state.get("precip_type", "none")
        rn1 = state.get("rn1_mm", 0.0)
        table = kma_table_level(ptype, rn1, state.get("snow_cm", 0.0))
        if rn1 >= KMA_ALERT_MM:
            update = self._level_update(ALERT)
            update.update(
                kma_level=table,
                judged_by="kma",
                alert_reason=f"기상청 강수량 {rn1:g}mm ({KMA_ALERT_MM:g}mm 이상)",
            )
            return update
        return {"kma_level": table, "alert": False}

    @node("assess_rain")
    def assess_rain(self, state: WeatherGraphState) -> dict[str, Any]:
        return self._assess(state)

    @node("assess_snow")
    def assess_snow(self, state: WeatherGraphState) -> dict[str, Any]:
        return self._assess(state)

    @node("assess_mixed")
    def assess_mixed(self, state: WeatherGraphState) -> dict[str, Any]:
        """진눈깨비: 기준표는 비·눈 중 더 짧은 간격, 사진은 폭우 사진."""
        return self._assess(state)

    # -- 사진 깊이 추정 (NPU) ---------------------------------------------------

    @node("estimate_depth")
    def estimate_depth(self, state: WeatherGraphState) -> dict[str, Any]:
        """사진으로 쌓인 물·눈 깊이를 추정해 판정한다 (reasoning 끔).

        사진 판정을 쓸 수 없으면 기상청 기준표(kma_level)로 대신한다. 오류를 error에 남기지 않는다
        (error는 관측 실패 전용이라 schedule이 재시도 간격으로 바꾸기 때문).
        """
        ptype = state.get("precip_type", "none")
        update: dict[str, Any] = {
            "image_path": None,
            "depth_cm": None,
            "depth_confidence": None,
            "depth_reason": "",
            "depth_note": "",
        }

        path = pick_image(self.settings.image_dir, ptype, self.rng)
        parsed = None
        if path is None:
            note = "사진 없음"
        elif self.chat is None or self.chat_settings is None:
            note = "NPU(채팅 클라이언트) 없음"
        else:
            update["image_path"] = str(path)
            try:
                result = self.chat.complete(
                    build_depth_messages(ptype, path, path.name),
                    max_tokens=self.chat_settings.aux_max_tokens,
                    reasoning=False,
                    trace_name="estimate-photo-depth",
                    model=self.chat_settings.depth_model,
                )
                update["llm_calls"] = [llm_call_record("estimate_depth", result, False)]
                parsed = parse_depth(result.content)
                note = "" if parsed else "NPU 응답을 읽을 수 없음"
            except Exception as exc:
                note = "NPU 오류: " + self.format_error("estimate_depth", exc)

        if parsed is not None:
            update.update(
                depth_cm=parsed["depth_cm"],
                depth_confidence=parsed["confidence"],
                depth_reason=parsed["reason"],
            )
            if parsed["confidence"] == "낮음":
                note = "사진 추정 신뢰도 낮음"
                parsed = None

        if parsed is not None:
            level = depth_level(parsed["depth_cm"])
            update.update(self._level_update(level), judged_by="image")
            if level == ALERT:
                update["alert_reason"] = f"사진 추정 깊이 {parsed['depth_cm']:g}cm (4cm 이상)"
            return update

        level = state.get("kma_level")
        update.update(self._level_update(level), judged_by="kma_fallback", depth_note=note)
        if level == ALERT:
            update["alert_reason"] = f"기상청 기준표 (사진 판정 불가: {note})"
        return update

    # -- 경고 경로 ------------------------------------------------------------

    @node("alert")
    def alert(self, state: WeatherGraphState) -> dict[str, Any]:
        """경고 화면 정보, 감시할 영상, 다음 측정 시각(경고 뒤 alert_recheck_minutes).

        영상 감시는 다음 노드 watch_video가 VideoDepthMonitor로 한다 (그래프 안).
        """
        return {
            "alert": True,
            "alert_message": ALERT_MESSAGE,
            "video_source": self.settings.video_source,
            "next_check_at": next_check_at(state["checked_at"], ALERT, self.settings),
        }

    # -- 경고 뒤 영상 감시 (NPU) ------------------------------------------------

    def _make_monitor(self, source: str, ptype: str) -> Any:
        if self.video_monitor_factory is not None:
            return self.video_monitor_factory(source, ptype)
        return VideoDepthMonitor.from_settings(
            self.chat, self.chat_settings.aux_max_tokens, self.settings, source=source, ptype=ptype,
            model=self.chat_settings.depth_model,  # 사진 판정(estimate_depth)과 같은 모델
        )

    @node("watch_video")
    def watch_video(self, state: WeatherGraphState) -> dict[str, Any]:
        """영상을 실시간으로 보며 차오르는 높이를 추정한다. 침수가 확인되면 그 자리에서 멈춘다.

        결과는 video_status: confirmed(침수 확인) | not_confirmed(영상 끝·최대 시간) | error | skipped(NPU 없음).
        오류를 error에 남기지 않는다 (error는 관측 실패 전용).
        """
        update: dict[str, Any] = {
            "video_confirmed": False,
            "video_confirmed_at": None,
            "video_depth_cm": None,
            "video_max_depth_cm": None,
            "video_rate_cm_per_min": None,
            "video_samples": [],
            "video_skipped": 0,
            "video_note": "",
            "scene_frame": None,
        }
        if self.chat is None or self.chat_settings is None:
            update.update(video_status="skipped", video_note="NPU(채팅 클라이언트) 없음")
            return update

        source = state.get("video_source") or self.settings.video_source
        writer = _stream_writer()
        samples: list[dict[str, Any]] = []
        confirmed = last = None
        monitor = None
        try:
            monitor = self._make_monitor(source, state.get("precip_type", "rain"))
            for step in monitor.run(
                realtime=self.video_realtime,
                stop_on_alert=True,
                max_duration_sec=self.settings.video_max_sec,
            ):
                last = step.sample
                samples.append(sample_record(last))
                writer({VIDEO_STREAM_KEY: {"step": step, "skipped": getattr(monitor, "skipped", 0)}})
                if last.alert:
                    confirmed = step
        except Exception as exc:
            update.update(
                video_samples=samples,
                video_status="error",
                video_note="영상 감시 오류: " + self.format_error("watch_video", exc),
            )
            return update

        depths = [r["smoothed_cm"] for r in samples if r["smoothed_cm"] is not None]
        update.update(
            video_samples=samples,
            video_skipped=getattr(monitor, "skipped", 0),
            video_max_depth_cm=max(depths) if depths else None,
        )
        if confirmed is not None:
            s = confirmed.sample
            frame = confirmed.raw_frame if confirmed.raw_frame is not None else confirmed.frame
            update.update(
                video_status="confirmed",
                video_confirmed=True,
                video_confirmed_at=s.t_sec,
                video_depth_cm=s.smoothed_cm,
                video_rate_cm_per_min=s.rate_cm_per_min,
                scene_frame=encode_jpeg(frame),
            )
            return update

        if not samples:
            note = "영상에서 판정한 프레임이 없음"
        elif not depths:
            note = "모든 프레임 판정 실패 (NPU 오류·신뢰도 낮음)"
        else:
            note = f"영상이 끝나거나 최대 감시 시간({self.settings.video_max_sec:g}초) 안에 침수가 확인되지 않음"
        update.update(
            video_status="not_confirmed",
            video_depth_cm=last.smoothed_cm if last else None,
            video_rate_cm_per_min=last.rate_cm_per_min if last else None,
            video_note=note,
        )
        return update

    @node("describe_scene")
    def describe_scene(self, state: WeatherGraphState) -> dict[str, Any]:
        """처음 침수가 확인된 시점 프레임으로 침수 상황·주변 상황·주변 구조물을 텍스트로 받는다 (reasoning 끔)."""
        facts = scene_facts(state, self.settings.video_smooth_sec)
        frame = state.get("scene_frame")
        update: dict[str, Any] = {}
        report, note = None, ""
        if not frame:
            note = "확인 시점 프레임 없음"
        elif self.chat is None:
            note = "NPU(채팅 클라이언트) 없음"
        else:
            try:
                result = self.chat.complete(
                    build_scene_messages(state.get("precip_type", "rain"), frame, facts),
                    max_tokens=self.settings.scene_max_tokens,
                    reasoning=False,
                    trace_name="describe-scene",
                    trace_image=True,  # trace에 보내는 이미지는 이 침수 확인 화면 한 장뿐
                    model=self.chat_settings.scene_model if self.chat_settings else None,
                )
                update["llm_calls"] = [llm_call_record("describe_scene", result, False)]
                report = clean_scene_report(result.content)
                if report is None:
                    note = "NPU 응답이 비어 있음"
                elif result.finish_reason == "length":
                    note = "설명이 길어 중간에 잘림"
            except Exception as exc:
                note = "NPU 오류: " + self.format_error("describe_scene", exc)

        if report is not None:
            update.update(scene_report=report, scene_source="npu", scene_note=note)
        else:
            update.update(scene_report=template_scene_report(facts, note), scene_source="template",
                          scene_note=note)
        return update

    # -- 사례 검색 결과가 없을 때 --------------------------------------------------

    @node("guide_fallback")
    def guide_fallback(self, state: WeatherGraphState) -> dict[str, Any]:
        """검색 오류(rag_error)와 사례 0건(색인이 비었음 등)을 구분한 최종 문장."""
        if state.get("rag_error"):
            return {"final_answer": GUIDE_ERROR_MESSAGE, "no_evidence": False}
        return {"final_answer": NO_EVIDENCE_MESSAGE, "no_evidence": True}

    # -- 다음 측정 ------------------------------------------------------------

    @node("schedule")
    def schedule(self, state: WeatherGraphState) -> dict[str, Any]:
        """경고가 아닌 경우의 다음 측정 시각. 관측 오류면 재시도 간격."""
        error = bool(state.get("error"))
        level: Level = None if error else state.get("interval_min")
        return {"next_check_at": next_check_at(state["checked_at"], level, self.settings, error=error)}
