"""경고 뒤 실시간 영상 감시: 영상에서 짧은 간격으로 프레임을 뽑아 NPU로 물·눈 깊이를 추정하고 추세를 계산한다.

흐름:
    VideoSource (파일 또는 rtsp:// 같은 스트림)
      → interval_sec마다 프레임 1장 → 가로 max_width로 축소 → JPEG
      → NPU 깊이 추정 (사진 판정과 같은 프롬프트·파서). 최대 max_in_flight개를 동시에 보낸다
      → 결과를 영상 시간 순서대로 DepthTracker에 넣는다:
        최근 smooth_sec초 중앙값, 직전 대비 변화, 상승 속도(cm/분), 4cm 기준 대비, 기준 이상 지속 시간

- NPU 한 번이 약 1초라 한 장씩 보내면 1초보다 자주 판정할 수 없다. 여러 장을 동시에 보내 간격을 줄인다
  (지연은 응답 시간만큼 남는다). 실측: 768px, 동시 4개 → 초당 약 3.2장, 지연 약 1.1~1.6초.
- realtime=True: 실제 시간에 맞춰 간격마다 프레임을 보낸다. 동시 요청이 꽉 차 있으면 그 프레임은 건너뛴다
  (밀린 프레임을 몰아서 보지 않는다). realtime=False: 영상 시간 기준으로 빠짐없이 보낸다 (확인·테스트용).
- 스트림은 실제 시간 기준으로 최신 프레임을 읽고, 기다리는 동안 버퍼를 비운다.
- 프레임 한 장의 판정이 실패해도 감시는 멈추지 않는다 (그 장만 추세 계산에서 빠짐).
- 영상 경고는 한 번 켜지면 끝날 때까지 유지한다 (자동 해제 없음).
"""

from __future__ import annotations

import statistics
import time
from collections import deque
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import cv2
import numpy as np

from . import tracing
from .prompts import build_depth_messages
from .weather import parse_depth

DEPTH_ALERT_CM = 4.0


class VideoOpenError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# 영상 읽기
# ---------------------------------------------------------------------------


def is_stream(source: str) -> bool:
    return "://" in source


class VideoSource:
    """cv2.VideoCapture 감싸기. 파일은 frame_at(t), 스트림은 latest()로 읽는다."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.stream = is_stream(source)
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise VideoOpenError("영상을 열 수 없습니다" + ("" if self.stream else f": {source}"))
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
        self.fps = fps if fps > 0 else 30.0
        count = self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        self.duration = count / self.fps if count > 0 and not self.stream else None
        self._next_index = 0  # 다음에 grab할 프레임 번호

    def frame_at(self, t_sec: float) -> np.ndarray | None:
        """t_sec 시점의 프레임 (앞으로만 감). 영상이 끝났으면 None."""
        target = max(int(round(t_sec * self.fps)), self._next_index)
        while self._next_index < target:  # 디코딩 없이 건너뛰기
            if not self.cap.grab():
                return None
            self._next_index += 1
        ok, frame = self.cap.read()
        if not ok:
            return None
        self._next_index += 1
        return frame

    def latest(self) -> np.ndarray | None:
        """스트림에서 다음 프레임을 읽는다 (감시 루프가 대기 중 버퍼를 비워 두므로 최신에 가깝다)."""
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self) -> None:
        self.cap.release()

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def resize_frame(frame: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    return cv2.resize(frame, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def encode_jpeg(frame: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("프레임을 JPEG로 바꾸지 못했습니다")
    return buf.tobytes()


# ---------------------------------------------------------------------------
# NPU 깊이 추정
# ---------------------------------------------------------------------------


def estimate_frame(chat: Any, max_tokens: int, jpeg: bytes, ptype: str,
                   model: str | None = None) -> dict[str, Any]:
    """프레임 한 장 깊이 추정. 예외를 내지 않고 note에 적는다 (키·주소가 섞일 수 있어 예외 종류만).

    model이 None이면 채팅 클라이언트의 기본 모델(settings.chat_model).
    """
    out: dict[str, Any] = {"depth_cm": None, "confidence": None, "reason": "", "note": "", "seconds": None}
    try:
        result = chat.complete(
            build_depth_messages(ptype, jpeg, "frame.jpg"), max_tokens=max_tokens, reasoning=False,
            trace_name="judge-video-frame", model=model,
        )
    except Exception as exc:
        out["note"] = f"NPU 오류: {type(exc).__name__}"
        return out
    out["seconds"] = result.total_time
    parsed = parse_depth(result.content)
    if parsed is None:
        out["note"] = "응답을 읽을 수 없음"
        return out
    out.update(parsed)
    if parsed["confidence"] == "낮음":
        out["note"] = "신뢰도 낮음 (추세 계산에서 제외)"
    return out


# ---------------------------------------------------------------------------
# 추세 계산 (시간 기준이라 판정 간격을 바꿔도 의미가 같다)
# ---------------------------------------------------------------------------


@dataclass
class DepthSample:
    t_sec: float  # 영상 시간 (스트림은 감시 시작부터 지난 시간)
    depth_cm: float | None  # 이번 프레임 원래 추정치
    confidence: str | None
    reason: str = ""
    note: str = ""
    npu_seconds: float | None = None
    latency_sec: float | None = None  # 프레임을 읽은 뒤 결과가 나올 때까지 (화면 지연)
    used: bool = False  # 추세 계산에 썼는지 (추정 성공 + 신뢰도 낮음 아님)
    smoothed_cm: float | None = None  # 최근 smooth_sec초 중앙값
    delta_cm: float | None = None  # 직전 중앙값 대비 변화
    rate_cm_per_min: float | None = None  # 최근 rate_window 동안 상승 속도
    to_threshold_cm: float | None = None  # 기준 - 중앙값 (음수면 초과)
    over_sec: float = 0.0  # 기준 이상이 이어진 시간 (쓸 수 없는 프레임은 건너뜀)
    alert: bool = False  # 영상 경고 (한 번 켜지면 유지)


@dataclass
class DepthTracker:
    threshold_cm: float = DEPTH_ALERT_CM
    smooth_sec: float = 5.0  # 최근 몇 초의 추정치로 중앙값을 낼지
    alert_sec: float = 3.0  # 기준 이상이 몇 초 이어지면 영상 경고로 볼지
    rate_window_sec: float = 60.0
    _points: list[tuple[float, float]] = field(default_factory=list)  # (t, 원래 추정)
    _smoothed: list[tuple[float, float]] = field(default_factory=list)  # (t, 중앙값)
    _over_since: float | None = None
    _alert: bool = False

    def add(self, t_sec: float, est: dict[str, Any]) -> DepthSample:
        """결과는 영상 시간 순서대로 넣어야 한다."""
        sample = DepthSample(
            t_sec=t_sec,
            depth_cm=est.get("depth_cm"),
            confidence=est.get("confidence"),
            reason=est.get("reason", ""),
            note=est.get("note", ""),
            npu_seconds=est.get("seconds"),
        )
        sample.used = sample.depth_cm is not None and sample.confidence != "낮음"
        if sample.used:
            depth = float(sample.depth_cm)
            self._points.append((t_sec, depth))
            self._points = [(t, v) for t, v in self._points if t >= t_sec - self.smooth_sec]
            smoothed = statistics.median(v for _, v in self._points)
            if self._smoothed:
                sample.delta_cm = smoothed - self._smoothed[-1][1]
            self._smoothed.append((t_sec, smoothed))
            self._smoothed = [(t, v) for t, v in self._smoothed if t >= t_sec - self.rate_window_sec]
            if depth >= self.threshold_cm:
                if self._over_since is None:
                    self._over_since = t_sec
                if t_sec - self._over_since >= self.alert_sec:
                    self._alert = True
            else:
                self._over_since = None

        if self._smoothed:
            sample.smoothed_cm = self._smoothed[-1][1]
            sample.to_threshold_cm = self.threshold_cm - sample.smoothed_cm
            sample.rate_cm_per_min = self._rate(t_sec)
        sample.over_sec = t_sec - self._over_since if self._over_since is not None else 0.0
        sample.alert = self._alert
        return sample

    def _rate(self, now: float) -> float | None:
        window = [(t, v) for t, v in self._smoothed if now - t <= self.rate_window_sec]
        if len(window) < 2 or window[-1][0] <= window[0][0]:
            return None
        (t0, v0), (t1, v1) = window[0], window[-1]
        return (v1 - v0) / (t1 - t0) * 60.0


# ---------------------------------------------------------------------------
# 화면 표시 (영상 위에 숫자 그리기)
# ---------------------------------------------------------------------------


_BGR = {"alert": (37, 48, 217), "watch": (0, 153, 242), "normal": (56, 128, 24), "none": (99, 104, 95)}


def sample_color(sample: DepthSample | None, threshold: float = DEPTH_ALERT_CM) -> str:
    if sample is None or sample.smoothed_cm is None:
        return "none"
    if sample.alert or sample.smoothed_cm >= threshold:
        return "alert"
    if sample.smoothed_cm >= 1:
        return "watch"
    return "normal"


def draw_overlay(frame: np.ndarray, sample: DepthSample, threshold: float = DEPTH_ALERT_CM) -> np.ndarray:
    """프레임 왼쪽 위에 추정치를 그린다 (OpenCV는 한글을 못 그려 숫자·영문만)."""
    out = frame.copy()
    color = _BGR[sample_color(sample, threshold)]
    lines = []
    if sample.smoothed_cm is not None:
        lines.append(f"DEPTH {sample.smoothed_cm:.1f} cm")
    else:
        lines.append("DEPTH --")
    raw = f"{sample.depth_cm:g}" if sample.depth_cm is not None else "--"
    delta = f"{sample.delta_cm:+.1f}" if sample.delta_cm is not None else "--"
    lines.append(f"raw {raw} cm  d {delta} cm")
    lag = f"  lag {sample.latency_sec:.1f}s" if sample.latency_sec is not None else ""
    lines.append(f"t {sample.t_sec:5.1f}s{lag}" + ("   ALERT" if sample.alert else ""))

    scale = max(out.shape[1] / 768, 0.5)
    font, thick = cv2.FONT_HERSHEY_SIMPLEX, max(1, int(round(2 * scale)))
    sizes = [0.9 * scale, 0.6 * scale, 0.6 * scale]
    pad, y = int(10 * scale), int(10 * scale)
    width = max(cv2.getTextSize(s, font, z, thick)[0][0] for s, z in zip(lines, sizes)) + 2 * pad
    height = sum(int(34 * z) for z in sizes) + 2 * pad
    cv2.rectangle(out, (y, y), (y + width, y + height), color, -1)
    cy = y + pad
    for text, size in zip(lines, sizes):
        cy += int(30 * size)
        cv2.putText(out, text, (y + pad, cy), font, size, (255, 255, 255), thick, cv2.LINE_AA)
        cy += int(4 * size)
    return out


# ---------------------------------------------------------------------------
# 감시 루프
# ---------------------------------------------------------------------------


@dataclass
class VideoStep:
    frame: np.ndarray  # 축소 + 숫자를 그린 프레임 (BGR, 화면 표시용)
    sample: DepthSample
    raw_frame: np.ndarray | None = None  # 숫자를 그리지 않은 축소 프레임 (상황 설명용)


@dataclass
class _Pending:
    t_sec: float
    frame: np.ndarray
    read_at: float  # 프레임을 읽은 시각 (clock)
    future: Future


class VideoDepthMonitor:
    def __init__(
        self,
        chat: Any,
        max_tokens: int,
        source: str,
        *,
        ptype: str = "rain",
        interval_sec: float = 0.5,
        max_in_flight: int = 4,
        max_width: int = 768,
        tracker: DepthTracker | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        executor_factory: Callable[[int], Executor] | None = None,  # 테스트에서 가짜 실행기
        poll_sec: float = 0.02,
        model: str | None = None,  # 깊이 판정 모델 (None이면 채팅 클라이언트 기본 모델)
    ) -> None:
        if interval_sec <= 0:
            raise ValueError("interval_sec는 0보다 커야 합니다")
        if max_in_flight < 1:
            raise ValueError("max_in_flight는 1 이상이어야 합니다")
        self.chat = chat
        self.max_tokens = max_tokens
        self.source = source
        self.ptype = ptype if ptype in ("rain", "snow", "mixed") else "rain"
        self.interval = interval_sec
        self.max_in_flight = max_in_flight
        self.max_width = max_width
        self.tracker = tracker or DepthTracker()
        self.clock = clock
        self.sleep = sleep
        self.executor_factory = executor_factory or (lambda n: ThreadPoolExecutor(max_workers=n))
        self.poll = poll_sec
        self.model = model
        self.skipped = 0  # 동시 요청이 꽉 차 건너뛴 프레임 수 (realtime)

    @classmethod
    def from_settings(cls, chat: Any, max_tokens: int, settings: Any, source: str | None = None,
                      ptype: str = "rain", **kwargs: Any) -> "VideoDepthMonitor":
        return cls(
            chat,
            max_tokens,
            source or settings.video_source,
            ptype=ptype,
            interval_sec=settings.video_interval_sec,
            max_in_flight=settings.video_max_in_flight,
            max_width=settings.video_max_width,
            tracker=DepthTracker(smooth_sec=settings.video_smooth_sec, alert_sec=settings.video_alert_sec),
            **kwargs,
        )

    def _estimate(self, small: np.ndarray) -> dict[str, Any]:
        return estimate_frame(self.chat, self.max_tokens, encode_jpeg(small), self.ptype, self.model)

    def _finish(self, item: _Pending) -> VideoStep:
        est = item.future.result()  # _estimate는 예외를 내지 않는다
        sample = self.tracker.add(item.t_sec, est)
        sample.latency_sec = self.clock() - item.read_at
        return VideoStep(frame=draw_overlay(item.frame, sample, self.tracker.threshold_cm),
                         sample=sample, raw_frame=item.frame)

    def _idle(self, src: VideoSource, seconds: float) -> None:
        """기다린다. 스트림은 그동안 버퍼를 비워 다음에 최신 프레임을 읽게 한다."""
        if seconds <= 0:
            return
        if src.stream:
            deadline = self.clock() + seconds
            while self.clock() < deadline and src.cap.grab():
                pass
        else:
            self.sleep(seconds)

    def run(self, *, realtime: bool = True, stop: Callable[[], bool] = lambda: False,
            max_samples: int | None = None, stop_on_alert: bool = False,
            max_duration_sec: float | None = None) -> Iterator[VideoStep]:
        """판정 결과가 나올 때마다 영상 시간 순서로 VideoStep을 돌려준다.

        멈추는 조건: 영상 끝, stop(), max_samples, stop_on_alert(영상 경고가 켜진 결과를 내보낸 직후),
        max_duration_sec(영상 시간이 넘으면 더 보내지 않고 남은 결과만 내보냄).
        멈출 때 아직 안 끝난 요청은 버린다.
        """
        pending: deque[_Pending] = deque()
        executor = self.executor_factory(self.max_in_flight)
        # 스레드 풀 작업은 지금 문맥(watch_video 관측)을 복사해 돌린다. 안 그러면 프레임마다 따로 떨어진 trace가 생긴다
        estimate = tracing.in_context(self._estimate)
        try:
            with VideoSource(self.source) as src:
                start = self.clock()
                next_t, sent, done, ended = 0.0, 0, 0, False
                while not stop():
                    # 1) 끝난 결과를 순서대로 내보낸다 (앞 요청이 끝나야 뒤 요청도 내보냄)
                    while pending and pending[0].future.done():
                        step = self._finish(pending.popleft())
                        yield step
                        done += 1
                        if max_samples is not None and done >= max_samples:
                            return
                        if stop_on_alert and step.sample.alert:
                            return
                    if ended or (max_samples is not None and sent >= max_samples):
                        if not pending:
                            return
                        if realtime:
                            self._idle(src, self.poll)
                        else:
                            pending[0].future.result()
                        continue

                    # 2) 보낼 차례인 프레임을 보낸다
                    now = self.clock() - start
                    if realtime and now < next_t:
                        self._idle(src, min(next_t - now, self.poll) if pending else next_t - now)
                        continue
                    if len(pending) >= self.max_in_flight:
                        if realtime:  # 꽉 참 → 이번 프레임은 건너뛰고 다음 차례로
                            self.skipped += 1
                            next_t += self.interval
                        else:
                            pending[0].future.result()
                        continue

                    t = now if src.stream else next_t
                    if max_duration_sec is not None and t > max_duration_sec:
                        ended = True
                        continue
                    frame = src.latest() if src.stream else src.frame_at(t)
                    if frame is None:
                        ended = True
                        continue
                    small = resize_frame(frame, self.max_width)
                    pending.append(_Pending(t, small, self.clock(), executor.submit(estimate, small)))
                    sent += 1
                    next_t = t + self.interval
                    if realtime:  # 늦어졌으면 지금 시각 이후의 차례로 맞춘다
                        now = self.clock() - start
                        while next_t < now - self.interval:
                            next_t += self.interval
                            self.skipped += 1
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
