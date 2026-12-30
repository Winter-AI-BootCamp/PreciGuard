"""측정 한 번(그래프 실행)을 백그라운드 스레드에서 돌린다. test_frontend/app.py 전용.

Streamlit은 버튼·위젯을 누를 때마다 스크립트를 처음부터 다시 실행한다. 그래프를 스크립트 안에서 돌리면
화면을 바꾸거나 설정을 만질 때 영상 감시가 끊기므로, 그래프는 스레드에서 돌리고 결과만 이 객체에 쌓는다.
화면은 실행 중일 때 1초마다 이 객체를 다시 읽어 그린다. 스레드는 Streamlit을 직접 부르지 않는다.

- state: 노드가 끝날 때마다 받은 그래프 State 전체
- video: watch_video 진행 상황 (판정 샘플, 마지막 프레임, 건너뛴 프레임 수, 상태)
- unseen: 경고로 영상 판독이 시작됐는데 사용자가 아직 '비디오 판독' 화면을 열지 않음 (사이드바 ⚠)
- stop(): '정지'. 영상 감시기에 stop을 끼워 넣어 프레임 판정을 바로 멈추고, 그 뒤 노드는 실행하지 않는다.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Iterable

from preciguard.weather_nodes import VIDEO_STREAM_KEY


class StoppableMonitor:
    """영상 감시기 감싸개: run()에 stop을 끼워 넣는다.

    LangGraph 스트림을 닫아도 이미 돌고 있는 노드(watch_video)는 끝까지 돈다. 그래서 감시기 자체를 멈춘다.
    """

    def __init__(self, inner: Any, stop: Callable[[], bool]) -> None:
        self.inner = inner
        self._stop = stop

    @property
    def skipped(self) -> int:
        return getattr(self.inner, "skipped", 0)

    def run(self, **kwargs: Any) -> Any:
        outer = kwargs.pop("stop", None)
        kwargs["stop"] = (lambda: self._stop() or outer()) if outer else self._stop
        return self.inner.run(**kwargs)


class GraphRun:
    """측정 한 번의 실행과 결과."""

    def __init__(
        self,
        initial_state: dict[str, Any],
        *,
        edges: list[tuple[str, str, bool]] | None = None,
        inputs: Any = None,
        prev_alert: dict[str, Any] | None = None,
        settings: Any = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.state: dict[str, Any] = dict(initial_state)
        self.edges = edges or []
        self.inputs = inputs  # 시뮬레이션 설정 (바뀌면 이전 결과를 숨긴다)
        self.prev_alert = prev_alert  # 직전 측정이 경고였으면 요약 ('경고 해제' 배너용)
        self.settings = settings  # 이 실행에 쓴 날씨·영상 설정 (화면 설명용)
        self.video: dict[str, Any] = {"samples": [], "frame": None, "skipped": 0, "status": "idle"}
        self.video_enabled = False  # NPU가 있어 영상 판독을 하는 실행인지
        self.video_started_at: float | None = None
        self.unseen = False
        self.error = ""
        self.clock = clock
        self._stop = threading.Event()
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    # -- 상태 -----------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._thread is not None and not self._done.is_set()

    @property
    def stopped(self) -> bool:
        """사용자가 '정지'를 눌렀다."""
        return self._stop.is_set()

    @property
    def alerted(self) -> bool:
        return bool(self.state.get("alert"))

    def video_elapsed(self) -> float:
        """영상 판독을 시작한 뒤 흐른 시간(초). 영상을 그 위치부터 재생하는 데 쓴다."""
        if self.video_started_at is None:
            return 0.0
        return max(0.0, self.clock() - self.video_started_at)

    def mark_seen(self) -> None:
        self.unseen = False

    # -- 실행 -----------------------------------------------------------------

    def monitor_factory(self, factory: Callable[[str, str], Any]) -> Callable[[str, str], Any]:
        """WeatherNodes(video_monitor_factory=...)에 넘길 함수: 만든 감시기를 '정지'로 멈출 수 있게 감싼다."""
        return lambda source, ptype: StoppableMonitor(factory(source, ptype), self._stop.is_set)

    def start(self, stream: Callable[[], Iterable[tuple[str, Any]]], *, video_enabled: bool,
              background: bool = True) -> None:
        """stream()은 app.stream(..., stream_mode=["custom", "values"])를 돌려주는 함수."""
        self.video_enabled = video_enabled
        self._thread = threading.Thread(target=self._consume, args=(stream,), daemon=True,
                                        name="preciguard-graph")
        if background:
            self._thread.start()
        else:
            self._thread.run()

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: float | None = None) -> bool:
        """끝날 때까지 기다린다 (테스트용). 끝났으면 True."""
        return self._done.wait(timeout)

    def _consume(self, stream: Callable[[], Iterable[tuple[str, Any]]]) -> None:
        gen = None
        try:
            gen = stream()
            for mode, chunk in gen:
                if mode == "values":
                    self._on_values(chunk)
                elif isinstance(chunk, dict) and VIDEO_STREAM_KEY in chunk:
                    self._on_video(chunk[VIDEO_STREAM_KEY])
                if self._stop.is_set():
                    break
        except Exception as exc:
            # 노드 오류는 @node가 State에 남긴다. 여기는 그래프 밖 오류라 키·주소가 섞일 수 있어 종류만 남긴다
            self.error = f"그래프 실행 오류: {type(exc).__name__}"
        finally:
            close = getattr(gen, "close", None)
            if close is not None:
                close()
            if self.video["status"] == "running":
                self.video["status"] = "stopped"
            self._done.set()

    def _on_values(self, chunk: dict[str, Any]) -> None:
        first_alert = bool(chunk.get("alert")) and not self.state.get("alert")
        self.state = chunk
        if first_alert:  # alert 노드가 끝났다 → 영상 판독 시작
            self.video["status"] = "running" if self.video_enabled else "idle"
            if self.video_enabled:
                self.video_started_at = self.clock()
                self.unseen = True
        if chunk.get("video_status"):  # watch_video가 끝났다
            status = chunk["video_status"]
            # '정지'로 감시기가 멈추면 watch_video는 '미확인'으로 끝난다 → 화면에는 '중단'으로 보여준다
            self.video["status"] = "stopped" if status == "not_confirmed" and self.stopped else status

    def _on_video(self, payload: dict[str, Any]) -> None:
        step = payload["step"]
        self.video["samples"].append(step.sample)
        self.video["frame"] = step.frame
        self.video["skipped"] = payload.get("skipped", 0)
