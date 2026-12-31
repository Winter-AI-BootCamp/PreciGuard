"""날씨 자동 감시: 그래프가 정한 다음 측정 시각(next_check_at)마다 측정을 반복한다.

    측정(그래프 1회) → 기록 → next_check_at까지 대기 → 측정 → ...

- 측정은 날씨 그래프를 그대로 실행한다 (경고면 영상 감시·상황 보고·사례 기반 조치 추천까지).
- 측정마다 results/weather_log.jsonl에 한 줄을 남긴다. 상황 보고 화면은 results/scenes/에 JPEG로 저장한다.
- 직전 측정과 비교해 event를 붙인다: alert(경고 발생) | alert_continue(경고 지속) | release(경고 해제).
  관측 오류로 끝난 측정은 날씨를 알 수 없어 해제로 보지 않는다. 시작할 때 로그 마지막 줄로 직전 경고 여부를 되살린다.
- results/weather_monitor_status.json에 상태(측정 중/대기/종료, 마지막·다음 조회 시각)를 쓴다.
  대기 중에는 heartbeat_sec마다 갱신해 대시보드가 실행 여부를 알 수 있게 한다.
- 그래프 실행이 예외로 끝나면(노드 밖 오류) 오류로 기록하고 error_retry_minutes 뒤에 다시 측정한다.
- notifier(notify.Notifier)를 주면 담당자에게 메일을 보낸다:
  경고가 나는 순간 '경고 발생'(별도 스레드, 영상 판독을 기다리지 않음), 측정이 끝나면 '판독 결과',
  경고 해제, 연결·시스템 오류(Langfuse trace id 포함, 같은 오류는 한 번만). 경고 지속 중에는 보내지 않는다.
  보낸 오류 종류는 상태 파일(notified_errors)에 남겨 다시 켜도 중복 메일이 가지 않는다.
  기록에는 trace_id, trace_url, mail(메일별 성공 여부)을 남긴다.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from .cases import case_id
from .notify import MailResult, Notifier, classify_errors
from .state import initial_weather_state
from .weather_graph import stream_traced

EVENT_ALERT = "alert"
EVENT_CONTINUE = "alert_continue"
EVENT_RELEASE = "release"

# 기록에 남길 State 필드 (프레임 이미지·판정 기록 같은 큰 값은 뺀다)
_RECORD_FIELDS = (
    "checked_at", "observed_at", "pty", "precip_type", "rn1_mm", "snow_cm",
    "kma_level", "judged_by", "level", "interval_min", "next_check_at",
    "image_path", "depth_cm", "depth_confidence", "depth_note",
    "alert", "alert_message", "alert_reason", "error",
    "video_status", "video_confirmed_at", "video_depth_cm", "video_max_depth_cm",
    "video_rate_cm_per_min", "video_skipped", "video_note",
    "scene_report", "scene_source", "scene_note", "route",
)

# 사례 기반 조치 추천(retrieve → generate → finalize | guide_fallback)을 거쳤을 때만 남기는 필드
_RAG_RECORD_FIELDS = (
    "search_query", "top_similarity", "rejected", "rag_error", "recommend_error", "no_evidence", "unsourced_items",
    "final_answer",
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds")
    return value


def parse_time(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


def decide_event(prev_alert: bool, state: dict[str, Any]) -> str | None:
    if state.get("alert"):
        return EVENT_CONTINUE if prev_alert else EVENT_ALERT
    if prev_alert and not state.get("error"):
        return EVENT_RELEASE
    return None


def read_records(log_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """로그의 마지막 limit줄 (깨진 줄은 건너뜀). 파일이 없으면 빈 목록."""
    if not log_path.is_file():
        return []
    rows = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows[-limit:] if limit else rows


def read_status(status_path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class WeatherMonitor:
    def __init__(
        self,
        app: Any,  # 컴파일된 날씨 그래프
        log_path: Path,
        status_path: Path,
        scene_dir: Path,
        *,
        error_retry_minutes: int = 30,
        heartbeat_sec: float = 60.0,
        clock: Callable[[], datetime] = datetime.now,
        sleep: Callable[[float], None] = time.sleep,
        on_record: Callable[[dict[str, Any]], None] | None = None,  # 측정마다 (화면 출력용)
        notifier: Notifier | None = None,  # 담당자 메일 (None이면 보내지 않음)
        mail_wait_sec: float = 30.0,  # 기록을 쓰기 전 '경고 발생' 메일 전송을 기다리는 최대 시간
    ) -> None:
        self.app = app
        self.log_path = Path(log_path)
        self.status_path = Path(status_path)
        self.scene_dir = Path(scene_dir)
        self.error_retry = timedelta(minutes=error_retry_minutes)
        self.heartbeat = heartbeat_sec
        self.clock = clock
        self.sleep = sleep
        self.on_record = on_record
        self.notifier = notifier
        self.mail_wait_sec = mail_wait_sec
        previous = read_status(self.status_path) or {}
        recent = read_records(self.log_path, limit=50)
        last = recent[-1:]
        # 직전 경고 여부는 관측 오류가 아닌 마지막 기록으로 (오류 측정은 날씨를 모른다)
        known = next((r for r in reversed(recent) if r.get("alert") or not r.get("error")), None)
        self.prev_alert = bool(known and known.get("alert"))
        self.status: dict[str, Any] = {
            "state": "starting",
            "pid": os.getpid(),
            "started_at": _jsonable(self.clock()),
            "last_checked_at": last[-1].get("checked_at") if last else None,
            "last_observed_at": last[-1].get("observed_at") if last else None,
            "last_level": last[-1].get("level") if last else None,
            "last_alert": self.prev_alert,
            "last_event": last[-1].get("event") if last else None,
            "last_error": None,
            "next_check_at": None,
            # 이미 메일로 알린 시스템 오류 종류 (그 오류가 없는 측정이 나오면 지운다)
            "notified_errors": list(previous.get("notified_errors") or []),
        }

    # -- 상태 파일 ----------------------------------------------------------------

    def _set_status(self, **changes: Any) -> None:
        self.status.update({k: _jsonable(v) for k, v in changes.items()})
        self.status["updated_at"] = _jsonable(self.clock())
        _write_json_atomic(self.status_path, self.status)

    # -- 측정 1회 ------------------------------------------------------------------

    def _record(self, state: dict[str, Any], started: datetime, seconds: float) -> dict[str, Any]:
        record = {k: _jsonable(state.get(k)) for k in _RECORD_FIELDS if k in state}
        record["checked_at"] = _jsonable(state.get("checked_at", started))
        if not record.get("level") and not state.get("error"):  # 맑음은 판정 노드를 거치지 않아 level이 없다
            record["level"] = "alert" if state.get("alert") else "normal"
        if "retrieve" in (state.get("route") or []):
            record.update({k: _jsonable(state.get(k)) for k in _RAG_RECORD_FIELDS if k in state})
            # RetrievedDoc은 JSON으로 못 남기므로 요약만 (documents=사례, rules=규정·지침)
            for key in ("documents", "rules"):
                record[key] = [
                    {"case_id": case_id(d), "precip_type": d.metadata.get("precip_type"),
                     "similarity": round(d.similarity, 3)}
                    for d in state.get(key) or []
                ]
        record["event"] = decide_event(self.prev_alert, state)
        record["duration_sec"] = round(seconds, 2)
        frame = state.get("scene_frame")
        if frame:
            self.scene_dir.mkdir(parents=True, exist_ok=True)
            path = self.scene_dir / f"scene_{started:%Y%m%d_%H%M%S}.jpg"
            path.write_bytes(frame)
            record["scene_frame_path"] = str(path)
        return record

    # -- 메일 ----------------------------------------------------------------------

    def _send_in_background(self, send: Callable[[], MailResult]) -> tuple[threading.Thread, list[MailResult]]:
        box: list[MailResult] = []
        thread = threading.Thread(target=lambda: box.append(send()), daemon=True, name="preciguard-mail")
        thread.start()
        return thread, box

    def _notify(self, state: dict[str, Any], event: str | None, graph_error: str,
                trace_info: dict[str, Any]) -> list[MailResult]:
        """측정이 끝난 뒤 메일: 판독 결과(경고 발생 때), 경고 해제, 시스템 오류(새 종류만)."""
        results: list[MailResult] = []
        if event == EVENT_ALERT:
            results.append(self.notifier.alert_result(state))
        elif event == EVENT_RELEASE:
            results.append(self.notifier.released(state))
        errors = classify_errors(state, graph_error)
        notified = set(self.status["notified_errors"])
        new = [e for e in errors if e.key not in notified]
        if new:
            result = self.notifier.system_errors(new, state, trace_info.get("trace_id"), trace_info.get("trace_url"))
            results.append(result)
            if result.ok:  # 실패하면 다음 측정에서 다시 보낸다
                notified |= {e.key for e in new}
        # 이번 측정에 없는 오류는 '보냄' 표시를 지운다 → 나중에 다시 나면 다시 알린다 (복구 메일은 없음)
        self.status["notified_errors"] = sorted(notified & {e.key for e in errors})
        return results

    # -- 측정 1회 ------------------------------------------------------------------

    def _run_graph(self, now: datetime, trace_info: dict[str, Any], started: list) -> dict[str, Any]:
        """그래프를 stream으로 실행한다. 경고가 나는 순간 '경고 발생' 메일을 별도 스레드로 보낸다.

        started에 (스레드, 결과) 를 넣는다. 그래프가 중간에 예외로 끝나도 보낸 메일은 기록에 남는다.
        """
        state: dict[str, Any] = initial_weather_state(now)
        for mode, chunk in stream_traced(self.app, state, metadata={"feature": "auto-monitor"},
                                         trace_info=trace_info):
            if mode != "values":
                continue
            if self.notifier and not started and chunk.get("alert") and not self.prev_alert:
                started.append(self._send_in_background(lambda s=dict(chunk): self.notifier.alert_started(s)))
            state = chunk
        return state

    def run_once(self, now: datetime | None = None) -> dict[str, Any]:
        """측정 1회: 그래프 실행 → 기록 추가 → 메일 → 상태 갱신. 기록(dict)을 돌려준다."""
        now = now or self.clock()
        self._set_status(state="measuring")
        t0 = time.perf_counter()
        trace_info: dict[str, Any] = {}
        started: list = []
        graph_error = ""
        try:
            state = self._run_graph(now, trace_info, started)
        except Exception as exc:  # 노드 밖 오류. 메시지에 비밀 값이 섞일 수 있어 종류만 남긴다
            graph_error = f"graph: {type(exc).__name__}"
            state = {"checked_at": now, "error": graph_error,
                     "next_check_at": now + self.error_retry, "route": []}
        record = self._record(state, now, time.perf_counter() - t0)
        if not parse_time(record.get("next_check_at")):
            record["next_check_at"] = _jsonable(now + self.error_retry)
        if trace_info.get("trace_id"):
            record["trace_id"] = trace_info["trace_id"]
            record["trace_url"] = trace_info.get("trace_url")
        if self.notifier:
            mails: list[MailResult] = []
            for thread, box in started:
                thread.join(self.mail_wait_sec)
                mails += box or [MailResult("alert_started", False, "timeout")]
            mails += self._notify(state, record["event"], graph_error, trace_info)
            record["mail"] = [m.as_record() for m in mails]

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        # 관측 오류 측정은 날씨를 모르므로 직전 경고 상태를 그대로 둔다
        # (경고 → 오류 → 정상이면 정상 측정에서 '경고 해제'를 알린다)
        if state.get("alert") or not state.get("error"):
            self.prev_alert = bool(state.get("alert"))
        self._set_status(
            state="waiting",
            last_checked_at=record["checked_at"],
            last_observed_at=record.get("observed_at"),
            last_level=record.get("level"),
            last_alert=self.prev_alert,
            last_event=record["event"],
            last_error=record.get("error"),
            next_check_at=record["next_check_at"],
        )
        if self.on_record:
            self.on_record(record)
        return record

    # -- 반복 ----------------------------------------------------------------------

    def run_forever(self, *, stop: Callable[[], bool] = lambda: False, max_runs: int | None = None) -> int:
        """시작하자마자 한 번 측정하고, 이후 next_check_at마다 측정한다. 측정 횟수를 돌려준다."""
        runs = 0
        next_at: datetime | None = None
        try:
            while not stop():
                now = self.clock()
                if next_at is None or now >= next_at:
                    record = self.run_once(now)
                    runs += 1
                    next_at = parse_time(record["next_check_at"])
                    if max_runs is not None and runs >= max_runs:
                        break
                    continue
                wait = (next_at - now).total_seconds()
                self.sleep(min(self.heartbeat, wait))
                self._set_status(state="waiting")  # heartbeat
        finally:
            self._set_status(state="stopped")
        return runs
