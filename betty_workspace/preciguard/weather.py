"""기상청 초단기실황 클라이언트와 날씨 판정 규칙.

- 판정 함수(rain_level, snow_level, next_check_at 등)는 순수 함수라 API 없이 테스트한다.
- 시각은 모두 한국 표준시(KST) naive datetime으로 다룬다.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any, Union

import requests

from .config import WeatherSettings

ALERT = "alert"

# (기준값 이상, 다음 측정까지 분 또는 ALERT) — 큰 기준부터
RAIN_STEPS: tuple[tuple[float, Union[int, str]], ...] = (
    (40.0, ALERT),
    (30.0, 60),
    (20.0, 120),
    (10.0, 180),
)
SNOW_STEPS: tuple[tuple[float, Union[int, str]], ...] = (
    (4.0, ALERT),
    (3.0, 60),
    (2.0, 120),
    (1.0, 180),
)

# 사진 추정 깊이(cm) 기준 — 비·눈·진눈깨비 공통
DEPTH_STEPS: tuple[tuple[float, Union[int, str]], ...] = (
    (4.0, ALERT),
    (3.0, 60),
    (2.0, 120),
    (1.0, 180),
)

# 이 강수량(mm, RN1) 이상이면 강수 형태와 상관없이 사진 없이 바로 경고 (기상청 판정)
KMA_ALERT_MM = 40.0

# 판정 결과: 간격(분), ALERT, 또는 None(정시 측정)
Level = Union[int, str, None]

# 초단기실황 강수형태(PTY) 코드
PTY_RAIN = {1, 5}  # 비, 빗방울
PTY_SNOW = {3, 7}  # 눈, 눈날림
PTY_MIXED = {2, 6}  # 비/눈, 빗방울눈날림

KMA_NO_DATA = "03"
MISSING_ABS = 900.0  # 기상청 결측값: +900 이상 또는 -900 이하


# ---------------------------------------------------------------------------
# 판정
# ---------------------------------------------------------------------------


def level_from_steps(value: float, steps: tuple[tuple[float, Union[int, str]], ...]) -> Level:
    for threshold, level in steps:
        if value >= threshold:
            return level
    return None


def rain_level(rn1_mm: float) -> Level:
    return level_from_steps(rn1_mm, RAIN_STEPS)


def snow_level(snow_cm: float) -> Level:
    return level_from_steps(snow_cm, SNOW_STEPS)


def depth_level(depth_cm: float) -> Level:
    return level_from_steps(depth_cm, DEPTH_STEPS)


def kma_table_level(ptype: str, rn1_mm: float, snow_cm: float) -> Level:
    """기상청 기준표 판정 (사진 판정이 실패했을 때 대신 쓴다)."""
    if ptype == "rain":
        return rain_level(rn1_mm)
    if ptype == "snow":
        return snow_level(snow_cm)
    if ptype == "mixed":
        return shorter_level(rain_level(rn1_mm), snow_level(snow_cm))
    return None


def shorter_level(a: Level, b: Level) -> Level:
    """두 판정 중 더 위험한(측정 간격이 짧은) 쪽."""
    if ALERT in (a, b):
        return ALERT
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)  # type: ignore[type-var]


def level_label(level: Level) -> str:
    if level == ALERT:
        return ALERT
    if level is None:
        return "normal"
    return f"{level}m"


def precip_type(pty: int) -> str:
    if pty in PTY_RAIN:
        return "rain"
    if pty in PTY_SNOW:
        return "snow"
    if pty in PTY_MIXED:
        return "mixed"
    return "none"


def describe_observation(ptype: str, rn1_mm: float, snow_cm: float) -> str:
    """관측 요약 문장 (현재 상황 설명·측정값 검색 문장에 쓴다, situation.py)."""
    if ptype == "rain":
        return f"집중호우, 시간당 강수량 {rn1_mm:g}mm"
    if ptype == "snow":
        return f"폭설, 시간당 적설 약 {snow_cm:g}cm (강수량 {rn1_mm:g}mm 환산)"
    if ptype == "mixed":
        return f"진눈깨비, 시간당 강수량 {rn1_mm:g}mm (적설 환산 약 {snow_cm:g}cm)"
    return "강수 없음"


# ---------------------------------------------------------------------------
# 측정 시각
# ---------------------------------------------------------------------------


def next_slot(now: datetime, check_times: tuple[time, ...]) -> datetime:
    """now 이후(같은 시각 제외) 가장 가까운 정시 측정 시각."""
    for day in (0, 1):
        date = now.date() + timedelta(days=day)
        for t in check_times:
            candidate = datetime.combine(date, t)
            if candidate > now:
                return candidate
    raise ValueError("check_times가 비어 있습니다")


def align_to_data_minute(now: datetime, target: datetime, minute: int) -> datetime:
    """target이 속한 시각의 data_minute 분으로 맞춘다. 예: 14:25 → 14:10."""
    aligned = target.replace(minute=minute, second=0, microsecond=0)
    while aligned <= now:
        aligned += timedelta(hours=1)
    return aligned


def next_check_at(
    now: datetime, level: Level, settings: WeatherSettings, *, error: bool = False
) -> datetime:
    """다음 측정 시각.

    - 오류: now + error_retry_minutes
    - 정시(None): 다음 정시 측정 시각
    - 간격·경고: now + 간격을 매시 data_minute 분에 맞춘 시각과 다음 정시 중 더 이른 쪽
    """
    if error:
        return now + timedelta(minutes=settings.error_retry_minutes)
    slot = next_slot(now, settings.check_times)
    if level is None:
        return slot
    minutes = settings.alert_recheck_minutes if level == ALERT else int(level)
    aligned = align_to_data_minute(now, now + timedelta(minutes=minutes), settings.data_minute)
    return min(aligned, slot)


def upcoming_checks(
    first: datetime | None, level: Level, settings: WeatherSettings, n: int = 4, *, error: bool = False
) -> list[datetime]:
    """앞으로의 측정 시각 n개 (화면 표시용).

    첫 시각은 그래프가 정한 next_check_at, 그 뒤는 지금 판정(level·error)이 이어진다고 보고
    next_check_at을 반복 적용한 예상 시각이다. 실제 일정은 측정할 때마다 그 날씨로 다시 정해진다.
    """
    if first is None:
        return []
    times = [first]
    while len(times) < n:
        times.append(next_check_at(times[-1], level, settings, error=error))
    return times


def ncst_base(now: datetime, data_minute: int = 10) -> datetime:
    """요청할 초단기실황 기준 시각(정시). 아직 제공 전(정시+data_minute 전)이면 한 시간 전."""
    base = now.replace(minute=0, second=0, microsecond=0)
    if now.minute < data_minute:
        base -= timedelta(hours=1)
    return base


# ---------------------------------------------------------------------------
# 기상청 API
# ---------------------------------------------------------------------------


def parse_rn1(value: Any) -> float | None:
    """RN1 값을 mm 숫자로. 결측이거나 읽을 수 없으면 None."""
    if value is None:
        return None
    text = str(value).strip().replace("mm", "").strip()
    if not text:
        return None
    if "없음" in text:
        return 0.0
    if "미만" in text:  # "1mm 미만"
        return 0.5
    try:
        number = float(text)
    except ValueError:
        return None
    if abs(number) >= MISSING_ABS:
        return None
    return max(number, 0.0)


@dataclass(frozen=True)
class WeatherObservation:
    observed_at: datetime  # 자료 기준 시각 (정시)
    pty: int
    rn1_mm: float


class KmaApiError(RuntimeError):
    """기상청 API 오류 (응답 코드가 정상이 아니거나 형식이 다름)."""


class KmaNoDataError(KmaApiError):
    """요청한 기준 시각의 자료가 아직 없음 (resultCode 03)."""


class KmaClient:
    """초단기실황(getUltraSrtNcst) 조회. 키는 디코딩 키를 쓴다 (requests가 인코딩)."""

    def __init__(self, settings: WeatherSettings, session: Any = None) -> None:
        self.settings = settings
        self.session = session or requests.Session()

    def _request(self, base: datetime) -> list[dict[str, Any]]:
        params = {
            "serviceKey": self.settings.api_key,
            "pageNo": 1,
            "numOfRows": 100,
            "dataType": "JSON",
            "base_date": base.strftime("%Y%m%d"),
            "base_time": base.strftime("%H00"),
            "nx": self.settings.nx,
            "ny": self.settings.ny,
        }
        resp = self.session.get(
            self.settings.base_url, params=params, timeout=self.settings.request_timeout
        )
        resp.raise_for_status()
        try:
            data = resp.json()
        except ValueError:
            # 인증키 오류 등은 XML로 온다
            raise KmaApiError("JSON이 아닌 응답 (인증키 또는 요청 형식 확인)") from None
        try:
            header = data["response"]["header"]
        except (KeyError, TypeError):
            raise KmaApiError("응답에 header가 없음") from None
        code = str(header.get("resultCode"))
        if code == KMA_NO_DATA:
            raise KmaNoDataError(f"자료 없음: {params['base_date']} {params['base_time']}")
        if code != "00":
            raise KmaApiError(f"resultCode={code} {header.get('resultMsg', '')}".strip())
        try:
            items = data["response"]["body"]["items"]["item"]
        except (KeyError, TypeError):
            raise KmaApiError("응답에 items가 없음") from None
        return list(items)

    def fetch(self, now: datetime) -> WeatherObservation:
        """가장 최근 초단기실황. 자료가 아직 없으면 한 시간 전 자료로 다시 요청한다."""
        base = ncst_base(now, self.settings.data_minute)
        try:
            items = self._request(base)
        except KmaNoDataError:
            base -= timedelta(hours=1)
            items = self._request(base)

        values = {str(i.get("category")): i.get("obsrValue") for i in items}
        if "PTY" not in values:
            raise KmaApiError("응답에 PTY(강수형태)가 없음")
        try:
            pty = int(float(values["PTY"]))
        except (TypeError, ValueError):
            raise KmaApiError(f"PTY 값을 읽을 수 없음: {values['PTY']!r}") from None
        rn1 = parse_rn1(values.get("RN1"))
        if rn1 is None:
            if precip_type(pty) == "none":
                rn1 = 0.0
            else:
                raise KmaApiError("강수 중인데 RN1(강수량)이 결측")
        return WeatherObservation(observed_at=base, pty=pty, rn1_mm=rn1)


# ---------------------------------------------------------------------------
# 사진 깊이 추정
# ---------------------------------------------------------------------------

# 강수 형태별 사진 폴더 (진눈깨비는 폭우 사진)
IMAGE_FOLDER_BY_TYPE = {"rain": "폭우", "snow": "폭설", "mixed": "폭우"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

_CONFIDENCE_WORDS = {
    "높음": "높음", "high": "높음",
    "보통": "보통", "중간": "보통", "medium": "보통",
    "낮음": "낮음", "low": "낮음",
}
_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def pick_image(image_dir: Path, ptype: str, rng: random.Random | None = None) -> Path | None:
    """강수 형태에 맞는 폴더에서 사진 한 장을 무작위로 고른다. 없으면 None."""
    folder_name = IMAGE_FOLDER_BY_TYPE.get(ptype)
    if folder_name is None:
        return None
    folder = Path(image_dir) / folder_name
    if not folder.is_dir():
        return None
    files = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        return None
    return (rng or random).choice(files)


def parse_depth(text: str) -> dict[str, Any] | None:
    """깊이 추정 모델 출력(JSON)을 읽는다. 읽지 못하면 None.

    돌려주는 값: depth_cm(0 이상 float), confidence("높음"|"보통"|"낮음"), reason(str)
    """
    fenced = _JSON_FENCE.search(text or "")
    body = fenced.group(1) if fenced else (text or "")
    start, end = body.find("{"), body.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(body[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    raw = data.get("depth_cm")
    if isinstance(raw, str):
        raw = raw.strip().lower().replace("cm", "").strip()
    try:
        depth = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if depth != depth or depth < 0:  # NaN 또는 음수
        return None

    confidence = _CONFIDENCE_WORDS.get(str(data.get("confidence", "")).strip().lower(), "낮음")
    return {"depth_cm": depth, "confidence": confidence, "reason": str(data.get("reason", ""))}
