"""설정: 루트 .env 로드, 환경 변수와 기본 설정값, 경로."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, time
from pathlib import Path

from dotenv import load_dotenv

# betty_workspace 폴더 (이 파일: betty_workspace/preciguard/config.py)
WORKSPACE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = WORKSPACE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
CHROMA_DIR = WORKSPACE_DIR / "chroma_db"
RESULTS_DIR = WORKSPACE_DIR / "results"
# 자동 감시 (scripts/weather_monitor.py)
MONITOR_LOG_PATH = RESULTS_DIR / "weather_log.jsonl"
MONITOR_STATUS_PATH = RESULTS_DIR / "weather_monitor_status.json"
MONITOR_SCENE_DIR = RESULTS_DIR / "scenes"

# 검색 문서: 실제 사례(kind=case, 상황·대응) + 규정·지침(kind=rule, 내용·적용 범위)을 한 파일·한 컬렉션에 둔다.
# 색인: scripts/build_case_index.py (로컬 임베딩 모델 LOCAL_EMBED_MODEL)
KNOWLEDGE_PATH = DATA_DIR / "cases" / "knowledge.jsonl"
KNOWLEDGE_COLLECTION = "flood_knowledge"
KIND_CASE = "case"
KIND_RULE = "rule"

# 근거로 채택할 최소 유사도 (사례·규정 공통). 이보다 낮은 문서는 버리고, 하나도 남지 않으면 출처 없이 생성한다.
# 2026-12-31 측정(로컬 ko-sbert): 지하차도 상황 문장 0.573~0.770, 무관한 문장 최고 0.517 → 0.55
# .env의 RAG_MIN_SIMILARITY로 바꿀 수 있다
DEFAULT_MIN_SIMILARITY = 0.55

REQUIRED_ENV_VARS = (
    "FURIOSA_RNGD_API",
    "RNGD_BASE_URL",
    "RNGD_CHAT_MODEL",
    # 임베딩은 로컬 모델로 바꿔 RNGD 임베딩 값은 필수가 아니다 (clients.EmbeddingClient는 주석 처리)
    # "RNGD_EMBED_BASE_URL",
    # "RNGD_EMBED_MODEL",
)

# 로컬 임베딩 모델 (sentence-transformers). LOCAL_EMBED_MODEL에 허깅페이스 이름이나 내려받은 폴더 경로를 쓴다.
# 기본: jhgan/ko-sbert-multitask (klue/bert-base를 KorNLI·KorSTS로 학습, 768차원, 최대 128토큰)
# 모델을 바꾸면 사례 색인을 다시 만든다: uv run python -m scripts.build_case_index --reset
DEFAULT_EMBED_MODEL = "jhgan/ko-sbert-multitask"

# 선택 환경 변수 → Settings 필드 (노드별 채팅 모델, 비우면 RNGD_CHAT_MODEL)
NODE_MODEL_ENV_VARS = {
    "RNGD_DEPTH_MODEL": "depth_model",
    "RNGD_SCENE_MODEL": "scene_model",
    "RNGD_GENERATE_MODEL": "generate_model",
}


def find_dotenv_upward(start: Path = WORKSPACE_DIR) -> Path | None:
    """start부터 상위 폴더로 올라가며 처음 만나는 .env 경로를 돌려준다."""
    for folder in (start, *start.parents):
        candidate = folder / ".env"
        if candidate.is_file():
            return candidate
    return None


class MissingEnvError(RuntimeError):
    """필수 환경 변수가 없을 때. 메시지에는 변수 이름만 담는다."""


@dataclass(frozen=True)
class Settings:
    # 환경 변수 (repr에서 숨김)
    api_key: str = field(repr=False)
    chat_base_url: str = field(repr=False)
    chat_model: str
    embed_model: str = DEFAULT_EMBED_MODEL  # 로컬 임베딩 모델 (LOCAL_EMBED_MODEL)
    embed_base_url: str = field(default="", repr=False)  # RNGD 임베딩 endpoint (지금은 안 씀, 주석 처리한 API 클라이언트용)

    # 노드별 채팅 모델 (같은 RNGD endpoint). 비우면 chat_model을 쓴다 (__post_init__에서 채움)
    depth_model: str = ""  # estimate_depth·watch_video (사진·영상 깊이 판정은 같은 모델이어야 한다)
    scene_model: str = ""  # describe_scene
    generate_model: str = ""  # generate (추천 조치)

    # 문서 검색 (retrieve → generate → finalize, 유사도로 거르지 않는다)
    top_k: int = 3  # 관리자에게 보여줄 비슷한 사례 수 (kind=case)
    rule_top_k: int = 2  # 함께 보여줄 관련 규정·지침 수 (kind=rule)
    min_similarity: float = DEFAULT_MIN_SIMILARITY  # 이 미만은 근거로 쓰지 않는다 (RAG_MIN_SIMILARITY)

    # LLM 호출
    generate_max_tokens: int = 2048
    # generate 노드 reasoning. 끔이 기본: 켜면 사례 3건 비교에 reasoning이 max_tokens를 다 써서
    # 답변이 비는 일이 있었다 (2026-12-31 재현: reasoning 2048/2048토큰, 답변 0자, 32초 / 끄면 220토큰, 3.6초)
    generate_reasoning: bool = False
    aux_max_tokens: int = 256
    request_timeout: float = 60.0

    def __post_init__(self) -> None:
        for name in NODE_MODEL_ENV_VARS.values():
            if not getattr(self, name):
                object.__setattr__(self, name, self.chat_model)


def load_settings(*, use_dotenv: bool = True, **overrides) -> Settings:
    """환경 변수에서 Settings를 만든다.

    use_dotenv=True면 상위 폴더의 .env를 먼저 불러온다(이미 있는 환경 변수는 덮어쓰지 않음).
    overrides로 기본 설정값(top_k 등)을 바꿀 수 있다.
    """
    if use_dotenv:
        dotenv_path = find_dotenv_upward()
        if dotenv_path is not None:
            load_dotenv(dotenv_path, override=False)

    missing = [name for name in REQUIRED_ENV_VARS if not os.environ.get(name)]
    if missing:
        raise MissingEnvError(
            "필수 환경 변수가 없습니다: " + ", ".join(missing) + " (루트 .env.example 참고)"
        )

    node_models = {field_name: os.environ.get(env_name, "").strip()
                   for env_name, field_name in NODE_MODEL_ENV_VARS.items()}
    min_sim_text = os.environ.get("RAG_MIN_SIMILARITY", "").strip()
    if min_sim_text:
        try:
            node_models["min_similarity"] = float(min_sim_text)
        except ValueError:
            raise MissingEnvError("RAG_MIN_SIMILARITY는 숫자여야 합니다 (예: 0.55)") from None
    return Settings(
        api_key=os.environ["FURIOSA_RNGD_API"],
        chat_base_url=os.environ["RNGD_BASE_URL"],
        embed_base_url=os.environ.get("RNGD_EMBED_BASE_URL", ""),
        chat_model=os.environ["RNGD_CHAT_MODEL"],
        # embed_model=os.environ["RNGD_EMBED_MODEL"],  # RNGD API 임베딩 (주석 처리)
        embed_model=os.environ.get("LOCAL_EMBED_MODEL", "").strip() or DEFAULT_EMBED_MODEL,
        **{**node_models, **overrides},
    )


# ---------------------------------------------------------------------------
# 날씨 감시 (기상청 초단기실황)
# ---------------------------------------------------------------------------

KMA_ULTRA_SRT_NCST_URL = (
    "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getUltraSrtNcst"
)

# 가천대학교 글로벌캠퍼스(성남시 수정구, 위도 37.4505 경도 127.1270)의 기상청 격자 좌표
DEFAULT_WEATHER_NX = 62
DEFAULT_WEATHER_NY = 124
DEFAULT_CHECK_TIMES = "00:10,06:10,12:10,18:10"

# 경고 뒤 감시할 영상 (파일 경로 또는 rtsp:// 같은 스트림 주소)
VIDEO_DIR = DATA_DIR / "test_video"
DEFAULT_VIDEO_SOURCE = str(VIDEO_DIR / "test_2.mp4")


def resolve_video_source(source: str) -> str:
    """스트림 주소(scheme://)는 그대로, 상대 경로는 betty_workspace 기준 절대 경로로."""
    if "://" in source:
        return source
    path = Path(source)
    return str(path if path.is_absolute() else WORKSPACE_DIR / path)


def parse_check_times(text: str) -> tuple[time, ...]:
    """'00:10,06:10' 형식을 정렬된 time 목록으로 바꾼다."""
    out: set[time] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.add(datetime.strptime(part, "%H:%M").time())
        except ValueError:
            raise ValueError(
                f"WEATHER_CHECK_TIMES 형식 오류: {part!r} (예: 00:10,06:10,12:10,18:10)"
            ) from None
    if not out:
        raise ValueError("WEATHER_CHECK_TIMES가 비어 있습니다")
    return tuple(sorted(out))


@dataclass(frozen=True)
class WeatherSettings:
    api_key: str = field(repr=False)  # 공공데이터포털 디코딩(Decoding) 인증키
    nx: int = DEFAULT_WEATHER_NX
    ny: int = DEFAULT_WEATHER_NY
    check_times: tuple[time, ...] = parse_check_times(DEFAULT_CHECK_TIMES)  # 정시 측정 시각
    snow_ratio: float = 1.0  # 눈일 때 RN1(mm) × snow_ratio = 적설(cm)
    data_minute: int = 10  # 초단기실황 정시 자료가 제공되는 분 (가이드: 정시 10분 이후)
    alert_recheck_minutes: int = 60  # 경고 뒤 다음 측정
    error_retry_minutes: int = 30  # API 오류 시 재시도
    image_dir: Path = IMAGES_DIR  # 사진 폴더 (아래에 폭우/, 폭설/)
    request_timeout: float = 10.0
    base_url: str = KMA_ULTRA_SRT_NCST_URL
    # 경고 뒤 영상 감시
    video_source: str = DEFAULT_VIDEO_SOURCE
    video_interval_sec: float = 0.5  # 몇 초마다 프레임 1장을 NPU로 보낼지
    video_max_in_flight: int = 4  # NPU에 동시에 보낼 최대 요청 수 (실측: 동시 4개 → 초당 약 3.2장)
    video_smooth_sec: float = 5.0  # 최근 몇 초의 추정치로 중앙값을 낼지
    video_alert_sec: float = 3.0  # 4cm 이상이 몇 초 이어지면 영상 경고로 볼지
    video_max_width: int = 768  # NPU로 보내기 전 프레임 가로 크기 (384px는 깊은 침수를 놓침)
    video_max_sec: float = 600.0  # watch_video 최대 감시 시간 (이 안에 침수가 확인되지 않으면 종료)
    scene_max_tokens: int = 700  # describe_scene 상황 설명 최대 토큰


def load_weather_settings(*, use_dotenv: bool = True, **overrides) -> WeatherSettings:
    """환경 변수에서 WeatherSettings를 만든다. RAG 필수 변수와는 따로 검사한다."""
    if use_dotenv:
        dotenv_path = find_dotenv_upward()
        if dotenv_path is not None:
            load_dotenv(dotenv_path, override=False)

    if not os.environ.get("KMA_API_KEY"):
        raise MissingEnvError("필수 환경 변수가 없습니다: KMA_API_KEY (루트 .env.example 참고)")

    values: dict = {"api_key": os.environ["KMA_API_KEY"]}
    if os.environ.get("WEATHER_NX"):
        values["nx"] = int(os.environ["WEATHER_NX"])
    if os.environ.get("WEATHER_NY"):
        values["ny"] = int(os.environ["WEATHER_NY"])
    if os.environ.get("WEATHER_CHECK_TIMES"):
        values["check_times"] = parse_check_times(os.environ["WEATHER_CHECK_TIMES"])
    if os.environ.get("WEATHER_SNOW_RATIO"):
        values["snow_ratio"] = float(os.environ["WEATHER_SNOW_RATIO"])
    if os.environ.get("WEATHER_IMAGE_DIR"):
        values["image_dir"] = Path(os.environ["WEATHER_IMAGE_DIR"])
    if os.environ.get("KMA_NCST_URL"):
        values["base_url"] = os.environ["KMA_NCST_URL"]
    if os.environ.get("WEATHER_VIDEO_SOURCE"):
        values["video_source"] = resolve_video_source(os.environ["WEATHER_VIDEO_SOURCE"])
    if os.environ.get("WEATHER_VIDEO_INTERVAL_SEC"):
        values["video_interval_sec"] = float(os.environ["WEATHER_VIDEO_INTERVAL_SEC"])
    if os.environ.get("WEATHER_VIDEO_MAX_IN_FLIGHT"):
        values["video_max_in_flight"] = int(os.environ["WEATHER_VIDEO_MAX_IN_FLIGHT"])
    if os.environ.get("WEATHER_VIDEO_MAX_SEC"):
        values["video_max_sec"] = float(os.environ["WEATHER_VIDEO_MAX_SEC"])
    values.update(overrides)
    return WeatherSettings(**values)
