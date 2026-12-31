"""Langfuse 트레이싱 (선택). 루트 .env에 LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY가 있을 때만 켠다.

키가 없거나 LANGFUSE_TRACING_ENABLED=false면 모든 함수가 아무것도 하지 않는다 (테스트는 conftest가 끈다).

trace 구조 (측정 1회 = trace 1개):
    weather-check (span, 루트: 입력=관측값, 출력=판정·영상·추천 조치 요약)
    ├── get_weather (tool)          ├── assess_rain (span)
    ├── estimate_depth (span) ─ estimate-photo-depth (generation)
    ├── watch_video (span) ─ judge-video-frame (generation) × 프레임 수
    ├── describe_scene (span) ─ describe-scene (generation, 침수 확인 화면 1장 포함)
    ├── retrieve (retriever) ─ embed-case-query (embedding)
    └── generate (span) ─ generate-recommendation (generation)

- 노드 span은 nodes.node 데코레이터가, generation은 clients.ChatClient가, embedding은 clients.LocalEmbeddingClient가 만든다.
- 이미지는 describe-scene 한 장만 보낸다 (사용자 결정 2026-12-31). 나머지 호출은 이미지 자리를 글자로 바꾼다.
- 노드 입력·출력은 State 전체가 아니라 요약이다. bytes(이미지)는 크기만, 긴 목록은 개수와 마지막 몇 개만 남긴다.
- RNGD·기상청 키와 endpoint 주소는 내보내기 직전에 가린다 (mask_otel_spans). 사용자 폴더 경로(계정 이름 포함)는 ~로 바꾼다.
- 스레드 풀로 넘기는 작업은 in_context()로 감싸야 같은 trace에 붙는다 (watch_video 프레임 판정).
"""

from __future__ import annotations

import contextvars
import dataclasses
import json
import os
from contextlib import contextmanager
from datetime import date, datetime, time
from typing import Any, Callable, Iterator, Mapping
from urllib.parse import urlparse

from dotenv import load_dotenv

from .config import find_dotenv_upward

IMAGE_OMITTED = "[이미지 생략: trace에는 침수 확인 화면만 보냄]"
MAX_TEXT = 4000  # 노드 입력·출력 문자열 최대 길이
MAX_LIST = 5  # 노드 입력·출력 목록은 마지막 몇 개만
DROP_KEYS = ("route", "timings", "llm_calls")  # 그래프 기록용 (trace 구조와 겹침)
DIGEST_KEYS = (  # 노드 입력: State 전체 대신 판정에 쓰는 값만
    "checked_at", "observed_at", "precip_type", "rn1_mm", "snow_cm",
    "depth_cm", "judged_by", "alert", "video_status", "video_depth_cm", "video_rate_cm_per_min",
)
SECRET_ENV_VARS = ("FURIOSA_RNGD_API", "RNGD_BASE_URL", "RNGD_EMBED_BASE_URL", "KMA_API_KEY", "KMA_NCST_URL")
MASK = "***"

_client: Any = None
_checked = False


# ---------------------------------------------------------------------------
# 켜기·끄기
# ---------------------------------------------------------------------------


def _load_env() -> None:
    path = find_dotenv_upward()
    if path is not None:
        load_dotenv(path, override=False)  # 이미 있는 환경 변수(테스트의 끔 설정 등)는 그대로


def enabled() -> bool:
    """키가 있고 끄지 않았으면 True."""
    _load_env()
    if os.environ.get("LANGFUSE_TRACING_ENABLED", "true").strip().lower() in ("false", "0", "no"):
        return False
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def get_client() -> Any:
    """Langfuse 클라이언트 (한 번만 만든다). 꺼져 있으면 None."""
    global _client, _checked
    if _checked:
        return _client
    _checked = True
    if not enabled():
        return None
    from langfuse import Langfuse

    _client = Langfuse(
        environment=os.environ.get("LANGFUSE_TRACING_ENVIRONMENT") or "development",
        mask_otel_spans=mask_otel_spans,
    )
    return _client


def reset_for_tests() -> None:
    global _client, _checked
    _client, _checked = None, False


def flush() -> None:
    """짧게 실행되는 스크립트는 끝나기 전에 부른다 (쌓인 기록 전송)."""
    if _client is not None:
        _client.flush()


# ---------------------------------------------------------------------------
# 비밀 값 가리기
# ---------------------------------------------------------------------------


def secret_values(env: Mapping[str, str] | None = None) -> list[str]:
    """가릴 값: 키, endpoint 주소와 호스트. 긴 것부터 (짧은 값이 긴 값의 일부만 가리지 않게)."""
    env = os.environ if env is None else env
    values: set[str] = set()
    for name in SECRET_ENV_VARS:
        value = (env.get(name) or "").strip()
        if len(value) < 6:  # 너무 짧은 값은 일반 글자를 망가뜨릴 수 있어 가리지 않음
            continue
        values.add(value)
        host = urlparse(value).netloc
        if host:
            values.add(host)
    return sorted(values, key=len, reverse=True)


def home_replacements(home: str | None = None) -> list[tuple[str, str]]:
    """사용자 폴더 경로 → ~. span 속성은 JSON 문자열이라 역슬래시가 두 번 쓰인 형태도 바꾼다."""
    home = home if home is not None else os.path.expanduser("~")
    if len(home) < 4 or home in ("~", "/"):
        return []
    escaped = json.dumps(home)[1:-1]
    pairs = {(escaped, "~"), (home, "~"), (home.replace("\\", "/"), "~")}
    return sorted(pairs, key=lambda p: len(p[0]), reverse=True)


def mask_text(text: str, secrets: list[str], replacements: list[tuple[str, str]] = ()) -> str:
    for secret in secrets:
        if secret in text:
            text = text.replace(secret, MASK)
    for old, new in replacements:
        if old in text:
            text = text.replace(old, new)
    return text


def mask_otel_spans(*, params: Any) -> Any:
    """내보내기 직전 span 속성의 문자열에서 비밀 값을 가린다 (Langfuse 권장 masking 훅)."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    secrets = secret_values()
    replacements = home_replacements()
    if not secrets and not replacements:
        return None
    patches = {}
    for identifier, span in params.spans.items():
        changed = {}
        for key, value in span.attributes.items():
            if isinstance(value, str):
                masked = mask_text(value, secrets, replacements)
                if masked != value:
                    changed[key] = masked
        if changed:
            patches[identifier] = OtelSpanPatch(set_attributes=changed)
    return MaskOtelSpansResult(span_patches=patches) if patches else None


# ---------------------------------------------------------------------------
# 관측(observation) 만들기
# ---------------------------------------------------------------------------


class _NoOp:
    """트레이싱이 꺼져 있을 때 쓰는 빈 관측."""

    def update(self, **kwargs: Any) -> "_NoOp":
        return self


NOOP = _NoOp()


@contextmanager
def observe(name: str, *, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
    """현재 관측의 자식 관측을 만든다. 꺼져 있으면 빈 관측. 예외는 ERROR로 남기고 다시 던진다."""
    client = get_client()
    if client is None:
        yield NOOP
        return
    with client.start_as_current_observation(name=name, as_type=as_type, **kwargs) as obs:
        try:
            yield obs
        except Exception as exc:
            obs.update(level="ERROR", status_message=type(exc).__name__)
            raise


def update_current(**kwargs: Any) -> None:
    """지금 열려 있는 관측(노드 span 등)의 입력·출력·metadata를 바꾼다."""
    client = get_client()
    if client is not None:
        client.update_current_span(**kwargs)


@contextmanager
def trace_run(name: str, *, metadata: Mapping[str, Any] | None = None,
              tags: list[str] | None = None, input: Any = None) -> Iterator[Any]:
    """trace 하나(루트 span). 안에서 만든 관측과 trace 이름·metadata·tag가 모두 이어진다."""
    client = get_client()
    if client is None:
        yield NOOP
        return
    from langfuse import propagate_attributes

    with client.start_as_current_observation(name=name, as_type="span", input=input) as root:
        with propagate_attributes(trace_name=name, metadata=dict(metadata or {}), tags=tags):
            try:
                yield root
            except BaseException as exc:  # 정지(GeneratorExit)도 남긴다
                root.update(level="WARNING" if isinstance(exc, GeneratorExit) else "ERROR",
                            status_message=type(exc).__name__)
                raise


def trace_link(observation: Any) -> tuple[str | None, str | None]:
    """관측이 속한 trace의 (id, Langfuse 화면 링크). 꺼져 있으면 (None, None). 링크를 못 만들면 id만."""
    trace_id = getattr(observation, "trace_id", None)
    if not trace_id or _client is None:
        return None, None
    try:
        return trace_id, _client.get_trace_url(trace_id=trace_id)
    except Exception:  # 링크용 프로젝트 조회 실패: 알림은 id만으로 보낸다
        return trace_id, None


def in_context(fn: Callable[..., Any]) -> Callable[..., Any]:
    """지금 문맥(현재 trace·관측)을 복사해 fn을 실행하는 함수. 스레드 풀에 넘길 때 쓴다.

    문맥 하나는 동시에 두 곳에서 쓸 수 없어서, 부를 때마다 복사본을 하나 더 만들어 실행한다.
    """
    ctx = contextvars.copy_context()
    return lambda *args, **kwargs: ctx.copy().run(fn, *args, **kwargs)


# ---------------------------------------------------------------------------
# trace에 넣을 값 다듬기
# ---------------------------------------------------------------------------


def sanitize(value: Any, depth: int = 0) -> Any:
    """trace용 값: bytes는 크기만, 날짜는 문자열, dataclass는 dict, 긴 문자열·목록은 줄인다."""
    if depth > 6:
        return str(value)[:200]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= MAX_TEXT else value[:MAX_TEXT] + f"… ({len(value)}자)"
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} bytes>"
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return sanitize({f.name: getattr(value, f.name) for f in dataclasses.fields(value)}, depth + 1)
    if hasattr(value, "shape") and hasattr(value, "dtype"):  # numpy 배열 (영상 프레임)
        return f"<array {tuple(value.shape)}>"
    if isinstance(value, Mapping):
        return {str(k): sanitize(v, depth + 1) for k, v in value.items() if k not in DROP_KEYS}
    if isinstance(value, (list, tuple)):
        items = list(value)
        if len(items) <= MAX_LIST:
            return [sanitize(v, depth + 1) for v in items]
        return {"count": len(items), f"last_{MAX_LIST}": [sanitize(v, depth + 1) for v in items[-MAX_LIST:]]}
    return str(value)[:200]


def state_digest(state: Mapping[str, Any]) -> dict[str, Any]:
    """노드 입력: State 중 판정에 쓰는 값만."""
    return {k: sanitize(state[k]) for k in DIGEST_KEYS if state.get(k) is not None}


def messages_for_trace(messages: list[dict[str, Any]], keep_images: bool = False) -> list[dict[str, Any]]:
    """generation 입력: OpenAI 메시지 형식 그대로. keep_images가 아니면 이미지 자리를 글자로 바꾼다."""
    if keep_images:
        return list(messages)
    out = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            content = [
                {"type": "text", "text": IMAGE_OMITTED} if part.get("type") == "image_url" else part
                for part in content
            ]
            message = {**message, "content": content}
        out.append(message)
    return out
