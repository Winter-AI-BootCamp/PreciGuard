"""RNGD endpoint 확인 스크립트 (채팅·스트리밍·reasoning 끄기·이미지 입력) + 로컬 임베딩 모델 확인.

실행: betty_workspace 폴더에서
    uv run python -m scripts.check_endpoint

확인 항목 (RNGD 실제 호출 4회 + 로컬 임베딩 1회):
  1. 채팅 일반 호출 + reasoning 필드 이름
  2. 채팅 스트리밍 + usage 수신 + 첫 토큰 시간
  3. reasoning 끄기 (chat_template_kwargs.enable_thinking=False)
  4. 임베딩 (로컬 모델, LOCAL_EMBED_MODEL) + 벡터 차원 + 유사도
  5. 이미지 입력

API 키와 endpoint URL은 출력하지 않는다.
"""

from __future__ import annotations

import math
import struct
import sys
import traceback
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlparse

from preciguard.clients import (
    REASONING_FIELDS,
    ChatClient,
    ChatResult,
    LocalEmbeddingClient,
    build_user_message,
)
from preciguard.config import Settings, load_settings

QUESTION = "대한민국의 수도는 어디인가요? 한 문장으로 답하세요."
CHECK_MAX_TOKENS = 1024


# ---------------------------------------------------------------------------
# 출력 도우미
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    name: str
    ok: bool = False
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class Redactor:
    """오류 메시지 등에서 키·URL·호스트를 가린다."""

    def __init__(self, settings: Settings) -> None:
        secrets = {settings.api_key, settings.chat_base_url, settings.embed_base_url}
        for url in (settings.chat_base_url, settings.embed_base_url):
            host = urlparse(url).netloc
            if host:
                secrets.add(host)
        # 긴 문자열부터 바꿔야 부분 문자열이 먼저 바뀌지 않는다
        self.secrets = sorted((s for s in secrets if s), key=len, reverse=True)

    def __call__(self, text: str) -> str:
        for secret in self.secrets:
            text = text.replace(secret, "***")
        return text


def preview(text: str, limit: int = 80) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


def fmt_seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}s"


def non_empty_fields(obj: Any) -> list[str]:
    """pydantic 응답 객체에서 값이 있는 필드 이름만 (서버가 붙인 추가 필드 포함)."""
    if obj is None:
        return []
    dump = obj.model_dump() if hasattr(obj, "model_dump") else vars(obj)
    return sorted(k for k, v in dump.items() if v not in (None, "", [], {}))


# ---------------------------------------------------------------------------
# 스트리밍 청크의 필드 이름을 기록하는 래퍼
# ---------------------------------------------------------------------------


class RecordingCompletions:
    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.delta_fields: set[str] = set()
        self.chunk_count = 0
        self.usage_received = False
        self.last_response: Any = None

    def create(self, **kwargs: Any) -> Any:
        response = self.inner.create(**kwargs)
        if not kwargs.get("stream"):
            self.last_response = response
            return response
        return self._tee(response)

    def _tee(self, stream: Any):
        for chunk in stream:
            self.chunk_count += 1
            if getattr(chunk, "usage", None) is not None:
                self.usage_received = True
            for choice in chunk.choices or []:
                self.delta_fields.update(non_empty_fields(choice.delta))
            yield chunk


class RecordingClient:
    def __init__(self, inner: Any) -> None:
        self.chat = type("Chat", (), {})()
        self.chat.completions = RecordingCompletions(inner.chat.completions)


# ---------------------------------------------------------------------------
# 테스트용 PNG (외부 라이브러리 없이 생성)
# ---------------------------------------------------------------------------


def make_solid_png(width: int = 64, height: int = 64, rgb=(220, 20, 20)) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ---------------------------------------------------------------------------
# 확인 항목
# ---------------------------------------------------------------------------


def result_details(r: ChatResult) -> dict[str, Any]:
    return {
        "답변 미리보기": preview(r.content) or "(비어 있음)",
        "reasoning 길이(글자)": len(r.reasoning),
        "finish_reason": r.finish_reason,
        "토큰(prompt/completion/reasoning)": f"{r.prompt_tokens}/{r.completion_tokens}/{r.reasoning_tokens}",
        "전체 시간": fmt_seconds(r.total_time),
    }


def check_chat_complete(
    chat: ChatClient, recorder: RecordingCompletions, baseline_holder: dict[str, ChatResult]
) -> CheckResult:
    res = CheckResult("1. 채팅 일반 호출 (reasoning 켬)")
    r = chat.complete(
        [build_user_message(QUESTION)], max_tokens=CHECK_MAX_TOKENS, reasoning=True
    )
    baseline_holder["r"] = r  # 3번에서 토큰 수 비교용
    message = recorder.last_response.choices[0].message
    fields = non_empty_fields(message)
    res.details = result_details(r)
    res.details["message 필드"] = ", ".join(fields)
    res.details["reasoning 필드"] = (
        ", ".join(f for f in REASONING_FIELDS if f in fields) or "없음 (태그 또는 미출력)"
    )
    res.ok = bool(r.content)
    return res


def check_chat_stream(chat: ChatClient, recorder: RecordingCompletions) -> CheckResult:
    res = CheckResult("2. 채팅 스트리밍 (reasoning 켬)")
    r = chat.stream(
        [build_user_message(QUESTION)], max_tokens=CHECK_MAX_TOKENS, reasoning=True
    )
    res.details = result_details(r)
    res.details.update(
        {
            "청크 수": recorder.chunk_count,
            "delta 필드": ", ".join(sorted(recorder.delta_fields)),
            "usage 수신": recorder.usage_received,
            "첫 토큰(reasoning)": fmt_seconds(r.ttft_reasoning),
            "첫 토큰(답변)": fmt_seconds(r.ttft_content),
            "초당 토큰 수": "-" if r.tokens_per_second is None else f"{r.tokens_per_second:.1f}",
        }
    )
    res.ok = bool(r.content) and recorder.chunk_count > 1
    return res


def check_thinking_off(chat: ChatClient, baseline: ChatResult | None) -> CheckResult:
    res = CheckResult("3. reasoning 끄기 (enable_thinking=False)")
    r = chat.complete(
        [build_user_message(QUESTION)], max_tokens=CHECK_MAX_TOKENS, reasoning=False
    )
    res.details = result_details(r)
    if baseline is not None:
        res.details["reasoning 켬일 때 completion 토큰"] = baseline.completion_tokens
    res.ok = bool(r.content) and not r.reasoning
    if r.content and r.reasoning:
        res.error = "요청은 성공했지만 reasoning이 여전히 출력됨 → 끄는 방법 재확인 필요"
    return res


def check_embedding(embed: LocalEmbeddingClient) -> CheckResult:
    res = CheckResult("4. 임베딩 (로컬 모델)")
    texts = [
        "하천 범람 우려가 있으면 지하차도를 즉시 통제한다.",
        "강물이 넘칠 위험이 있을 때 지하차도 진입을 막아야 한다.",
        "오늘 점심 메뉴는 김치찌개다.",
    ]
    vectors = embed.embed(texts)
    related = cosine(vectors[0], vectors[1])
    unrelated = cosine(vectors[0], vectors[2])
    res.details = {
        "벡터 개수": len(vectors),
        "벡터 차원": len(vectors[0]),
        "유사도(관련 문장)": f"{related:.4f}",
        "유사도(무관 문장)": f"{unrelated:.4f}",
    }
    res.ok = len(vectors) == 3 and related > unrelated
    if not res.ok:
        res.error = "관련 문장 유사도가 무관 문장보다 높지 않음"
    return res


def check_image(chat: ChatClient) -> CheckResult:
    res = CheckResult("5. 이미지 입력")
    message = build_user_message(
        "이 이미지의 주된 색은 무엇인가요? 색 이름 한 단어로만 답하세요.", make_solid_png()
    )
    r = chat.complete([message], max_tokens=CHECK_MAX_TOKENS, reasoning=False)
    res.details = result_details(r)
    answer = r.content.lower()
    res.ok = any(word in answer for word in ("빨", "적색", "red"))
    if r.content and not res.ok:
        res.error = "응답은 왔지만 빨간색을 맞히지 못함 (이미지가 전달되지 않았을 수 있음)"
    return res


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------


def run_check(fn: Callable[[], CheckResult], name: str, redact: Redactor) -> CheckResult:
    try:
        return fn()
    except Exception as exc:  # 한 항목이 실패해도 계속 진행
        tb = traceback.format_exception_only(type(exc), exc)[-1].strip()
        return CheckResult(name, ok=False, error=redact(tb))


def main() -> int:
    settings = load_settings()
    redact = Redactor(settings)

    print("RNGD endpoint 확인")
    print(f"  채팅 모델  : {settings.chat_model}")
    print(f"    깊이 판정: {settings.depth_model} / 상황 설명: {settings.scene_model} / 추천 생성: {settings.generate_model}")
    print(f"  임베딩 모델: {settings.embed_model} (로컬)")
    print("  (API 키와 URL은 출력하지 않습니다)\n")

    base_chat = ChatClient(settings)
    recording = RecordingClient(base_chat._client)
    chat = ChatClient(settings, client=recording)
    recorder = recording.chat.completions
    embed: LocalEmbeddingClient | None = None

    def check_local_embedding() -> CheckResult:
        nonlocal embed
        embed = embed or LocalEmbeddingClient(settings)  # 모델 여는 실패도 이 항목의 실패로 남긴다
        return check_embedding(embed)

    results: list[CheckResult] = []
    baseline_holder: dict[str, ChatResult] = {}

    checks: list[tuple[str, Callable[[], CheckResult]]] = [
        (
            "1. 채팅 일반 호출 (reasoning 켬)",
            lambda: check_chat_complete(chat, recorder, baseline_holder),
        ),
        ("2. 채팅 스트리밍 (reasoning 켬)", lambda: check_chat_stream(chat, recorder)),
        (
            "3. reasoning 끄기 (enable_thinking=False)",
            lambda: check_thinking_off(chat, baseline_holder.get("r")),
        ),
        ("4. 임베딩 (로컬 모델)", check_local_embedding),
        ("5. 이미지 입력", lambda: check_image(chat)),
    ]

    for name, fn in checks:
        print(f"▶ {name} ...", flush=True)
        res = run_check(fn, name, redact)
        results.append(res)
        for key, value in res.details.items():
            print(f"    {key}: {redact(str(value))}")
        if res.error:
            print(f"    오류/주의: {res.error}")
        print(f"    결과: {'✅ 통과' if res.ok else '❌ 실패'}\n")

    print("=" * 60)
    print("요약")
    for res in results:
        print(f"  {'✅' if res.ok else '❌'} {res.name}")
    print("측정 시간은 네트워크 시간이 포함된 값입니다.")
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
