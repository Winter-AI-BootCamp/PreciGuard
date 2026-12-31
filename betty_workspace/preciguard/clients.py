"""RNGD(OpenAI 호환) 채팅 클라이언트와 로컬 임베딩 클라이언트.

- ChatClient.complete(): 일반 호출 (사진·영상 깊이 추정, 상황 보고)
- ChatClient.stream():   스트리밍 호출 (추천 조치 생성) + 시간 측정
- LocalEmbeddingClient.embed(): 내려받은 로컬 모델(sentence-transformers)로 배치 임베딩
- EmbeddingClient: 예전 RNGD API 임베딩. 로컬 모델로 바꾸면서 주석 처리했다 (되돌릴 때 주석을 푼다)

reasoning(생각) 내용은 답변과 분리해서 돌려준다.

Langfuse 트레이싱이 켜져 있으면 호출마다 generation(채팅)·embedding(임베딩) 관측을 남긴다 (preciguard/tracing.py).
trace_name으로 호출 종류를 구분하고, 이미지는 trace_image=True인 호출만 보낸다.
"""

from __future__ import annotations

import base64
import mimetypes
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from openai import OpenAI

from . import tracing
from .config import Settings

# reasoning을 끌 때 요청에 붙이는 값. RNGD에서 동작 확인함 (작업 1.7, 2026-12-28).
THINKING_OFF_EXTRA_BODY: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}

# 스트리밍 delta / 일반 응답 message에서 reasoning을 찾을 필드 이름 (앞에서부터 확인)
# RNGD(EXAONE-4.5)는 `reasoning` 필드를 쓴다 (작업 1.7 확인). 다른 서버 호환을 위해 둘 다 둔다.
REASONING_FIELDS: tuple[str, ...] = ("reasoning_content", "reasoning")

# 답변 본문 안에 reasoning이 태그로 섞여 오는 경우 잘라낼 태그
THINK_TAGS: tuple[tuple[str, str], ...] = (("<think>", "</think>"), ("<thought>", "</thought>"))


# ---------------------------------------------------------------------------
# 결과 타입
# ---------------------------------------------------------------------------


@dataclass
class ChatResult:
    content: str
    reasoning: str = ""
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    # 시각 (perf_counter 기준 초). 일반 호출은 t_start, t_end만 채운다.
    t_start: float | None = None
    t_first_reasoning: float | None = None
    t_first_content: float | None = None
    t_last_token: float | None = None
    t_end: float | None = None
    model: str | None = None  # 호출에 쓴 모델 이름

    @property
    def total_time(self) -> float | None:
        if self.t_start is None or self.t_end is None:
            return None
        return self.t_end - self.t_start

    @property
    def ttft_reasoning(self) -> float | None:
        """호출 시작 → reasoning 첫 토큰."""
        if self.t_start is None or self.t_first_reasoning is None:
            return None
        return self.t_first_reasoning - self.t_start

    @property
    def ttft_content(self) -> float | None:
        """호출 시작 → 실제 답변 첫 토큰."""
        if self.t_start is None or self.t_first_content is None:
            return None
        return self.t_first_content - self.t_start

    @property
    def t_first_token(self) -> float | None:
        times = [t for t in (self.t_first_reasoning, self.t_first_content) if t is not None]
        return min(times) if times else None

    @property
    def tokens_per_second(self) -> float | None:
        """출력 토큰 수 ÷ (첫 토큰 ~ 마지막 토큰 시간). reasoning 토큰 포함."""
        first = self.t_first_token
        if not self.completion_tokens or first is None or self.t_last_token is None:
            return None
        span = self.t_last_token - first
        if span <= 0:
            return None
        return self.completion_tokens / span

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


# ---------------------------------------------------------------------------
# reasoning 분리 도우미
# ---------------------------------------------------------------------------


def split_think_tags(text: str) -> tuple[str, str]:
    """답변 문자열에서 <think>…</think> 부분을 떼어 (reasoning, content)로 돌려준다.

    - 여는 태그가 있으면: 태그 안 = reasoning, 나머지 = content (닫는 태그가 아직 없으면 끝까지 reasoning)
    - 여는 태그 없이 닫는 태그만 있으면: 닫는 태그 앞 = reasoning
    - 태그가 없으면: 전부 content
    """
    for open_tag, close_tag in THINK_TAGS:
        start = text.find(open_tag)
        if start != -1:
            body_start = start + len(open_tag)
            end = text.find(close_tag, body_start)
            if end == -1:
                return text[body_start:], text[:start]
            return text[body_start:end], text[:start] + text[end + len(close_tag) :]
        end = text.find(close_tag)
        if end != -1:
            return text[:end], text[end + len(close_tag) :]
    return "", text


def _is_partial_open_tag(text: str) -> bool:
    """스트리밍 중 '<thi'처럼 여는 태그가 덜 도착한 상태인지."""
    stripped = text.lstrip()
    if not stripped:
        return False
    return any(open_tag.startswith(stripped) for open_tag, _ in THINK_TAGS)


def _get_reasoning_field(obj: Any) -> str:
    for name in REASONING_FIELDS:
        value = getattr(obj, name, None)
        if isinstance(value, str) and value:
            return value
    return ""


def _usage_numbers(usage: Any) -> tuple[int | None, int | None, int | None]:
    if usage is None:
        return None, None, None
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", None) if details is not None else None
    return prompt, completion, reasoning


# ---------------------------------------------------------------------------
# 메시지 생성
# ---------------------------------------------------------------------------


def _guess_image_mime(data: bytes, filename: str | None = None) -> str:
    if filename:
        mime, _ = mimetypes.guess_type(filename)
        if mime and mime.startswith("image/"):
            return mime
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return "image/png"


def image_to_data_url(image: str | Path | bytes, filename: str | None = None) -> str:
    """이미지 파일 경로 또는 bytes를 base64 data URL로 바꾼다."""
    if isinstance(image, (str, Path)):
        path = Path(image)
        data = path.read_bytes()
        filename = filename or path.name
    else:
        data = image
    mime = _guess_image_mime(data, filename)
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def build_user_message(
    text: str, image: str | Path | bytes | None = None, filename: str | None = None
) -> dict[str, Any]:
    """OpenAI 형식 user 메시지. 이미지가 있으면 content를 목록 형식으로 만든다."""
    if image is None:
        return {"role": "user", "content": text}
    return {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": image_to_data_url(image, filename)}},
            {"type": "text", "text": text},
        ],
    }


# ---------------------------------------------------------------------------
# 트레이싱 기록 (generation)
# ---------------------------------------------------------------------------


def _usage_details(result: ChatResult) -> dict[str, int]:
    usage = {"input": result.prompt_tokens, "output": result.completion_tokens}
    return {k: v for k, v in usage.items() if isinstance(v, int)}


def _record_generation(generation: Any, result: ChatResult, completion_start: datetime | None = None) -> None:
    """답변·생각(reasoning)·토큰·끝난 이유를 generation에 남긴다. 출력은 OpenAI assistant 메시지 형식."""
    output: dict[str, Any] = {"role": "assistant", "content": result.content}
    if result.reasoning:
        output["reasoning"] = result.reasoning
    generation.update(
        output=output,
        usage_details=_usage_details(result),
        completion_start_time=completion_start,
        metadata={"finish_reason": result.finish_reason, "reasoning_tokens": result.reasoning_tokens},
        level="WARNING" if result.truncated or not result.content else None,
        status_message="max_tokens 도달로 잘림" if result.truncated else ("빈 답변" if not result.content else None),
    )


# ---------------------------------------------------------------------------
# 클라이언트
# ---------------------------------------------------------------------------


class ChatClient:
    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.settings = settings
        self.model = settings.chat_model
        self.clock = clock
        self.thinking_off_extra_body = THINKING_OFF_EXTRA_BODY
        self._client = client or OpenAI(
            base_url=settings.chat_base_url,
            api_key=settings.api_key,
            timeout=settings.request_timeout,
        )

    def _request_kwargs(
        self, messages: Sequence[dict], max_tokens: int, reasoning: bool, extra: dict, model: str
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "max_tokens": max_tokens,
            **extra,
        }
        if not reasoning:
            extra_body = dict(kwargs.get("extra_body") or {})
            extra_body.update(self.thinking_off_extra_body)
            kwargs["extra_body"] = extra_body
        return kwargs

    def _generation(self, name: str, messages: Sequence[dict], max_tokens: int, reasoning: bool,
                    trace_image: bool, model: str):
        return tracing.observe(
            name,
            as_type="generation",
            model=model,
            input=tracing.messages_for_trace(list(messages), keep_images=trace_image),
            model_parameters={"max_tokens": max_tokens, "reasoning": reasoning},
        )

    def complete(
        self,
        messages: Sequence[dict],
        *,
        max_tokens: int | None = None,
        reasoning: bool = False,
        trace_name: str = "chat-completion",
        trace_image: bool = False,
        model: str | None = None,
        **extra: Any,
    ) -> ChatResult:
        """일반 호출. 기본은 reasoning 끔, max_tokens=settings.aux_max_tokens.

        model을 주면 그 모델로 부른다 (노드별 모델, 같은 endpoint). 없으면 settings.chat_model.
        """
        max_tokens = max_tokens or self.settings.aux_max_tokens
        model = model or self.model
        with self._generation(trace_name, messages, max_tokens, reasoning, trace_image, model) as generation:
            result = self._complete(messages, max_tokens, reasoning, extra, model)
            _record_generation(generation, result)
        return result

    def _complete(self, messages: Sequence[dict], max_tokens: int, reasoning: bool, extra: dict,
                  model: str) -> ChatResult:
        kwargs = self._request_kwargs(messages, max_tokens, reasoning, extra, model)
        t_start = self.clock()
        response = self._client.chat.completions.create(**kwargs)
        t_end = self.clock()

        choice = response.choices[0]
        message = choice.message
        field_reasoning = _get_reasoning_field(message)
        tag_reasoning, content = split_think_tags(message.content or "")
        prompt, completion, reasoning_tokens = _usage_numbers(getattr(response, "usage", None))
        return ChatResult(
            content=content.strip(),
            reasoning=(field_reasoning + tag_reasoning).strip(),
            finish_reason=choice.finish_reason,
            prompt_tokens=prompt,
            completion_tokens=completion,
            reasoning_tokens=reasoning_tokens,
            t_start=t_start,
            t_end=t_end,
            model=model,
        )

    def stream(
        self,
        messages: Sequence[dict],
        *,
        max_tokens: int | None = None,
        reasoning: bool = True,
        trace_name: str = "chat-stream",
        trace_image: bool = False,
        model: str | None = None,
        **extra: Any,
    ) -> ChatResult:
        """스트리밍 호출. 기본은 reasoning 켬, max_tokens=settings.generate_max_tokens.

        model을 주면 그 모델로 부른다 (노드별 모델, 같은 endpoint). 없으면 settings.chat_model.
        """
        max_tokens = max_tokens or self.settings.generate_max_tokens
        model = model or self.model
        with self._generation(trace_name, messages, max_tokens, reasoning, trace_image, model) as generation:
            result = self._stream(messages, max_tokens, reasoning, extra, model)
            completion_start = None
            first = result.t_first_token
            if first is not None and result.t_end is not None:  # 시계(perf_counter) → 실제 시각
                completion_start = datetime.now(timezone.utc) - timedelta(seconds=result.t_end - first)
            _record_generation(generation, result, completion_start)
        return result

    def _stream(self, messages: Sequence[dict], max_tokens: int, reasoning: bool, extra: dict,
                model: str) -> ChatResult:
        kwargs = self._request_kwargs(messages, max_tokens, reasoning, extra, model)
        kwargs["stream"] = True
        kwargs["stream_options"] = {"include_usage": True}

        t_start = self.clock()
        chunks: Iterable[Any] = self._client.chat.completions.create(**kwargs)

        field_reasoning: list[str] = []
        raw_content: list[str] = []
        finish_reason: str | None = None
        usage = None
        t_first_reasoning = t_first_content = t_last_token = None

        for chunk in chunks:
            now = self.clock()
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            for choice in getattr(chunk, "choices", None) or []:
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
                delta = choice.delta
                if delta is None:
                    continue
                r_piece = _get_reasoning_field(delta)
                c_piece = getattr(delta, "content", None) or ""
                if r_piece:
                    field_reasoning.append(r_piece)
                if c_piece:
                    raw_content.append(c_piece)
                if not (r_piece or c_piece):
                    continue
                t_last_token = now

                tag_reasoning, content = split_think_tags("".join(raw_content))
                if t_first_reasoning is None and (field_reasoning or tag_reasoning):
                    t_first_reasoning = now
                if (
                    t_first_content is None
                    and content.strip()
                    and not _is_partial_open_tag(content)
                ):
                    t_first_content = now

        t_end = self.clock()
        tag_reasoning, content = split_think_tags("".join(raw_content))
        prompt, completion, reasoning_tokens = _usage_numbers(usage)
        return ChatResult(
            content=content.strip(),
            reasoning=("".join(field_reasoning) + tag_reasoning).strip(),
            finish_reason=finish_reason,
            prompt_tokens=prompt,
            completion_tokens=completion,
            reasoning_tokens=reasoning_tokens,
            t_start=t_start,
            t_first_reasoning=t_first_reasoning,
            t_first_content=t_first_content,
            t_last_token=t_last_token,
            t_end=t_end,
            model=model,
        )


class LocalEmbeddingClient:
    """내려받은 로컬 임베딩 모델 (sentence-transformers). 모델 이름·경로는 settings.embed_model (LOCAL_EMBED_MODEL).

    처음 한 번은 허깅페이스에서 내려받아 캐시(~/.cache/huggingface)에 두고, 그 뒤로는 캐시에서만 읽는다
    (인터넷 없이도 동작). 벡터는 길이 1로 정규화한다 (Chroma 코사인 거리와 같은 기준).
    encoder: 테스트용 가짜 모델 (encode(texts, batch_size=..., normalize_embeddings=...)만 있으면 된다).
    """

    def __init__(self, settings: Settings, encoder: Any | None = None, batch_size: int = 16) -> None:
        self.model = settings.embed_model
        self.batch_size = batch_size
        self._encoder = encoder if encoder is not None else load_local_encoder(self.model)

    def embed(self, texts: Sequence[str], *, trace_name: str = "embed-texts") -> list[list[float]]:
        """문장 목록을 임베딩하고, 입력 순서대로 벡터를 돌려준다."""
        texts = list(texts)
        if not texts:
            return []
        with tracing.observe(trace_name, as_type="embedding", model=self.model, input=texts) as observation:
            vectors = [list(map(float, v)) for v in self._encoder.encode(
                texts, batch_size=self.batch_size, normalize_embeddings=True)]
            if len(vectors) != len(texts):
                raise RuntimeError(f"임베딩 개수 불일치: 입력 {len(texts)}개, 결과 {len(vectors)}개")
            observation.update(output={"vectors": len(vectors), "dimension": len(vectors[0])})
        return vectors


def load_local_encoder(model: str) -> Any:
    """로컬 모델을 연다. 캐시에 있으면 인터넷 없이 열고, 없으면 처음 한 번 내려받는다."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows: 심볼릭 링크 대신 복사 (경고만 끔)
    from sentence_transformers import SentenceTransformer  # torch를 불러와 느리다 → 쓸 때만 import

    try:
        return SentenceTransformer(model, local_files_only=True)
    except Exception:  # 캐시에 없음 → 내려받기
        return SentenceTransformer(model)


# ---------------------------------------------------------------------------
# 예전 RNGD API 임베딩 (furiosa-ai/Qwen3-Embedding-8B). 로컬 모델로 바꾸면서 주석 처리했다.
# 되돌리려면: 아래 주석을 풀고, config의 RNGD_EMBED_* 필수 값·embed_model, ingest.format_query(Instruct 접두어)를
# 함께 되돌린 뒤 LocalEmbeddingClient를 쓰는 곳을 EmbeddingClient로 바꾸고 사례 색인을 다시 만든다.
# ---------------------------------------------------------------------------

# class EmbeddingClient:
#     def __init__(self, settings: Settings, client: Any | None = None, batch_size: int = 16) -> None:
#         self.model = settings.embed_model
#         self.batch_size = batch_size
#         self._client = client or OpenAI(
#             base_url=settings.embed_base_url,
#             api_key=settings.api_key,
#             timeout=settings.request_timeout,
#         )
#
#     def embed(self, texts: Sequence[str], *, trace_name: str = "embed-texts") -> list[list[float]]:
#         """문장 목록을 배치로 나눠 임베딩하고, 입력 순서대로 벡터를 돌려준다."""
#         vectors: list[list[float]] = []
#         for i in range(0, len(texts), self.batch_size):
#             batch = list(texts[i : i + self.batch_size])
#             with tracing.observe(trace_name, as_type="embedding", model=self.model,
#                                  input=batch) as observation:
#                 response = self._client.embeddings.create(model=self.model, input=batch)
#                 data = sorted(response.data, key=lambda d: d.index)
#                 if len(data) != len(batch):
#                     raise RuntimeError(
#                         f"임베딩 개수 불일치: 입력 {len(batch)}개, 응답 {len(data)}개"
#                     )
#                 prompt_tokens = getattr(getattr(response, "usage", None), "prompt_tokens", None)
#                 observation.update(
#                     output={"vectors": len(data), "dimension": len(data[0].embedding) if data else 0},
#                     usage_details={"input": prompt_tokens} if isinstance(prompt_tokens, int) else None,
#                 )
#             vectors.extend(list(d.embedding) for d in data)
#         return vectors
