"""clients.py 테스트. RNGD는 호출하지 않고 가짜 응답을 쓴다."""

import base64
from types import SimpleNamespace as NS

import pytest

from preciguard.clients import (
    THINKING_OFF_EXTRA_BODY,
    ChatClient,
    EmbeddingClient,
    build_user_message,
    image_to_data_url,
    split_think_tags,
)
from preciguard.config import Settings

SETTINGS = Settings(
    api_key="sk-test",
    chat_base_url="https://chat.example.invalid/v1",
    embed_base_url="https://embed.example.invalid/v1",
    chat_model="test/chat",
    embed_model="test/embed",
)


# ---------------------------------------------------------------------------
# 가짜 OpenAI 클라이언트
# ---------------------------------------------------------------------------


class FakeCompletions:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def fake_chat_client(response):
    completions = FakeCompletions(response)
    return NS(chat=NS(completions=completions)), completions


def fake_clock(times):
    it = iter(times)
    return lambda: next(it)


def chunk(content=None, finish_reason=None, usage=None, **delta_fields):
    delta = NS(content=content, **delta_fields)
    return NS(choices=[NS(delta=delta, finish_reason=finish_reason)], usage=usage)


def usage_chunk(prompt=10, completion=20, reasoning_tokens=None):
    details = NS(reasoning_tokens=reasoning_tokens) if reasoning_tokens is not None else None
    usage = NS(prompt_tokens=prompt, completion_tokens=completion, completion_tokens_details=details)
    return NS(choices=[], usage=usage)


# ---------------------------------------------------------------------------
# split_think_tags
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("답변만", ("", "답변만")),
        ("<think>생각</think>답변", ("생각", "답변")),
        ("<thought>생각</thought>\n답변", ("생각", "\n답변")),
        ("<think>아직 생각 중", ("아직 생각 중", "")),
        ("생각</think>답변", ("생각", "답변")),
    ],
)
def test_split_think_tags(text, expected):
    assert split_think_tags(text) == expected


# ---------------------------------------------------------------------------
# stream()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_stream_reasoning_field(field):
    chunks = [
        chunk(**{field: "생각1"}),
        chunk(**{field: "생각2"}),
        chunk(content="답변 "),
        chunk(content="끝", finish_reason="stop"),
        usage_chunk(prompt=11, completion=40, reasoning_tokens=30),
    ]
    client, _ = fake_chat_client(iter(chunks))
    # start, 청크 5개, end
    clock = fake_clock([0.0, 1.0, 1.5, 2.0, 3.0, 3.1, 3.2])
    result = ChatClient(SETTINGS, client=client, clock=clock).stream([{"role": "user", "content": "q"}])

    assert result.reasoning == "생각1생각2"
    assert result.content == "답변 끝"
    assert result.finish_reason == "stop"
    assert (result.prompt_tokens, result.completion_tokens, result.reasoning_tokens) == (11, 40, 30)
    assert result.ttft_reasoning == pytest.approx(1.0)
    assert result.ttft_content == pytest.approx(2.0)
    assert result.t_last_token == pytest.approx(3.0)
    assert result.total_time == pytest.approx(3.2)
    # 40 토큰 / (3.0 - 1.0)초
    assert result.tokens_per_second == pytest.approx(20.0)


def test_stream_think_tags_in_content():
    chunks = [
        chunk(content="<thi"),
        chunk(content="nk>생각"),
        chunk(content="</think>"),
        chunk(content="답변", finish_reason="stop"),
        usage_chunk(completion=10),
    ]
    client, _ = fake_chat_client(iter(chunks))
    clock = fake_clock([0.0, 0.5, 1.0, 1.5, 2.0, 2.1, 2.2])
    result = ChatClient(SETTINGS, client=client, clock=clock).stream([])

    assert result.reasoning == "생각"
    assert result.content == "답변"
    # '<thi'만 온 시점은 답변 첫 토큰이 아니다
    assert result.ttft_reasoning == pytest.approx(1.0)
    assert result.ttft_content == pytest.approx(2.0)


def test_stream_no_reasoning():
    chunks = [chunk(content="바로 답변", finish_reason="stop"), usage_chunk(completion=4)]
    client, _ = fake_chat_client(iter(chunks))
    result = ChatClient(SETTINGS, client=client, clock=fake_clock([0.0, 0.7, 0.8, 0.9])).stream([])
    assert result.reasoning == ""
    assert result.ttft_reasoning is None
    assert result.ttft_content == pytest.approx(0.7)


def test_stream_truncated():
    chunks = [chunk(reasoning_content="생각"), chunk(finish_reason="length"), usage_chunk()]
    client, _ = fake_chat_client(iter(chunks))
    result = ChatClient(SETTINGS, client=client, clock=fake_clock([0, 1, 2, 3, 4])).stream([])
    assert result.truncated
    assert result.content == ""


def test_stream_request_kwargs():
    client, completions = fake_chat_client(iter([usage_chunk()]))
    ChatClient(SETTINGS, client=client, clock=fake_clock([0, 1, 2])).stream(
        [{"role": "user", "content": "q"}]
    )
    kwargs = completions.calls[0]
    assert kwargs["model"] == "test/chat"
    assert kwargs["stream"] is True
    assert kwargs["stream_options"] == {"include_usage": True}
    assert kwargs["max_tokens"] == SETTINGS.generate_max_tokens
    assert "extra_body" not in kwargs  # reasoning 기본 켬


# ---------------------------------------------------------------------------
# complete()
# ---------------------------------------------------------------------------


def make_response(content, finish_reason="stop", **message_fields):
    message = NS(content=content, **message_fields)
    usage = NS(prompt_tokens=5, completion_tokens=7, completion_tokens_details=None)
    return NS(choices=[NS(message=message, finish_reason=finish_reason)], usage=usage)


def test_complete_reasoning_off_by_default():
    client, completions = fake_chat_client(make_response('{"needs_search": true}'))
    result = ChatClient(SETTINGS, client=client, clock=fake_clock([1.0, 1.4])).complete([])
    kwargs = completions.calls[0]
    assert kwargs["extra_body"] == THINKING_OFF_EXTRA_BODY
    assert kwargs["max_tokens"] == SETTINGS.aux_max_tokens
    assert "stream" not in kwargs
    assert result.content == '{"needs_search": true}'
    assert result.total_time == pytest.approx(0.4)
    assert result.completion_tokens == 7


def test_complete_model_override():
    client, completions = fake_chat_client(make_response("ok"))
    chat = ChatClient(SETTINGS, client=client, clock=fake_clock([0, 1, 2, 3]))
    assert chat.complete([]).model == "test/chat"  # 기본: settings.chat_model
    result = chat.complete([], model="test/depth")
    assert [c["model"] for c in completions.calls] == ["test/chat", "test/depth"]
    assert result.model == "test/depth"


def test_stream_model_override():
    client, completions = fake_chat_client(iter([usage_chunk()]))
    result = ChatClient(SETTINGS, client=client, clock=fake_clock([0, 1, 2])).stream([], model="test/gen")
    assert completions.calls[0]["model"] == "test/gen"
    assert result.model == "test/gen"


def test_complete_merges_extra_body():
    client, completions = fake_chat_client(make_response("ok"))
    ChatClient(SETTINGS, client=client, clock=fake_clock([0, 1])).complete(
        [], extra_body={"top_k": 1}
    )
    extra_body = completions.calls[0]["extra_body"]
    assert extra_body["top_k"] == 1
    assert extra_body["chat_template_kwargs"] == {"enable_thinking": False}


def test_complete_separates_reasoning():
    client, _ = fake_chat_client(make_response("<think>음</think>답", reasoning_content="필드생각"))
    result = ChatClient(SETTINGS, client=client, clock=fake_clock([0, 1])).complete([], reasoning=True)
    assert result.content == "답"
    assert result.reasoning == "필드생각음"


# ---------------------------------------------------------------------------
# 메시지
# ---------------------------------------------------------------------------

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"\x00" * 8


def test_build_user_message_text_only():
    assert build_user_message("질문") == {"role": "user", "content": "질문"}


def test_build_user_message_with_image_bytes():
    msg = build_user_message("질문", PNG_BYTES)
    image_part, text_part = msg["content"]
    assert text_part == {"type": "text", "text": "질문"}
    url = image_part["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == PNG_BYTES


def test_image_to_data_url_from_path(tmp_path):
    path = tmp_path / "site.jpg"
    path.write_bytes(JPEG_BYTES)
    assert image_to_data_url(path).startswith("data:image/jpeg;base64,")


# ---------------------------------------------------------------------------
# EmbeddingClient
# ---------------------------------------------------------------------------


class FakeEmbeddings:
    def __init__(self):
        self.calls = []

    def create(self, model, input):
        self.calls.append((model, list(input)))
        # 순서를 뒤집어 돌려줘도 index로 정렬되는지 확인
        data = [NS(index=i, embedding=[float(len(t)), float(i)]) for i, t in enumerate(input)]
        return NS(data=list(reversed(data)))


def test_embed_batches_and_order():
    fake = FakeEmbeddings()
    client = EmbeddingClient(SETTINGS, client=NS(embeddings=fake), batch_size=2)
    vectors = client.embed(["a", "bb", "ccc", "dddd", "eeeee"])
    assert [len(batch) for _, batch in fake.calls] == [2, 2, 1]
    assert all(model == "test/embed" for model, _ in fake.calls)
    assert [v[0] for v in vectors] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_embed_count_mismatch():
    bad = NS(create=lambda model, input: NS(data=[NS(index=0, embedding=[0.0])]))
    client = EmbeddingClient(SETTINGS, client=NS(embeddings=bad))
    with pytest.raises(RuntimeError, match="불일치"):
        client.embed(["a", "b"])
