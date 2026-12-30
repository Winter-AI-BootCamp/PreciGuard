"""preciguard/tracing.py 테스트. Langfuse는 메모리 exporter로 받아 보고 네트워크로 보내지 않는다."""

import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from preciguard import tracing
from preciguard.clients import ChatClient
from preciguard.config import Settings
from preciguard.nodes import node
from preciguard.weather_graph import invoke_traced

SETTINGS = Settings(api_key="secret-key-123456", chat_base_url="https://npu.invalid/v1",
                    embed_base_url="https://npu.invalid/v1", chat_model="exaone", embed_model="e")
IMAGE_MESSAGE = [
    {"role": "system", "content": "깊이 추정"},
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
                                 {"type": "text", "text": "깊이는?"}]},
]


@pytest.fixture
def spans(monkeypatch):
    """메모리로 받는 Langfuse 클라이언트를 tracing에 끼운다. spans()는 내보낸 span 목록."""
    from langfuse import Langfuse

    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")  # 이 테스트만 (보내는 곳은 메모리)
    exporter = InMemorySpanExporter()
    client = Langfuse(public_key=f"pk-lf-{uuid.uuid4().hex}", secret_key="sk-lf-test",
                      base_url="http://127.0.0.1:9", tracing_enabled=True, span_exporter=exporter,
                      tracer_provider=TracerProvider(), mask_otel_spans=tracing.mask_otel_spans)
    monkeypatch.setattr(tracing, "_client", client)
    monkeypatch.setattr(tracing, "_checked", True)

    def finished():
        client.flush()
        return list(exporter.get_finished_spans())

    return finished


def attr(span, key):
    value = span.attributes.get(key)
    return json.loads(value) if isinstance(value, str) and value[:1] in "[{\"" else value


def by_name(span_list):
    return {s.name: s for s in span_list}


class FakeOpenAI:
    def __init__(self, content="답변", reasoning="생각"):
        message = SimpleNamespace(content=content, reasoning=reasoning)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, completion_tokens_details=None)
        self.response = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                                        usage=usage)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: self.response))


# ---------------------------------------------------------------------------
# 꺼져 있을 때
# ---------------------------------------------------------------------------


def test_disabled_in_tests_returns_noop():
    tracing.reset_for_tests()
    assert not tracing.enabled()  # conftest가 LANGFUSE_TRACING_ENABLED=false
    assert tracing.get_client() is None
    with tracing.observe("x") as obs:
        assert obs is tracing.NOOP
    with tracing.trace_run("weather-check") as root:
        root.update(output="무시")
    tracing.update_current(input="무시")
    tracing.flush()
    tracing.reset_for_tests()


# ---------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------


def test_generation_records_model_usage_reasoning_and_omits_image(spans):
    chat = ChatClient(SETTINGS, client=FakeOpenAI())
    chat.complete(IMAGE_MESSAGE, max_tokens=64, trace_name="judge-video-frame")
    (gen,) = spans()
    assert gen.name == "judge-video-frame"
    assert attr(gen, "langfuse.observation.type") == "generation"
    assert attr(gen, "langfuse.observation.model.name") == "exaone"
    usage = attr(gen, "langfuse.observation.usage_details")
    assert usage["input"] == 10 and usage["output"] == 5
    output = attr(gen, "langfuse.observation.output")
    assert output == {"role": "assistant", "content": "답변", "reasoning": "생각"}
    raw_input = gen.attributes["langfuse.observation.input"]
    assert "base64" not in raw_input
    assert attr(gen, "langfuse.observation.input")[1]["content"][0] == {"type": "text", "text": tracing.IMAGE_OMITTED}


def test_generation_keeps_image_when_asked(spans):
    chat = ChatClient(SETTINGS, client=FakeOpenAI())
    chat.complete(IMAGE_MESSAGE, trace_name="describe-scene", trace_image=True)
    (gen,) = spans()
    part = attr(gen, "langfuse.observation.input")[1]["content"][0]
    assert part["type"] == "image_url"  # 이미지는 Langfuse가 미디어로 올리고 참조로 바꾼다


def test_empty_answer_is_warning(spans):
    ChatClient(SETTINGS, client=FakeOpenAI(content="")).complete(IMAGE_MESSAGE)
    (gen,) = spans()
    assert attr(gen, "langfuse.observation.level") == "WARNING"


# ---------------------------------------------------------------------------
# 노드·trace 구조
# ---------------------------------------------------------------------------


class Nodes:
    clock = staticmethod(lambda: 0.0)

    def __init__(self):
        self.chat = ChatClient(SETTINGS, client=FakeOpenAI())

    def format_error(self, name, exc):
        return f"{name}: {type(exc).__name__}"

    @node("get_weather")
    def get_weather(self, state):
        return {"precip_type": "rain", "rn1_mm": 45.0, "scene_frame": b"\xff\xd8" + b"0" * 100}

    @node("watch_video")
    def watch_video(self, state):
        # 스레드 풀에서 부른 generation도 이 노드 밑에 붙어야 한다
        with ThreadPoolExecutor(2) as pool:
            pool.submit(tracing.in_context(self.chat.complete), IMAGE_MESSAGE,
                        trace_name="judge-video-frame").result()
        return {"video_samples": list(range(30))}

    @node("retrieve")
    def retrieve(self, state):
        raise RuntimeError("검색 실패")


class FakeGraph:
    def __init__(self, nodes):
        self.nodes = nodes

    def invoke(self, state):
        for step in (self.nodes.get_weather, self.nodes.watch_video, self.nodes.retrieve):
            update = step(state)
            route = state.get("route", []) + update.pop("route")  # LangGraph reducer처럼 덧붙임
            state = {**state, **update, "route": route}
        return state


def test_one_trace_with_nested_nodes_and_summaries(spans):
    final = invoke_traced(FakeGraph(Nodes()), {"checked_at": datetime(2026, 12, 31, 9, 0)},
                          metadata={"feature": "test"})
    assert final["error"] == "retrieve: RuntimeError"
    s = by_name(spans())
    root, weather, watch, frame, retrieve = (s["weather-check"], s["get_weather"], s["watch_video"],
                                             s["judge-video-frame"], s["retrieve"])
    assert len({x.context.trace_id for x in s.values()}) == 1  # trace 하나
    assert root.parent is None
    assert weather.parent.span_id == watch.parent.span_id == retrieve.parent.span_id == root.context.span_id
    assert frame.parent.span_id == watch.context.span_id  # 스레드 풀에서 불러도 노드 밑
    assert attr(weather, "langfuse.observation.type") == "tool"
    assert attr(retrieve, "langfuse.observation.type") == "retriever"
    assert attr(retrieve, "langfuse.observation.level") == "ERROR"
    # 노드 출력: bytes는 크기만, 긴 목록은 개수와 마지막 몇 개
    assert attr(weather, "langfuse.observation.output")["scene_frame"] == "<102 bytes>"
    assert attr(watch, "langfuse.observation.output")["video_samples"]["count"] == 30
    # trace 입력·출력: 관측값과 결과 요약, 이름과 metadata
    assert attr(root, "langfuse.observation.input") == {
        "checked_at": "2026-12-31T09:00:00", "precip_type": "rain", "rn1_mm": 45.0}
    out = attr(root, "langfuse.observation.output")
    assert out["route"] == "get_weather → watch_video → retrieve" and out["error"] == "retrieve: RuntimeError"
    assert root.attributes["langfuse.trace.name"] == "weather-check"
    assert attr(root, "langfuse.trace.metadata.feature") == "test"


def test_secrets_are_masked_before_export(spans, monkeypatch):
    monkeypatch.setenv("FURIOSA_RNGD_API", "secret-key-123456")
    monkeypatch.setenv("RNGD_BASE_URL", "https://npu.example.com/v1")
    with tracing.observe("leak", input="키 secret-key-123456 주소 https://npu.example.com/v1/chat"):
        pass
    (span,) = spans()
    text = span.attributes["langfuse.observation.input"]
    assert "secret-key-123456" not in text and "npu.example.com" not in text and tracing.MASK in text


# ---------------------------------------------------------------------------
# 값 다듬기
# ---------------------------------------------------------------------------


def test_sanitize_and_messages_for_trace():
    assert tracing.sanitize({"b": b"123", "route": ["x"], "t": datetime(2026, 1, 1)}) == {
        "b": "<3 bytes>", "t": "2026-01-01T00:00:00"}
    assert tracing.sanitize(list(range(8))) == {"count": 8, "last_5": [3, 4, 5, 6, 7]}
    assert tracing.sanitize("가" * 5000).endswith("(5000자)")
    out = tracing.messages_for_trace(IMAGE_MESSAGE)
    assert out[1]["content"][0] == {"type": "text", "text": tracing.IMAGE_OMITTED}
    assert IMAGE_MESSAGE[1]["content"][0]["type"] == "image_url"  # 원본은 그대로
    assert tracing.state_digest({"rn1_mm": 3.0, "scene_frame": b"x", "alert": None}) == {"rn1_mm": 3.0}


def test_home_path_becomes_tilde(spans, monkeypatch):
    monkeypatch.setattr(tracing.os.path, "expanduser", lambda p: "C:\\Users\\someone")
    with tracing.observe("alert", input={"video_source": "C:\\Users\\someone\\data\\v.mp4"}):
        pass
    (span,) = spans()
    assert attr(span, "langfuse.observation.input") == {"video_source": "~\\data\\v.mp4"}


def test_home_replacements_forms():
    pairs = dict(tracing.home_replacements("C:\\Users\\a"))
    assert pairs == {"C:\\\\Users\\\\a": "~", "C:\\Users\\a": "~", "C:/Users/a": "~"}
    assert tracing.home_replacements("/") == []


def test_secret_values_longest_first_and_skip_short():
    values = tracing.secret_values({"FURIOSA_RNGD_API": "abc", "RNGD_BASE_URL": "https://h.example.com/v1"})
    assert values == ["https://h.example.com/v1", "h.example.com"]


def test_in_context_runs_concurrently():
    seen = []
    fn = tracing.in_context(lambda: seen.append(threading.current_thread().name))
    with ThreadPoolExecutor(4) as pool:
        for f in [pool.submit(fn) for _ in range(8)]:
            f.result()
    assert len(seen) == 8
