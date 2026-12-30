"""nodes.py(retrieve → generate → finalize)와 cases.py 테스트. 가짜 채팅·검색기를 쓰고 RNGD는 호출하지 않는다."""

from dataclasses import replace

import pytest

from preciguard.cases import (
    CASES_HEADING,
    RECOMMEND_HEADING,
    case_label,
    compose_final_answer,
    format_cases,
    split_final_answer,
)
from preciguard.clients import ChatResult
from preciguard.config import Settings
from preciguard.ingest import RetrievedDoc
from preciguard.nodes import RECOMMEND_ERROR_MESSAGE, RAGNodes
from preciguard.prompts import GUIDE_HEADINGS, GUIDE_INTRO, GUIDE_SYSTEM, build_guide_messages
from preciguard.state import initial_state

SETTINGS = Settings(
    api_key="sk-secret-key",
    chat_base_url="https://rngd.example.invalid/v1",
    embed_base_url="https://rngd.example.invalid/v1",
    chat_model="test/chat",
    embed_model="test/embed",
)
SOURCE = "가상 사례(시연용) · 실제 사건 아님"


def make_case(case_id, sim=0.9, precip="rain", depth=5, situation=None, response=None):
    return RetrievedDoc(
        id=case_id,
        content=situation or f"{case_id} 상황",
        metadata={"case_id": case_id, "precip_type": precip, "depth_cm": float(depth),
                  "response": response or f"{case_id} 대응", "source": SOURCE},
        similarity=sim,
    )


C1 = make_case("CASE-001", 0.82, depth=30)
C5 = make_case("CASE-005", 0.75)
C9 = make_case("CASE-009", 0.61, precip="snow", depth=4)

RECOMMEND = f"{GUIDE_INTRO}\n[통제 여부]\n- 진입차단설비를 작동한다 (CASE-001)\n[즉시 조치]\n- 우회 안내 (CASE-005)\n[보고·전파]\n- 참고할 사례 대응 없음"


class FakeChat:
    """complete / stream 호출을 기록하고 정해진 결과를 돌려준다."""

    def __init__(self, content="", reasoning="", finish_reason="stop", exc=None, **times):
        self.content = content
        self.reasoning = reasoning
        self.finish_reason = finish_reason
        self.exc = exc
        self.times = times
        self.calls = []

    def _result(self):
        if self.exc:
            raise self.exc
        return ChatResult(
            content=self.content,
            reasoning=self.reasoning,
            finish_reason=self.finish_reason,
            completion_tokens=self.times.get("completion_tokens", 10),
            t_start=0.0,
            t_first_reasoning=self.times.get("t_first_reasoning"),
            t_first_content=self.times.get("t_first_content"),
            t_last_token=self.times.get("t_last_token"),
            t_end=self.times.get("t_end", 0.3),
        )

    def complete(self, messages, **kwargs):
        self.calls.append(("complete", messages, kwargs))
        return self._result()

    def stream(self, messages, **kwargs):
        self.calls.append(("stream", messages, kwargs))
        return self._result()


class FakeRetriever:
    def __init__(self, docs=None, exc=None):
        self.docs = docs or []
        self.exc = exc
        self.calls = []

    def search_many(self, queries, top_k=None, precip_type=None):
        self.calls.append((list(queries), top_k, precip_type))
        if self.exc:
            raise self.exc
        return list(self.docs)


def nodes(chat=None, retriever=None):
    return RAGNodes(chat or FakeChat(), retriever or FakeRetriever(), SETTINGS)


def state(**kw):
    s = initial_state(kw.pop("question", "[상황] 집중호우"))
    s.update(kw)
    return s


def assert_recorded(update, name):
    assert update["route"] == [name]
    assert len(update["timings"]) == 1
    assert update["timings"][0]["node"] == name
    assert update["timings"][0]["seconds"] >= 0


# ---------------------------------------------------------------------------
# retrieve
# ---------------------------------------------------------------------------


def test_settings_default_top_k_three():
    assert SETTINGS.top_k == 3
    assert not hasattr(SETTINGS, "similarity_threshold") and not hasattr(SETTINGS, "max_retries")


SCENE = "[침수 상황]\n하부 차로가 잠겼다.\n\n[주변 상황]\n차량이 계속 들어온다.\n\n[주변 구조물]\n- 진입 차단 시설"


def test_retrieve_uses_scene_report_top_k_and_precip():
    retriever = FakeRetriever([C1, C5, C9])
    u = nodes(retriever=retriever).retrieve(state(scene_report=SCENE, precip_type="rain", rn1_mm=45.0))
    query = "하부 차로가 잠겼다. 차량이 계속 들어온다."  # [침수 상황] + [주변 상황], 구조물 목록은 뺀다
    assert retriever.calls == [([query], 3, "rain")]
    assert u["search_query"] == query  # 쓴 검색 문장을 남긴다
    assert u["documents"] == [C1, C5, C9]  # 유사도로 거르지 않는다
    assert u["top_similarity"] == pytest.approx(0.82)
    assert_recorded(u, "retrieve")


def test_retrieve_without_scene_report_uses_measurements_and_empty():
    retriever = FakeRetriever()
    u = nodes(retriever=retriever).retrieve(state(precip_type="snow", rn1_mm=5.0, snow_cm=5.0, video_depth_cm=1.0,
                                                  video_status="not_confirmed", video_confirmed=False))
    (queries, _, precip), = retriever.calls
    assert precip == "snow" and queries[0].startswith("폭설, 시간당 적설 약 5cm")
    assert "영상에서 침수는 확인되지 않음" in queries[0]
    assert u["documents"] == [] and u["top_similarity"] is None


def test_node_exception_is_redacted():
    exc = RuntimeError("connect https://rngd.example.invalid/v1 failed key=sk-secret-key")
    u = nodes(retriever=FakeRetriever(exc=exc)).retrieve(state(search_query="q"))
    assert "retrieve" in u["error"]
    assert "sk-secret-key" not in u["error"] and "rngd.example.invalid" not in u["error"]
    assert_recorded(u, "retrieve")


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------


def test_generate():
    chat = FakeChat(RECOMMEND, reasoning="생각", completion_tokens=100,
                    t_first_reasoning=0.1, t_first_content=5.0, t_last_token=6.0, t_end=6.1)
    u = RAGNodes(chat, FakeRetriever(), replace(SETTINGS, generate_reasoning=True)).generate(state(precip_type="rain", rn1_mm=45.0, alert_reason="기상청 강수량 45mm",
                                   documents=[C1, C5]))
    kind, messages, kwargs = chat.calls[0]
    assert kind == "stream"
    assert kwargs == {"max_tokens": SETTINGS.generate_max_tokens, "reasoning": True,
                      "trace_name": "generate-recommendation", "model": "test/chat"}
    assert messages[0]["content"] == GUIDE_SYSTEM  # 이미지 없음
    user = messages[1]["content"]
    assert user.startswith("[과거 사례]\n[CASE-001 · 비 · 침수심 30cm · 유사도 0.82]\n상황: CASE-001 상황\n대응: CASE-001 대응")
    situation = "[상황] 집중호우, 시간당 강수량 45mm\n[경고 원인] 기상청 강수량 45mm"  # 코드로 만든 현재 상황
    assert user.endswith(f"[현재 상황]\n{situation}")
    assert u["question"] == situation  # 넘긴 상황 설명을 남긴다

    assert u["answer"] == RECOMMEND and u["reasoning"] == "생각" and u["finish_reason"] == "stop"
    call = u["llm_calls"][0]
    assert call["node"] == "generate" and call["reasoning"] is True
    assert call["ttft_content"] == pytest.approx(5.0)
    assert call["tokens_per_second"] == pytest.approx(100 / 5.9)
    assert_recorded(u, "generate")


def test_generate_reasoning_off_by_default():
    assert SETTINGS.generate_reasoning is False  # 켜면 reasoning이 max_tokens를 다 써 답변이 빈 적이 있다
    chat = FakeChat(RECOMMEND)
    u = nodes(chat).generate(state(documents=[C1]))
    assert chat.calls[0][2] == {"max_tokens": SETTINGS.generate_max_tokens, "reasoning": False,
                                "trace_name": "generate-recommendation", "model": "test/chat"}
    assert u["llm_calls"][0]["reasoning"] is False


def test_generate_uses_generate_model():
    chat = FakeChat(RECOMMEND)
    settings = replace(SETTINGS, generate_model="test/generate")
    RAGNodes(chat, FakeRetriever(), settings).generate(state(documents=[C1]))
    assert chat.calls[0][2]["model"] == "test/generate"


def test_guide_messages_contain_rules():
    system, user = (m["content"] for m in build_guide_messages("[상황] 비", [C9]))
    assert GUIDE_INTRO in system and all(h in system for h in GUIDE_HEADINGS)
    assert "(CASE-001, CASE-007)" in system  # 같은 조치는 한 번, 사례 번호는 모아서
    assert "인명 구조 조치는 쓰지 않는다" in system  # 사례에만 있던 조건의 조치는 현재 상황에 있을 때만
    assert "보고·전파 제목 아래: 재난상황실·경찰·소방" in system  # 제목마다 넣을 내용
    assert "[통제 여부]\n[즉시 조치]\n[보고·전파]" in system  # 제목은 콜론 없이 그대로 보여준다
    assert "콜론(:)" in system and "- - " not in system
    assert "지어내지 않는다" in system
    assert "[CASE-009 · 눈 · 침수심 4cm · 유사도 0.61]" in user
    assert "(제공된 사례 없음)" in build_guide_messages("q", [])[1]["content"]


# ---------------------------------------------------------------------------
# finalize
# ---------------------------------------------------------------------------


def test_finalize_cases_then_recommendation():
    u = nodes().finalize(state(documents=[C1, C5, C9], answer=RECOMMEND + "\n", finish_reason="stop"))
    final = u["final_answer"]
    assert u["no_evidence"] is False
    assert final.startswith(CASES_HEADING + "\n① CASE-001 · 비 · 침수심 30cm · 유사도 0.82\n   상황: CASE-001 상황\n   대응: CASE-001 대응")
    assert "② CASE-005" in final and "③ CASE-009 · 눈" in final
    assert f"※ 출처: {SOURCE}" in final  # 같은 출처는 한 번만
    assert final.count(SOURCE) == 1
    assert final.endswith(f"{RECOMMEND_HEADING}\n{RECOMMEND}")
    assert u["recommend_error"] == ""
    assert_recorded(u, "finalize")


LENGTH_CALL = {"node": "generate", "completion_tokens": 2048, "reasoning_tokens": 2048}


@pytest.mark.parametrize("extra, reason", [
    ({"answer": ""}, "빈 답변"),
    ({"answer": "", "finish_reason": "length", "llm_calls": [LENGTH_CALL]},
     "토큰 한도(max_tokens) 도달로 답변이 잘림 (생성 2048토큰 중 reasoning 2048토큰)"),
    ({"answer": RECOMMEND, "finish_reason": "length"}, "토큰 한도(max_tokens) 도달로 답변이 잘림"),
    ({"answer": "", "rag_error": "generate: TimeoutError"}, "생성 오류: generate: TimeoutError"),
])
def test_finalize_keeps_cases_when_generation_fails(extra, reason):
    u = nodes().finalize(state(documents=[C1], **extra))
    assert u["recommend_error"] == reason
    cases, recommendation = split_final_answer(u["final_answer"])
    assert cases.startswith(CASES_HEADING) and "CASE-001" in cases
    assert recommendation == RECOMMEND_ERROR_MESSAGE


# ---------------------------------------------------------------------------
# cases.py
# ---------------------------------------------------------------------------


def test_case_label_skips_missing():
    assert case_label(C1) == "CASE-001 · 비 · 침수심 30cm · 유사도 0.82"
    assert case_label(C1, with_similarity=False) == "CASE-001 · 비 · 침수심 30cm"
    bare = RetrievedDoc(id="X", content="", metadata={}, similarity=0.5)
    assert case_label(bare) == "X · 유사도 0.50"
    assert case_label({"case_id": "D", "precip_type": "mixed"}) == "D · 진눈깨비"


def test_format_cases_and_split():
    assert format_cases([]) == ""
    other = make_case("CASE-100", 0.5)
    other.metadata["source"] = "다른 출처"
    block = format_cases([C1, other])
    assert block.splitlines()[-1] == f"※ 출처: {SOURCE}, 다른 출처"
    final = compose_final_answer([C1], "추천")
    assert split_final_answer(final) == (format_cases([C1]), "추천")
    assert split_final_answer("형식 없음") == ("", "형식 없음")
    assert compose_final_answer([], "추천") == f"{RECOMMEND_HEADING}\n추천"


# ---------------------------------------------------------------------------
# clean_recommendation (모델이 형식을 조금 어겨도 화면이 깨지지 않게)
# ---------------------------------------------------------------------------

from preciguard.nodes import clean_recommendation  # noqa: E402


def test_clean_recommendation_fixes_headings_bullets_and_none_item():
    raw = (f"{GUIDE_INTRO}\n\n[통제 여부]:  \n- 진입차단설비 작동 (CASE-001)  \n\n"
           "[즉시 조치]：\n- 배수펌프 추가 가동 (CASE-001)\n- - 참고할 사례 대응 없음\n\n**[보고·전파]**\n\n")
    assert clean_recommendation(raw) == (
        f"{GUIDE_INTRO}\n\n[통제 여부]\n- 진입차단설비 작동 (CASE-001)\n\n"
        "[즉시 조치]\n- 배수펌프 추가 가동 (CASE-001)\n\n[보고·전파]\n- 참고할 사례 대응 없음"
    )


def test_clean_recommendation_keeps_good_answer_and_lone_none_item():
    assert clean_recommendation(RECOMMEND) == RECOMMEND
    assert clean_recommendation("[보고·전파]\n- - 참고할 사례 대응 없음") == "[보고·전파]\n- 참고할 사례 대응 없음"
    assert clean_recommendation("[기타]: 제목 아님") == "[기타]: 제목 아님"  # 세 제목만 정리


def test_finalize_cleans_recommendation_but_keeps_raw_answer():
    raw = "[통제 여부]:\n- - 통제 (CASE-001)"
    s = state(documents=[C1], answer=raw, finish_reason="stop")
    u = nodes().finalize(s)
    assert split_final_answer(u["final_answer"])[1] == "[통제 여부]\n- 통제 (CASE-001)"
    assert "answer" not in u  # 원문(answer)은 그대로 둔다
