"""nodes.py(retrieve → generate → finalize)와 cases.py 테스트. 가짜 채팅·검색기를 쓰고 RNGD·임베딩 모델은 호출하지 않는다."""

from dataclasses import replace

import pytest

from preciguard.cases import (
    CASES_HEADING,
    NO_SOURCE_MARK,
    RECOMMEND_HEADING,
    RULES_HEADING,
    case_label,
    compose_final_answer,
    format_cases,
    format_rules,
    rule_label,
    short_source,
    split_final_answer,
    unsourced_notice,
)
from preciguard.clients import ChatResult
from preciguard.config import Settings
from preciguard.ingest import RetrievedDoc
from preciguard.nodes import RECOMMEND_ERROR_MESSAGE, RECOMMEND_ERROR_NO_SOURCE, RAGNodes, check_citations
from preciguard.prompts import GUIDE_HEADINGS, GUIDE_INTRO, GUIDE_SYSTEM, GUIDE_SYSTEM_UNSOURCED, build_guide_messages
from preciguard.state import initial_state

SETTINGS = Settings(
    api_key="sk-secret-key",
    chat_base_url="https://rngd.example.invalid/v1",
    embed_base_url="https://rngd.example.invalid/v1",
    chat_model="test/chat",
    embed_model="test/embed",
)
SOURCE = "뉴시스 · 천안 지하차도 침수 | 자료일 2018-06-26 | 사진 설명 대목 | https://news.example/1 | 과거 시행 · 비고"
SHORT = "뉴시스 · 천안 지하차도 침수 · 자료일 2018-06-26 · https://news.example/1"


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


def make_rule(rule_id, sim=0.7, precip="rain", kind="법령·공식 지침"):
    return RetrievedDoc(
        id=rule_id,
        content=f"{rule_id} 내용",
        metadata={"doc_id": rule_id, "kind": "rule", "precip_type": precip, "scope": f"{kind} · {rule_id} 범위",
                  "source": "국토교통부 · 지침 | 시행일 2026-04-30 | 4.9.3 | https://law.example/1"},
        similarity=sim,
    )


R1 = make_rule("홍수_039", 0.71)
R2 = make_rule("홍수_041", 0.66, kind="지역·기관 운영")

RECOMMEND = f"{GUIDE_INTRO}\n[통제 여부]\n- 진입차단설비를 작동한다 (CASE-001)\n[즉시 조치]\n- 우회 안내 (CASE-005)\n[보고·전파]\n- 참고할 사례·규정 없음"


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
    def __init__(self, docs=None, exc=None, rules=None):
        self.docs = docs or []
        self.rules = rules or []
        self.exc = exc
        self.calls = []

    def search_knowledge(self, query, precip_type=None, case_k=None, rule_k=2):
        self.calls.append((query, case_k, rule_k, precip_type))
        if self.exc:
            raise self.exc
        return list(self.docs), list(self.rules)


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
    assert SETTINGS.top_k == 3 and SETTINGS.rule_top_k == 2
    assert not hasattr(SETTINGS, "similarity_threshold") and not hasattr(SETTINGS, "max_retries")


SCENE = "[침수 상황]\n하부 차로가 잠겼다.\n\n[주변 상황]\n차량이 계속 들어온다.\n\n[주변 구조물]\n- 진입 차단 시설"


def test_retrieve_uses_scene_report_top_k_and_precip():
    retriever = FakeRetriever([C1, C5, C9], rules=[R1, R2])
    u = nodes(retriever=retriever).retrieve(state(scene_report=SCENE, precip_type="rain", rn1_mm=45.0))
    query = "하부 차로가 잠겼다. 차량이 계속 들어온다."  # [침수 상황] + [주변 상황], 구조물 목록은 뺀다
    assert retriever.calls == [(query, 3, 2, "rain")]  # 사례 3건 + 규정 2건
    assert u["search_query"] == query  # 쓴 검색 문장을 남긴다
    assert u["documents"] == [C1, C5, C9]  # 유사도로 거르지 않는다
    assert u["rules"] == [R1, R2]
    assert u["top_similarity"] == pytest.approx(0.82)
    assert_recorded(u, "retrieve")


def test_retrieve_without_scene_report_uses_measurements_and_empty():
    retriever = FakeRetriever()
    u = nodes(retriever=retriever).retrieve(state(precip_type="snow", rn1_mm=5.0, snow_cm=5.0, video_depth_cm=1.0,
                                                  video_status="not_confirmed", video_confirmed=False))
    (query, _, _, precip), = retriever.calls
    assert precip == "snow" and query.startswith("폭설, 시간당 적설 약 5cm")
    assert "영상에서 침수는 확인되지 않음" in query
    assert u["documents"] == [] and u["rules"] == [] and u["top_similarity"] is None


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
                                   documents=[C1, C5], rules=[R1]))
    kind, messages, kwargs = chat.calls[0]
    assert kind == "stream"
    assert kwargs == {"max_tokens": SETTINGS.generate_max_tokens, "reasoning": True,
                      "trace_name": "generate-recommendation", "model": "test/chat"}
    assert messages[0]["content"] == GUIDE_SYSTEM  # 이미지 없음
    user = messages[1]["content"]
    assert user.startswith("[과거 사례]\n[CASE-001 · 비 · 침수심 30cm · 유사도 0.82]\n상황: CASE-001 상황\n대응: CASE-001 대응")
    assert "[관련 규정·지침]\n[홍수_039 · 법령·공식 지침 · 유사도 0.71]\n내용: 홍수_039 내용\n적용 범위: 법령·공식 지침 · 홍수_039 범위" in user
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
    assert "(CASE-001, 홍수_039)" in system  # 같은 조치는 한 번, 사례·규정 번호는 모아서
    assert "[적용 범위]를 지킨다" in system  # 지역 운영 기준을 지금 현장의 의무처럼 쓰지 않게
    assert "인명 구조 조치는 쓰지 않는다" in system  # 사례에만 있던 조건의 조치는 현재 상황에 있을 때만
    assert "보고·전파 제목 아래: 재난상황실·경찰·소방" in system  # 제목마다 넣을 내용
    assert "[통제 여부]\n[즉시 조치]\n[보고·전파]" in system  # 제목은 콜론 없이 그대로 보여준다
    assert "콜론(:)" in system and "- - " not in system
    assert "지어내지 않는다" in system
    assert "[CASE-009 · 눈 · 침수심 4cm · 유사도 0.61]" in user
    assert "(제공된 사례 없음)" in build_guide_messages("q", [], [R1])[1]["content"]  # 있는 근거만 넘긴다
    assert "(제공된 규정 없음)" in build_guide_messages("q", [C1])[1]["content"]
    system, user = (m["content"] for m in build_guide_messages("q", []))  # 근거 0건 → 출처 없는 일반 권고
    assert system == GUIDE_SYSTEM_UNSOURCED and user == "[현재 상황]\nq"
    assert "번호를 쓰지 않는다" in system and "지어내지 않는다" in system


# ---------------------------------------------------------------------------
# finalize
# ---------------------------------------------------------------------------


def test_finalize_cases_rules_then_recommendation():
    u = nodes().finalize(state(documents=[C1, C5, C9], rules=[R1, R2], answer=RECOMMEND + "\n", finish_reason="stop"))
    final = u["final_answer"]
    assert u["no_evidence"] is False
    assert final.startswith(CASES_HEADING + "\n① CASE-001 · 비 · 침수심 30cm · 유사도 0.82\n   상황: CASE-001 상황\n"
                            f"   대응: CASE-001 대응\n   출처: {SHORT}")
    assert "② CASE-005" in final and "③ CASE-009 · 눈" in final
    assert f"\n\n{RULES_HEADING}\n① 홍수_039 · 법령·공식 지침 · 유사도 0.71\n   내용: 홍수_039 내용\n" in final
    assert "② 홍수_041 · 지역·기관 운영" in final
    assert final.index(CASES_HEADING) < final.index(RULES_HEADING) < final.index(RECOMMEND_HEADING)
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
    assert block.splitlines()[-1] == "   출처: 다른 출처"  # 출처는 사례마다
    final = compose_final_answer([C1], "추천", [R1])
    assert split_final_answer(final) == (format_cases([C1]) + "\n\n" + format_rules([R1]), "추천")
    assert split_final_answer("형식 없음") == ("", "형식 없음")
    assert compose_final_answer([], "추천") == f"{RECOMMEND_HEADING}\n추천"


# ---------------------------------------------------------------------------
# clean_recommendation (모델이 형식을 조금 어겨도 화면이 깨지지 않게)
# ---------------------------------------------------------------------------

from preciguard.nodes import clean_recommendation  # noqa: E402


def test_clean_recommendation_fixes_headings_bullets_and_none_item():
    raw = (f"{GUIDE_INTRO}\n\n[통제 여부]:  \n- 진입차단설비 작동 (CASE-001)  \n\n"
           "[즉시 조치]：\n- 배수펌프 추가 가동 (CASE-001)\n- - 참고할 사례·규정 없음\n\n**[보고·전파]**\n\n")
    assert clean_recommendation(raw) == (
        f"{GUIDE_INTRO}\n\n[통제 여부]\n- 진입차단설비 작동 (CASE-001)\n\n"
        "[즉시 조치]\n- 배수펌프 추가 가동 (CASE-001)\n\n[보고·전파]\n- 참고할 사례·규정 없음"
    )


def test_clean_recommendation_keeps_good_answer_and_lone_none_item():
    assert clean_recommendation(RECOMMEND) == RECOMMEND
    assert clean_recommendation("[보고·전파]\n- - 참고할 사례·규정 없음") == "[보고·전파]\n- 참고할 사례·규정 없음"
    assert clean_recommendation("[기타]: 제목 아님") == "[기타]: 제목 아님"  # 세 제목만 정리


def test_finalize_cleans_recommendation_but_keeps_raw_answer():
    raw = "[통제 여부]:\n- - 통제 (CASE-001)"
    s = state(documents=[C1], answer=raw, finish_reason="stop")
    u = nodes().finalize(s)
    assert split_final_answer(u["final_answer"])[1] == "[통제 여부]\n- 통제 (CASE-001)"
    assert "answer" not in u  # 원문(answer)은 그대로 둔다


def test_rule_label_rules_block_and_short_source():
    assert rule_label(R1) == "홍수_039 · 법령·공식 지침 · 유사도 0.71"
    assert rule_label(R2, with_similarity=False) == "홍수_041 · 지역·기관 운영"
    assert format_rules([]) == ""
    assert format_rules([R1]).splitlines() == [
        RULES_HEADING, "① 홍수_039 · 법령·공식 지침 · 유사도 0.71", "   내용: 홍수_039 내용",
        "   적용 범위: 홍수_039 범위", "   출처: 국토교통부 · 지침 · 시행일 2026-04-30 · https://law.example/1"]
    assert short_source(SOURCE) == SHORT  # 대목·비고는 빼고 기관·제목, 날짜, 주소만
    assert short_source("") == "" and short_source("기관 · 제목") == "기관 · 제목"
    assert case_label({"doc_id": "CASE-002", "precip_type": "rain"}) == "CASE-002 · 비"  # 합친 데이터는 doc_id



# ---------------------------------------------------------------------------
# 유사도 기준(min_similarity)과 출처 없는 생성·항목 출처 검사
# ---------------------------------------------------------------------------


def test_retrieve_drops_below_threshold_and_records_rejected():
    low_case, low_rule = make_case("CASE-009", 0.54), make_rule("홍수_100", 0.31)
    u = nodes(retriever=FakeRetriever([C1, low_case], rules=[R1, low_rule])).retrieve(state(precip_type="rain"))
    assert SETTINGS.min_similarity == 0.55
    assert u["documents"] == [C1] and u["rules"] == [R1]  # 0.55 미만은 근거로 쓰지 않는다
    assert u["rejected"] == [{"doc_id": "CASE-009", "kind": "case", "similarity": 0.54},
                             {"doc_id": "홍수_100", "kind": "rule", "similarity": 0.31}]
    assert u["top_similarity"] == pytest.approx(0.82)
    strict = RAGNodes(FakeChat(), FakeRetriever([C1], rules=[R1]), replace(SETTINGS, min_similarity=0.9))
    v = strict.retrieve(state())
    assert v["documents"] == [] and v["rules"] == [] and len(v["rejected"]) == 2


def test_check_citations_marks_unsourced_items():
    text = ("지금 상황에서는 다음과 같이 대응하기를 추천합니다.\n[통제 여부]\n"
            "- 진입 통제 (CASE-001, 홍수_039)\n"      # 둘 다 넘겨준 문서
            "- 우회 안내 (CASE-001, CASE-777)\n"      # 없는 번호는 지운다
            "- 해제 조건 확인 (홍수_999)\n"            # 남는 번호가 없으면 출처 없음
            "- 현장 순찰\n"                            # 번호 괄호가 없으면 출처 없음
            "- 약 10분 간격 확인 (현장 판단)\n"         # 번호가 아닌 괄호는 그대로 두고 출처 없음
            "[보고·전파]\n- 참고할 사례·규정 없음")
    fixed, marked = check_citations(text, {"CASE-001", "홍수_039"})
    assert fixed.splitlines()[2:] == [
        "- 진입 통제 (CASE-001, 홍수_039)", "- 우회 안내 (CASE-001)", f"- 해제 조건 확인 {NO_SOURCE_MARK}",
        f"- 현장 순찰 {NO_SOURCE_MARK}", f"- 약 10분 간격 확인 (현장 판단) {NO_SOURCE_MARK}",
        "[보고·전파]", "- 참고할 사례·규정 없음"]
    assert marked == 3


def test_finalize_marks_unsourced_items():
    answer = f"{GUIDE_INTRO}\n[통제 여부]\n- 진입 통제 (CASE-001)\n- 해제 조건 확인 (홍수_041)\n[즉시 조치]\n- 배수 (CASE-005)\n[보고·전파]\n- 참고할 사례·규정 없음"
    u = nodes().finalize(state(documents=[C1], rules=[R1], answer=answer, finish_reason="stop"))
    rec = split_final_answer(u["final_answer"])[1]
    assert "- 진입 통제 (CASE-001)" in rec and f"- 해제 조건 확인 {NO_SOURCE_MARK}" in rec
    assert f"- 배수 {NO_SOURCE_MARK}" in rec  # CASE-005는 넘겨준 문서가 아니다
    assert u["unsourced_items"] == 2 and u["no_evidence"] is False


def test_finalize_without_evidence_says_so():
    answer = f"{GUIDE_INTRO}\n[통제 여부]\n- 진입 통제 (CASE-001)\n[즉시 조치]\n- 배수 확인\n[보고·전파]\n- 재난상황실 보고"
    u = nodes().finalize(state(documents=[], rules=[], answer=answer, finish_reason="stop"))
    cases, rec = split_final_answer(u["final_answer"])
    assert cases == "" and u["no_evidence"] is True and u["unsourced_items"] == 0
    assert rec.splitlines()[0] == unsourced_notice(0.55) and "0.55 이상인 사례·규정이 없어 출처 없이" in rec
    assert "- 진입 통제\n" in rec + "\n" and NO_SOURCE_MARK not in rec  # 번호는 지우고 맨 위 안내로 밝힌다
    failed = nodes().finalize(state(documents=[], rules=[], answer="", finish_reason="stop"))
    assert split_final_answer(failed["final_answer"])[1].endswith(RECOMMEND_ERROR_NO_SOURCE)
