"""LangGraph 사례 검색·추천 노드 (retrieve → generate → finalize).

RAGNodes가 채팅 클라이언트·검색기·설정을 받아 노드를 메서드로 가진다.
node 데코레이터와 llm_call_record는 날씨 노드(weather_nodes.WeatherNodes)도 같이 쓴다.
모든 노드는 공통으로:
- 실행 시간을 재서 route, timings에 기록한다 (reducer로 덧붙여짐)
- LLM을 호출하면 측정값을 llm_calls에 기록한다
- 예외가 나도 그래프를 멈추지 않고 error에 저장한다 (키·URL은 가림).
  날씨 그래프는 RAG 노드(retrieve·generate·finalize)의 error를 rag_error로 옮긴다
- Langfuse 트레이싱이 켜져 있으면 노드마다 관측(span)을 하나 남긴다 (입력=State 요약, 출력=다듬은 update)
"""

from __future__ import annotations

import functools
import re
import time
from typing import Any, Callable
from urllib.parse import urlparse

from . import tracing
from .cases import NO_SOURCE_MARK, case_id, compose_final_answer, unsourced_notice
from .clients import ChatResult
from .config import Settings
from .prompts import GUIDE_HEADINGS, GUIDE_NONE_ITEM, GUIDE_NONE_TEXT, build_guide_messages
from .situation import case_query, situation_text
from .state import GraphState, LLMCall

# 생성 오류·빈 답변·잘림일 때 [추천 조치] 자리에 넣는 문장 (사례·규정 블록은 그대로 보여준다)
RECOMMEND_ERROR_MESSAGE = "- 추천 조치를 만들지 못했습니다. 위 사례·규정을 직접 확인하시기 바랍니다."
RECOMMEND_ERROR_NO_SOURCE = "- 추천 조치를 만들지 못했습니다. 재난상황실에 확인하시기 바랍니다."  # 근거 문서도 없을 때

# 항목 끝 괄호 안의 문서 번호 (CASE-012, 홍수_039, 대설_152)
_DOC_ID = re.compile(r"CASE-\d+|[가-힣]+_\d+")
_TRAILING_PAREN = re.compile(r"\s*[(（]([^()（）]*)[)）]\s*$")


# ---------------------------------------------------------------------------
# 도우미
# ---------------------------------------------------------------------------


def llm_call_record(node: str, result: ChatResult, reasoning: bool) -> LLMCall:
    return {
        "node": node,
        "model": result.model,
        "reasoning": reasoning,
        "total_time": result.total_time,
        "ttft_reasoning": result.ttft_reasoning,
        "ttft_content": result.ttft_content,
        "tokens_per_second": result.tokens_per_second,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "reasoning_tokens": result.reasoning_tokens,
        "finish_reason": result.finish_reason,
    }


_HEADING_DECOR = re.compile(r"^[\s*#]*(\[[^\]]+\])[\s*]*[:：]?[\s*]*$")  # **[통제 여부]**: 같은 꾸밈
_MULTI_BULLET = re.compile(r"^\s*(?:[-*•·]\s*){2,}")  # "- - 항목"


def clean_recommendation(text: str) -> str:
    """추천 조치 형식 정리 (모델이 형식을 조금 어겨도 화면이 깨지지 않게).

    - 제목 줄의 콜론·굵게 표시를 떼서 GUIDE_HEADINGS 그대로 둔다
    - "- - 항목" → "- 항목", 줄 끝 공백 제거
    - 다른 조치가 있는 제목 아래의 '참고할 사례 대응 없음' 줄은 지운다
    """
    sections: list[list[str]] = [[]]  # 제목마다 한 덩어리 (첫 덩어리는 제목 앞 머리말)
    for line in text.splitlines():
        line = line.rstrip()
        m = _HEADING_DECOR.match(line)
        if m and m.group(1) in GUIDE_HEADINGS:
            sections.append([m.group(1)])
            continue
        sections[-1].append(_MULTI_BULLET.sub("- ", line))
    out: list[str] = []
    for sec in sections:
        has_action = any(ln.startswith("- ") and GUIDE_NONE_TEXT not in ln for ln in sec)
        sec = [ln for ln in sec if not (has_action and GUIDE_NONE_TEXT in ln)]
        if sec and sec[0] in GUIDE_HEADINGS and not any(ln.startswith("- ") for ln in sec[1:]):
            sec.insert(1, GUIDE_NONE_ITEM)  # 제목만 있고 항목이 없으면 제목 바로 아래 '없음'
        out += sec
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def check_citations(text: str, allowed: set[str]) -> tuple[str, int]:
    """추천 조치 항목의 근거 번호 검사. (고친 글, '(출처 없음)'을 붙인 항목 수).

    항목('- '로 시작, '없음' 줄 제외) 끝 괄호의 번호 중 넘겨준 문서(allowed)가 아닌 번호는 지우고,
    남은 번호가 없거나 번호 괄호가 아예 없으면 '(출처 없음)'을 붙인다.
    번호가 맞는지만 본다 (그 문서에 실제로 그 내용이 있는지는 확인하지 못한다).
    """
    out, marked = [], 0
    for line in text.splitlines():
        if not line.startswith("- ") or GUIDE_NONE_TEXT in line:
            out.append(line)
            continue
        m = _TRAILING_PAREN.search(line)
        ids = _DOC_ID.findall(m.group(1)) if m else []
        body = line[: m.start()] if m and ids else line
        valid = list(dict.fromkeys(i for i in ids if i in allowed))
        if valid:
            out.append(f"{body} ({', '.join(valid)})")
        else:
            out.append(f"{body} {NO_SOURCE_MARK}")
            marked += 1
    return "\n".join(out), marked


def strip_citations(text: str) -> str:
    """출처 없이 만든 추천 조치: 모델이 그래도 붙인 번호 괄호를 지운다 (근거 문서가 없으므로)."""
    out = []
    for line in text.splitlines():
        m = _TRAILING_PAREN.search(line)
        out.append(line[: m.start()] if line.startswith("- ") and m and _DOC_ID.search(m.group(1)) else line)
    return "\n".join(out)


def recommend_failure(state: GraphState) -> str:
    """추천 조치를 쓸 수 없는 이유. 쓸 수 있으면 빈 문자열."""
    if state.get("rag_error"):
        return f"생성 오류: {state['rag_error']}"
    if state.get("finish_reason") == "length":
        gens = [c for c in state.get("llm_calls") or [] if c.get("node") == "generate"]
        call = gens[-1] if gens else {}
        detail = f"생성 {call.get('completion_tokens')}토큰" if call.get("completion_tokens") is not None else ""
        if call.get("reasoning_tokens"):
            detail += f" 중 reasoning {call['reasoning_tokens']}토큰"
        return "토큰 한도(max_tokens) 도달로 답변이 잘림" + (f" ({detail})" if detail else "")
    if not (state.get("answer") or "").strip():
        return "빈 답변"
    return ""


# 노드 관측 유형 (Langfuse). 나머지는 span
NODE_OBSERVATION_TYPES = {"get_weather": "tool", "retrieve": "retriever"}


def node(name: str) -> Callable:
    """노드 메서드 공통 처리: 시간 기록, route 기록, 예외 → error, 트레이싱 관측."""

    def decorator(fn: Callable[[Any, GraphState], dict[str, Any]]):
        @functools.wraps(fn)
        def wrapper(self: Any, state: GraphState) -> dict[str, Any]:
            with tracing.observe(name, as_type=NODE_OBSERVATION_TYPES.get(name, "span"),
                                 input=tracing.state_digest(state)) as span:
                t0 = self.clock()
                try:
                    update = fn(self, state) or {}
                except Exception as exc:  # 그래프를 멈추지 않는다
                    update = {"error": self.format_error(name, exc)}
                    span.update(level="ERROR", status_message=update["error"])
                span.update(output=tracing.sanitize(update))
                update["route"] = [name]
                update["timings"] = [{"node": name, "seconds": self.clock() - t0}]
                return update

        wrapper.node_name = name  # type: ignore[attr-defined]
        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# 노드
# ---------------------------------------------------------------------------


class RAGNodes:
    def __init__(
        self,
        chat: Any,
        retriever: Any,
        settings: Settings,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.chat = chat
        self.retriever = retriever
        self.settings = settings
        self.clock = clock
        self._secrets = self._collect_secrets(settings)

    # -- 오류 메시지 ----------------------------------------------------------

    @staticmethod
    def _collect_secrets(settings: Settings) -> list[str]:
        values = {settings.api_key, settings.chat_base_url, settings.embed_base_url}
        for url in (settings.chat_base_url, settings.embed_base_url):
            host = urlparse(url).netloc
            if host:
                values.add(host)
        return sorted((v for v in values if v), key=len, reverse=True)

    def format_error(self, node_name: str, exc: Exception) -> str:
        text = f"{node_name}: {type(exc).__name__}: {exc}"
        for secret in self._secrets:
            text = text.replace(secret, "***")
        return text

    # -- 사례 검색 ------------------------------------------------------------

    @node("retrieve")
    def retrieve(self, state: GraphState) -> dict[str, Any]:
        """상황 보고로 비슷한 사례 top_k(3)건 + 관련 규정·지침 rule_top_k(2)건 (LLM 호출 없음).

        검색 문장은 situation.case_query: 상황 보고의 [침수 상황] + [주변 상황], 없으면 측정값 문장.
        쓴 문장은 search_query에 남긴다. 문장은 한 번만 임베딩하고(로컬 모델), 사례와 규정을 따로 찾는다.
        둘 다 강수형태(precip_type)가 맞는 문서를 먼저 고르고, 모자라면 나머지로 채운다 (ingest.Retriever).
        유사도가 settings.min_similarity(기본 0.55) 미만인 문서는 근거로 쓰지 않고 rejected에 남긴다.
        """
        query = case_query(state)
        tracing.update_current(input={"query": query, "precip_type": state.get("precip_type")})
        found_cases, found_rules = self.retriever.search_knowledge(
            query, precip_type=state.get("precip_type"),
            case_k=self.settings.top_k, rule_k=self.settings.rule_top_k,
        )
        threshold = self.settings.min_similarity
        docs = [d for d in found_cases if d.similarity >= threshold]
        rules = [d for d in found_rules if d.similarity >= threshold]
        rejected = [{"doc_id": case_id(d), "kind": kind, "similarity": round(d.similarity, 3)}
                    for kind, found in (("case", found_cases), ("rule", found_rules))
                    for d in found if d.similarity < threshold]
        top = max((d.similarity for d in found_cases), default=None)
        return {"search_query": query, "documents": docs, "rules": rules, "rejected": rejected,
                "top_similarity": top}

    # -- 추천 조치 생성 -------------------------------------------------------

    @node("generate")
    def generate(self, state: GraphState) -> dict[str, Any]:
        """사례 대응과 규정·지침을 참고해 추천 조치 생성 (스트리밍, reasoning은 settings.generate_reasoning).

        채택된 사례·규정이 하나도 없으면 출처 없는 일반 권고를 만든다 (prompts.GUIDE_SYSTEM_UNSOURCED).

        현재 상황 설명은 situation.situation_text로 코드에서 만들고 question에 남긴다.
        """
        reasoning = self.settings.generate_reasoning
        situation = situation_text(state)
        tracing.update_current(input={"situation": situation, "cases": len(state.get("documents") or []),
                                      "rules": len(state.get("rules") or [])})
        result = self.chat.stream(
            build_guide_messages(situation, state.get("documents") or [], state.get("rules") or []),
            max_tokens=self.settings.generate_max_tokens,
            reasoning=reasoning,
            trace_name="generate-recommendation",
            model=self.settings.generate_model,
        )
        return {
            "question": situation,
            "answer": result.content,
            "reasoning": result.reasoning,
            "finish_reason": result.finish_reason,
            "llm_calls": [llm_call_record("generate", result, reasoning)],
        }

    # -- 최종 답변 ------------------------------------------------------------

    @node("finalize")
    def finalize(self, state: GraphState) -> dict[str, Any]:
        """[비슷한 과거 사례]·[관련 규정·지침](검색 결과로 코드에서 만듦) + [추천 조치](LLM).

        추천 조치 항목의 근거 번호를 검사해 맞지 않으면 '(출처 없음)'을 붙인다 (check_citations).
        근거 문서가 하나도 없으면 첫 줄에 '출처 없이 만든 일반 권고' 안내를 넣고 no_evidence=True.

        추천 조치는 clean_recommendation으로 형식을 정리한다 (answer에는 원문이 남는다).
        생성 오류(rag_error)·max_tokens 잘림·빈 답변이면 추천 자리에 RECOMMEND_ERROR_MESSAGE를 넣고
        이유를 recommend_error에 남긴다 (화면·기록에 표시).
        """
        docs, rules = state.get("documents") or [], state.get("rules") or []
        unsourced = not docs and not rules
        reason = recommend_failure(state)
        marked = 0
        if reason:
            recommendation = RECOMMEND_ERROR_NO_SOURCE if unsourced else RECOMMEND_ERROR_MESSAGE
        elif unsourced:
            recommendation = strip_citations(clean_recommendation(state.get("answer") or ""))
        else:
            recommendation, marked = check_citations(clean_recommendation(state.get("answer") or ""),
                                                     {case_id(d) for d in [*docs, *rules]})
        if unsourced:
            recommendation = f"{unsourced_notice(self.settings.min_similarity)}\n{recommendation}"
        final = compose_final_answer(docs, recommendation, rules)
        return {"final_answer": final, "no_evidence": unsourced, "recommend_error": reason,
                "unsourced_items": marked}
