"""검색된 침수 사례 표시.

원칙: 사례 번호·상황·대응·출처는 LLM 출력을 쓰지 않고 검색 결과(메타데이터)로 코드에서 만든다.
LLM은 [추천 조치] 부분만 쓴다.

최종 답변 형태:
    [비슷한 과거 사례]
    ① CASE-005 · 비 · 침수심 5cm · 유사도 0.82
       상황: …
       대응: …
    ② …
    ※ 출처: 가상 사례(시연용) · 실제 사건 아님

    [추천 조치]
    지금 상황에서는 다음과 같이 대응하기를 추천합니다.
    [통제 여부]
    - … (CASE-005)
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩"
CASES_HEADING = "[비슷한 과거 사례]"
RECOMMEND_HEADING = "[추천 조치]"
SOURCE_PREFIX = "※ 출처: "
CASE_INDENT = "   "
PRECIP_LABELS = {"rain": "비", "snow": "눈", "mixed": "진눈깨비"}


def _metadata(doc: Any) -> Mapping[str, Any]:
    if isinstance(doc, Mapping):
        return doc.get("metadata", doc)
    return doc.metadata


def _get(doc: Any, name: str, default: Any = None) -> Any:
    if isinstance(doc, Mapping):
        return doc.get(name, default)
    return getattr(doc, name, default)


def case_id(doc: Any) -> str:
    return str(_metadata(doc).get("case_id") or _get(doc, "id") or "")


def case_label(doc: Any, with_similarity: bool = True) -> str:
    """`CASE-005 · 비 · 침수심 5cm · 유사도 0.82` (값이 없는 항목은 뺀다)."""
    m = _metadata(doc)
    parts = [case_id(doc)]
    if m.get("precip_type"):
        parts.append(PRECIP_LABELS.get(m["precip_type"], str(m["precip_type"])))
    if m.get("depth_cm") is not None:
        parts.append(f"침수심 {float(m['depth_cm']):g}cm")
    sim = _get(doc, "similarity")
    if with_similarity and sim is not None:
        parts.append(f"유사도 {sim:.2f}")
    return " · ".join(parts)


def case_sources(docs: Sequence[Any]) -> list[str]:
    """사례 출처 (같은 출처는 한 번만, 나온 순서)."""
    return list(dict.fromkeys(str(_metadata(d).get("source")) for d in docs if _metadata(d).get("source")))


def format_cases(docs: Sequence[Any]) -> str:
    """[비슷한 과거 사례] 블록. 사례가 없으면 빈 문자열."""
    docs = list(docs)[: len(CIRCLED)]
    if not docs:
        return ""
    lines = [CASES_HEADING]
    for i, doc in enumerate(docs):
        lines.append(f"{CIRCLED[i]} {case_label(doc)}")
        lines.append(f"{CASE_INDENT}상황: {_get(doc, 'content', '')}")
        lines.append(f"{CASE_INDENT}대응: {_metadata(doc).get('response', '')}")
    sources = case_sources(docs)
    if sources:
        lines.append(SOURCE_PREFIX + ", ".join(sources))
    return "\n".join(lines)


def compose_final_answer(docs: Sequence[Any], recommendation: str) -> str:
    """사례 블록 + [추천 조치] 블록."""
    parts = [format_cases(docs), f"{RECOMMEND_HEADING}\n{recommendation.strip()}"]
    return "\n\n".join(p for p in parts if p)


def split_final_answer(final_answer: str) -> tuple[str, str]:
    """최종 답변 → (사례 블록, 추천 조치 본문). 형식이 다르면 ("", 전체)."""
    idx = final_answer.find(RECOMMEND_HEADING)
    if idx == -1:
        return "", final_answer.strip()
    return final_answer[:idx].strip(), final_answer[idx + len(RECOMMEND_HEADING):].strip()
