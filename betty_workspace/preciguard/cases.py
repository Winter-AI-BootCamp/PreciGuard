"""검색된 문서(실제 사례·규정·지침) 표시.

원칙: 문서 번호·상황·대응·규정 내용·출처는 LLM 출력을 쓰지 않고 검색 결과(메타데이터)로 코드에서 만든다.
LLM은 [추천 조치] 부분만 쓴다.

최종 답변 형태:
    [비슷한 과거 사례]
    ① CASE-012 · 비 · 유사도 0.82
       상황: …
       대응: …
       출처: 기관 · 제목 · 자료일 2025-07-17 · https://…
    ② …

    [관련 규정·지침]
    ① 홍수_039 · 법령·공식 지침 · 유사도 0.71
       내용: …
       적용 범위: …
       출처: …
    ② …

    [추천 조치]
    지금 상황에서는 다음과 같이 대응하기를 추천합니다.
    [통제 여부]
    - … (CASE-012, 홍수_039)
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩"
CASES_HEADING = "[비슷한 과거 사례]"
RULES_HEADING = "[관련 규정·지침]"
RECOMMEND_HEADING = "[추천 조치]"
NO_SOURCE_MARK = "(출처 없음)"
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
    """문서 번호 (CASE-012, 홍수_039)."""
    m = _metadata(doc)
    return str(m.get("doc_id") or m.get("case_id") or _get(doc, "id") or "")


def _similarity(doc: Any, with_similarity: bool) -> list[str]:
    sim = _get(doc, "similarity")
    return [f"유사도 {sim:.2f}"] if with_similarity and sim is not None else []


def case_label(doc: Any, with_similarity: bool = True) -> str:
    """사례: `CASE-012 · 비 · 침수심 5cm · 유사도 0.82` (값이 없는 항목은 뺀다)."""
    m = _metadata(doc)
    parts = [case_id(doc)]
    if m.get("precip_type"):
        parts.append(PRECIP_LABELS.get(m["precip_type"], str(m["precip_type"])))
    if m.get("depth_cm") is not None:
        parts.append(f"침수심 {float(m['depth_cm']):g}cm")
    return " · ".join(parts + _similarity(doc, with_similarity))


def rule_kind(doc: Any) -> str:
    """규정 구분: scope의 첫 칸 (법령·공식 지침 | 지역·기관 운영)."""
    return str(_metadata(doc).get("scope") or "").split(" · ", 1)[0].strip()


def rule_label(doc: Any, with_similarity: bool = True) -> str:
    """규정: `홍수_039 · 법령·공식 지침 · 유사도 0.71`."""
    parts = [case_id(doc)] + ([rule_kind(doc)] if rule_kind(doc) else [])
    return " · ".join(parts + _similarity(doc, with_similarity))


def short_source(source: str) -> str:
    """출처 줄이기: `기관 · 제목 | 자료일 … | 대목 | URL | 비고` → `기관 · 제목 · 자료일 … · URL`."""
    parts = [p.strip() for p in (source or "").split(" | ") if p.strip()]
    if not parts:
        return ""
    keep = [parts[0]]
    keep += [p for p in parts[1:] if p.startswith(("자료일", "시행일", "수정일", "공포일", "발표일"))][:1]
    keep += [p for p in parts[1:] if p.startswith("http")][:1]
    return " · ".join(keep)


def format_cases(docs: Sequence[Any]) -> str:
    """[비슷한 과거 사례] 블록. 사례가 없으면 빈 문자열."""
    docs = list(docs)[: len(CIRCLED)]
    if not docs:
        return ""
    lines = [CASES_HEADING]
    for i, doc in enumerate(docs):
        m = _metadata(doc)
        lines.append(f"{CIRCLED[i]} {case_label(doc)}")
        lines.append(f"{CASE_INDENT}상황: {_get(doc, 'content', '')}")
        lines.append(f"{CASE_INDENT}대응: {m.get('response', '')}")
        if short_source(m.get("source", "")):
            lines.append(f"{CASE_INDENT}출처: {short_source(m['source'])}")
    return "\n".join(lines)


def format_rules(rules: Sequence[Any]) -> str:
    """[관련 규정·지침] 블록. 규정이 없으면 빈 문자열."""
    rules = list(rules)[: len(CIRCLED)]
    if not rules:
        return ""
    lines = [RULES_HEADING]
    for i, doc in enumerate(rules):
        m = _metadata(doc)
        scope = str(m.get("scope") or "").split(" · ", 1)
        lines.append(f"{CIRCLED[i]} {rule_label(doc)}")
        lines.append(f"{CASE_INDENT}내용: {_get(doc, 'content', '')}")
        if len(scope) > 1 and scope[1].strip():
            lines.append(f"{CASE_INDENT}적용 범위: {scope[1].strip()}")
        if short_source(m.get("source", "")):
            lines.append(f"{CASE_INDENT}출처: {short_source(m['source'])}")
    return "\n".join(lines)


def unsourced_notice(threshold: float) -> str:
    """출처 없이 만든 추천 조치의 첫 줄."""
    return (f"※ 유사도 {threshold:.2f} 이상인 사례·규정이 없어 출처 없이 만든 일반 권고입니다. "
            "재난상황실 판단을 우선하세요.")


def compose_final_answer(docs: Sequence[Any], recommendation: str, rules: Sequence[Any] = ()) -> str:
    """사례 블록 + 규정 블록 + [추천 조치] 블록."""
    parts = [format_cases(docs), format_rules(rules), f"{RECOMMEND_HEADING}\n{recommendation.strip()}"]
    return "\n\n".join(p for p in parts if p)


def split_final_answer(final_answer: str) -> tuple[str, str]:
    """최종 답변 → (사례·규정 블록, 추천 조치 본문). 형식이 다르면 ("", 전체)."""
    idx = final_answer.find(RECOMMEND_HEADING)
    if idx == -1:
        return "", final_answer.strip()
    return final_answer[:idx].strip(), final_answer[idx + len(RECOMMEND_HEADING):].strip()
