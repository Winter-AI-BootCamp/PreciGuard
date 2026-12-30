"""현재 상황 → 사례 검색 문장·추천 생성용 상황 설명 (LLM 호출 없이 코드로 만든다).

- case_query:     retrieve가 쓰는 검색 문장. 상황 보고(describe_scene)의 [침수 상황] + [주변 상황]을 그대로 쓴다.
                  사례에도 상황 문장이 저장되어 있어 상황끼리 비교한다.
                  상황 보고가 없으면(영상에서 침수 미확인) 측정값으로 사례와 비슷한 문장을 만든다.
- situation_text: generate에 넘기는 현재 상황 설명 (관측·경고 원인·영상 감시 결과·상황 보고 전체).
"""

from __future__ import annotations

import re
from typing import Any, Mapping

from .prompts import SCENE_HEADINGS
from .weather import describe_observation

# 검색에 쓰는 상황 보고 부분. [주변 구조물]은 단어 목록이라 검색을 흐려서 뺀다.
QUERY_SECTIONS = SCENE_HEADINGS[:2]  # ("[침수 상황]", "[주변 상황]")

# NPU 설명 실패 시 기본 상황 보고(weather_nodes.template_scene_report)의 빈 칸 표시
_UNKNOWN = "확인 어려움"


def situation_summary(state: Mapping[str, Any]) -> str:
    """짧은 상황 요약: 관측값 + (있으면) 영상 측정 수위·상승 속도."""
    text = describe_observation(
        state.get("precip_type", "none"), state.get("rn1_mm", 0.0), state.get("snow_cm", 0.0)
    )
    depth, rate = state.get("video_depth_cm"), state.get("video_rate_cm_per_min")
    if depth is not None:
        text += f", 영상 측정 침수심 약 {depth:.1f}cm"
        if rate is not None:
            text += f" (분당 {rate:+.1f}cm)"
    return text


def scene_sections(report: str) -> dict[str, str]:
    """상황 보고 → {제목: 본문}. 제목이 없으면 빈 dict."""
    pattern = "(" + "|".join(re.escape(h) for h in SCENE_HEADINGS) + ")"
    parts = re.split(pattern, report or "")
    sections: dict[str, str] = {}
    for i in range(1, len(parts) - 1, 2):
        sections[parts[i]] = parts[i + 1].strip()
    return sections


def _one_line(text: str) -> str:
    return " ".join(line.strip() for line in text.splitlines() if line.strip())


def unconfirmed_query(state: Mapping[str, Any]) -> str:
    """상황 보고가 없을 때(영상 침수 미확인 등) 측정값으로 만든 사례 형식 문장."""
    text = describe_observation(
        state.get("precip_type", "none"), state.get("rn1_mm", 0.0), state.get("snow_cm", 0.0)
    ) + "."
    depth = state.get("video_depth_cm")
    if depth is not None:
        text += f" 지하차도에 물이 얕게 고여 있음(영상 측정 약 {depth:.1f}cm)"
    else:
        text += " 지하차도에 물이 고이기 시작함"
    if state.get("video_status") and not state.get("video_confirmed"):
        text += ", 영상에서 침수는 확인되지 않음"
    return text + "."


def case_query(state: Mapping[str, Any]) -> str:
    """사례 검색 문장: 상황 보고의 [침수 상황] + [주변 상황] (한 줄로).

    '확인 어려움'으로 시작하는 칸(NPU 설명 실패)은 뺀다. 제목이 하나도 없으면 상황 보고 전체,
    상황 보고가 없으면 unconfirmed_query.
    """
    report = (state.get("scene_report") or "").strip()
    if not report:
        return unconfirmed_query(state)
    sections = scene_sections(report)
    if not sections:
        return _one_line(report)
    parts = [sections.get(h, "") for h in QUERY_SECTIONS]
    parts = [_one_line(p) for p in parts if p and not p.startswith(_UNKNOWN)]
    return " ".join(parts) or unconfirmed_query(state)


def situation_text(state: Mapping[str, Any]) -> str:
    """generate에 넘길 현재 상황 설명."""
    lines = [f"[상황] {situation_summary(state)}"]
    if state.get("alert_reason"):
        lines.append(f"[경고 원인] {state['alert_reason']}")
    if state.get("video_confirmed"):
        lines.append("[영상 감시] 침수 확인")
    elif state.get("video_status"):
        lines.append(f"[영상 감시] 침수 확인 안 됨 ({state.get('video_note') or state['video_status']})")
    if state.get("scene_report"):
        lines.append(f"[상황 보고]\n{state['scene_report']}")
    return "\n".join(lines)
