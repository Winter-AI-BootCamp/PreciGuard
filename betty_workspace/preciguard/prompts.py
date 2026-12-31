"""노드별 프롬프트와 메시지 생성 함수.

문구는 시험 실행 뒤 조정할 수 있도록 상수로 둔다.
"""

from __future__ import annotations

from typing import Any, Sequence

from .cases import case_label, rule_label
from .clients import build_user_message

# ---------------------------------------------------------------------------
# ① 비슷한 사례 3건 + 관련 규정·지침 2건 → 추천 조치 생성 (reasoning은 settings.generate_reasoning, 기본 끔)
# ---------------------------------------------------------------------------

GUIDE_INTRO = "지금 상황에서는 다음과 같이 대응하기를 추천합니다."

GUIDE_HEADINGS = ("[통제 여부]", "[즉시 조치]", "[보고·전파]")

# 제목마다 넣을 내용 (프롬프트에 함께 보여준다)
GUIDE_HEADING_MEANINGS = (
    "진입 차단·통제를 할지, 통제 방법, 통제 해제 조건",
    "현장에서 바로 할 작업 (배수, 이물질 제거, 안내 설치, 인력·장비 배치 등)",
    "재난상황실·경찰·소방 등 기관에 하는 보고·전파·요청",
)

GUIDE_NONE_TEXT = "참고할 사례·규정 없음"
GUIDE_NONE_ITEM = f"- {GUIDE_NONE_TEXT}"

GUIDE_SYSTEM = f"""\
너는 재난상황실 관제 보조다. 지하차도 침수 경고가 발생했다. [현재 상황]과 비슷한 [과거 사례]의 대응과
[관련 규정·지침]을 참고해 관리자에게 지금 상황에서 할 조치를 추천한다. 아래 규칙을 반드시 지킨다.

1. 첫 줄은 정확히 다음 문장으로 쓴다: {GUIDE_INTRO}
2. 이어서 아래 세 제목을 순서대로 한 줄에 하나씩 그대로 쓰고, 각 제목 아래에 "- " 목록으로 쓴다.
   제목 줄에는 콜론(:) 같은 다른 글자를 붙이지 않는다.
{chr(10).join(GUIDE_HEADINGS)}
   조치는 뜻이 맞는 제목 아래에만 쓴다.
{chr(10).join(f"   - {h[1:-1]} 제목 아래: {m}" for h, m in zip(GUIDE_HEADINGS, GUIDE_HEADING_MEANINGS))}
3. 과거 사례의 [대응]이나 규정·지침의 [내용]에 나온 조치만 쓴다. 둘 다에 없는 조치, 기준값, 기관은 지어내지 않는다.
   규정·지침의 [적용 범위]를 지킨다. 특정 지역·기관의 운영 기준은 그 지역의 예로만 참고하고, 지금 현장의 의무처럼 쓰지 않는다.
4. 사례마다 상황(수위, 차량·보행자 유무, 설비 고장, 정전 등)이 다르다. 그 사례에만 있던 조건에 대한 조치
   (예: 잠긴 차량 운전자 구조, 정전 시 비상발전기, 설비 고장 시 수동 차단)는 [현재 상황]에 그 조건이 있을 때만 쓴다.
   [현재 상황]에 차량·보행자가 없으면 인명 구조 조치는 쓰지 않는다.
5. 같은 조치는 한 번만 쓰고, 항목 끝에 참고한 사례·규정 번호를 괄호로 모아 쓴다.
   예) - 진입차단설비를 작동한다 (CASE-001, 홍수_039)
6. 어떤 제목 아래 쓸 조치가 하나도 없을 때만, 그 제목 아래에 다음 한 줄만 쓴다: {GUIDE_NONE_ITEM}
7. 현재 상황의 측정값은 [현재 상황]에 주어진 숫자만 쓰고 새로 추정하지 않는다.
8. 위 형식 밖의 설명, 머리말, 맺음말은 쓰지 않는다."""


# 근거로 채택한 사례·규정이 하나도 없을 때 (유사도 기준 미달·색인 비었음): 출처 없이 일반 권고
GUIDE_SYSTEM_UNSOURCED = f"""\
너는 재난상황실 관제 보조다. 지하차도 침수 경고가 발생했다. 참고할 과거 사례나 규정·지침이 없다.
[현재 상황]만 보고 관리자에게 지금 할 수 있는 일반적이고 보수적인 조치를 추천한다. 아래 규칙을 반드시 지킨다.

1. 첫 줄은 정확히 다음 문장으로 쓴다: {GUIDE_INTRO}
2. 이어서 아래 세 제목을 순서대로 한 줄에 하나씩 그대로 쓰고, 각 제목 아래에 "- " 목록으로 쓴다.
   제목 줄에는 콜론(:) 같은 다른 글자를 붙이지 않는다.
{chr(10).join(GUIDE_HEADINGS)}
{chr(10).join(f"   - {h[1:-1]} 제목 아래: {m}" for h, m in zip(GUIDE_HEADINGS, GUIDE_HEADING_MEANINGS))}
3. 근거 문서가 없으므로 사례·규정 번호를 쓰지 않는다. 법령 조항, 기준 수심·수치, 특정 기관·부서 이름, 장비 수량은 지어내지 않는다.
4. [현재 상황]에 있는 조건에 맞는 조치만 쓴다. 차량·보행자가 없으면 인명 구조 조치는 쓰지 않는다.
5. 확실하지 않은 조치는 '현장 확인 후' 같은 조건을 붙인다. 항목은 제목마다 3개 이하로 짧게 쓴다.
6. 어떤 제목 아래 쓸 조치가 하나도 없을 때만, 그 제목 아래에 다음 한 줄만 쓴다: {GUIDE_NONE_ITEM}
7. 현재 상황의 측정값은 [현재 상황]에 주어진 숫자만 쓰고 새로 추정하지 않는다.
8. 위 형식 밖의 설명, 머리말, 맺음말은 쓰지 않는다."""


def format_case_block(doc: Any) -> str:
    """`[CASE-012 · 비 · 유사도 0.82]` + 상황 + 대응."""
    m = doc.metadata if hasattr(doc, "metadata") else doc
    content = doc.content if hasattr(doc, "content") else m.get("situation", "")
    return f"[{case_label(doc)}]\n상황: {content}\n대응: {m.get('response', '')}"


def format_rule_block(doc: Any) -> str:
    """`[홍수_039 · 법령·공식 지침 · 유사도 0.71]` + 내용 + 적용 범위."""
    m = doc.metadata if hasattr(doc, "metadata") else doc
    content = doc.content if hasattr(doc, "content") else m.get("text", "")
    return f"[{rule_label(doc)}]\n내용: {content}\n적용 범위: {m.get('scope', '')}"


def build_guide_messages(situation: str, docs: Sequence[Any], rules: Sequence[Any] = ()) -> list[dict[str, Any]]:
    """RAGNodes.generate의 메시지: 시스템 프롬프트 + [과거 사례] + [관련 규정·지침] + [현재 상황] (이미지 없음).

    사례·규정이 모두 없으면 출처 없는 일반 권고용 프롬프트(GUIDE_SYSTEM_UNSOURCED)와 [현재 상황]만 보낸다.
    """
    if not docs and not rules:
        return [
            {"role": "system", "content": GUIDE_SYSTEM_UNSOURCED},
            {"role": "user", "content": f"[현재 상황]\n{situation}"},
        ]
    cases = "\n\n".join(format_case_block(d) for d in docs) or "(제공된 사례 없음)"
    rule_text = "\n\n".join(format_rule_block(d) for d in rules) or "(제공된 규정 없음)"
    return [
        {"role": "system", "content": GUIDE_SYSTEM},
        {"role": "user", "content": f"[과거 사례]\n{cases}\n\n[관련 규정·지침]\n{rule_text}\n\n[현재 상황]\n{situation}"},
    ]


# ---------------------------------------------------------------------------
# ② 사진·영상 프레임 → 쌓인 물·눈 깊이 추정 (estimate_depth·watch_video, reasoning 끔, JSON 출력)
# ---------------------------------------------------------------------------

DEPTH_SYSTEM = """\
너는 지하차도와 도로 CCTV 사진을 보고 노면 위에 쌓인 물 또는 눈의 깊이를 추정하는 분석기다.
- 비, 진눈깨비: 노면 위에 고인 물의 깊이(침수심)를 추정한다.
- 눈: 노면 위에 쌓인 눈의 깊이(적설)를 추정한다.
연석, 차량 바퀴(승용차 타이어 지름 약 60~70cm), 사람, 차선, 표지판, 난간처럼 크기를 아는 물체와 비교해 cm 단위로 추정한다.
노면에 쌓인 것이 없으면 0 으로 한다. 비교할 물체가 없거나 노면이 잘 보이지 않으면 confidence 를 "낮음"으로 한다.
반드시 아래 JSON 한 개만 출력한다. 다른 글은 쓰지 않는다.
{"depth_cm": 숫자, "confidence": "높음|보통|낮음", "reason": "한 문장"}"""

_DEPTH_TARGET = {"rain": ("비", "물"), "snow": ("눈", "눈"), "mixed": ("진눈깨비", "물")}


def build_depth_messages(
    ptype: str, image: Any, image_name: str | None = None
) -> list[dict[str, Any]]:
    kind, target = _DEPTH_TARGET.get(ptype, ("비", "물"))
    text = f"강수 형태: {kind}\n사진에서 노면 위에 쌓인 {target}의 깊이(cm)를 추정하라."
    return [
        {"role": "system", "content": DEPTH_SYSTEM},
        build_user_message(text, image, image_name),
    ]


# ---------------------------------------------------------------------------
# 영상 감시: 침수가 처음 확인된 시점의 상황 보고 (describe_scene)
# ---------------------------------------------------------------------------

SCENE_HEADINGS = ("[침수 상황]", "[주변 상황]", "[주변 구조물]")

SCENE_SYSTEM = """\
너는 지하차도·도로 CCTV 화면을 보고 재난상황실에 보낼 상황 보고를 쓰는 관제 요원이다.
이 화면은 영상 감시에서 침수가 처음 확인된 시점이다. 아래 세 제목을 그대로 쓰고 그 아래에 한국어로 설명한다.

[침수 상황]
물이 어디까지 차 있는지, 물이 들어오는 방향이나 흐름, 차로·보도가 잠긴 범위를 2~3문장으로 쓴다.
수위와 상승 속도 숫자는 사용자가 준 측정값만 그대로 쓰고, 새로 추정하지 않는다.

[주변 상황]
날씨(비·눈의 세기), 차량·보행자 유무와 위치, 조명·시야 상태를 2~3문장으로 쓴다.

[주변 구조물]
화면에 보이는 구조물을 "- " 목록으로 쓴다 (예: 지하차도 입구, 옹벽, 난간, 진입 차단 시설, 가로등, 배수구, 표지판, 건물).
각 항목에 위치나 상태를 짧게 덧붙인다.

규칙:
- 화면에 보이는 것만 쓴다. 보이지 않거나 불확실하면 "확인 어려움"이라고 쓴다.
- 세 제목 밖의 글(인사, 머리말, 맺음말)은 쓰지 않는다."""

_SCENE_KIND = {"rain": "비", "snow": "눈", "mixed": "진눈깨비"}


def build_scene_messages(ptype: str, image: Any, facts: str) -> list[dict[str, Any]]:
    """처음 확인 시점 프레임 1장 + 측정값으로 상황 보고를 요청한다."""
    text = (
        f"강수 형태: {_SCENE_KIND.get(ptype, '비')}\n"
        f"측정값 (그대로 쓸 것):\n{facts}\n"
        "이 화면의 침수 상황, 주변 상황, 주변 구조물을 설명하라."
    )
    return [
        {"role": "system", "content": SCENE_SYSTEM},
        build_user_message(text, image, "scene.jpg"),
    ]
