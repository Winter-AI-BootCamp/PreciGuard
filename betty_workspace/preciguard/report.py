"""평가 결과 저장: JSON(전체 기록), CSV 2개(실행별·시나리오별), Markdown 요약 보고서.

- CSV는 엑셀에서 한글이 깨지지 않도록 utf-8-sig로 저장한다.
- API 키와 endpoint URL은 어떤 파일에도 넣지 않는다 (settings_public 참고).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from .config import Settings
from .metrics import RunRecord
from .scoring import Scenario, ScenarioScore

NETWORK_NOTE = "모든 시간 측정값은 클라이언트에서 잰 값으로, 네트워크 시간이 포함되어 있다."

RUN_COLUMNS = [
    "scenario_id", "repeat", "ok", "total_time", "gen_total_time",
    "gen_ttft_reasoning", "gen_ttft_content", "gen_tokens_per_second",
    "gen_completion_tokens", "gen_reasoning_tokens", "gen_finish_reason",
    "llm_call_count", "top_similarity", "no_evidence", "route", "error",
]

SCENARIO_COLUMNS = [
    "scenario_id", "유형", "상황설명", "기대답변", "기대사례", "검색사례_1회차", "답변_1회차",
    "자동판정", "검색적중", "빠진사례", "빠진핵심어", "답변형식",
    "회차일치", "정답회차", "p95_전체시간", "판정사유", "사람확인", "메모",
]


@dataclass
class ReportPaths:
    json: Path
    runs_csv: Path
    scenarios_csv: Path
    markdown: Path


def settings_public(settings: Settings) -> dict[str, Any]:
    """보고서에 남길 설정값 (키·URL 제외)."""
    return {
        "chat_model": settings.chat_model,
        "generate_model": settings.generate_model,
        "embed_model": settings.embed_model,
        "top_k": settings.top_k,
        "generate_max_tokens": settings.generate_max_tokens,
        "generate_reasoning": settings.generate_reasoning,
        "aux_max_tokens": settings.aux_max_tokens,
        "request_timeout": settings.request_timeout,
    }


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "예" if value else "아니오"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _mark(passed: bool | None) -> str:
    return "✅ 충족" if passed else "❌ 미달"


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


def run_rows(records: Sequence[RunRecord]) -> list[dict[str, Any]]:
    rows = []
    for r in records:
        d = r.to_dict()
        row = {c: d.get(c) for c in RUN_COLUMNS}
        row["route"] = " > ".join(r.route)
        rows.append(row)
    return rows


def scenario_rows(
    scenarios: Sequence[Scenario], scores: Sequence[ScenarioScore], timing: dict[str, Any]
) -> list[dict[str, Any]]:
    by_id = {s.scenario_id: s for s in scores}
    per_q = timing.get("per_scenario", {})
    rows = []
    for q in scenarios:
        s = by_id.get(q.id)
        if s is None:
            continue
        p95 = per_q.get(q.id, {}).get("total_time", {}).get("p95")
        rows.append(
            {
                "scenario_id": q.id,
                "유형": q.유형,
                "상황설명": q.설명,
                "기대답변": q.기대답변,
                "기대사례": ", ".join(q.기대사례),
                "검색사례_1회차": ", ".join(s.first.retrieved),
                "답변_1회차": s.first_answer,
                "자동판정": "정답" if s.correct else "오답",
                "검색적중": "적중" if s.retrieval_hit else "놓침",
                "빠진사례": ", ".join(s.first.missing_cases),
                "빠진핵심어": ", ".join(s.first.missing_keywords),
                "답변형식": "-" if s.format_ok is None else ("정상" if s.format_ok else "이상"),
                "회차일치": "일치" if s.consistent else "불일치",
                "정답회차": f"{s.correct_runs}/{s.total_runs}",
                "p95_전체시간": None if p95 is None else round(p95, 3),
                "판정사유": s.first.reason,
                "사람확인": "",
                "메모": q.메모,
            }
        )
    return rows


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def render_markdown(
    *,
    started_at: str,
    settings_info: dict[str, Any],
    repeats: int,
    quality: dict[str, Any],
    timing: dict[str, Any],
    scores: Sequence[ScenarioScore],
    scenarios: Sequence[Scenario],
    notes: Sequence[str] = (),
) -> str:
    t = timing["total_time"]
    g4 = timing["runs"] > 0 and timing["failures"] == 0
    g6 = timing["gen_ttft_content"]["count"] > 0 and timing["gen_tokens_per_second"]["count"] > 0
    q_by_id = {q.id: q for q in scenarios}

    lines = [
        "# 평가 보고서: 날씨 경고 사례 기반 조치 추천 (LangGraph RAG + RNGD)",
        "",
        f"- 실행 시각: {started_at}",
        f"- 시험 시나리오 {quality['scenarios']}개 × {repeats}회 = 조치 추천 그래프 실행 {timing['runs']}회",
        "- 실행 범위: retrieve → generate → finalize | guide_fallback "
        "(기상청 조회·영상 감시는 시나리오의 상황 값으로 대신함)",
        "- 검색 대상: 침수 사례 색인(flood_cases). 사례는 시연용 가상 사례다.",
        f"- 생성 모델: `{settings_info.get('generate_model') or settings_info.get('chat_model')}` "
        f"/ 임베딩: `{settings_info.get('embed_model')}`",
        f"- 설정: 검색 사례 수(top_k)={settings_info.get('top_k')}, 생성 max_tokens={settings_info.get('generate_max_tokens')}, "
        f"생성 reasoning={_fmt(settings_info.get('generate_reasoning'))}",
        f"- **{NETWORK_NOTE}**",
        "",
        "## 합격 기준",
        "",
        "| 목표 | 기준 | 결과 | 판정 |",
        "|---|---|---|---|",
        f"| G1 조치 추천 정확도 | {quality['scenarios']}개 중 {quality['pass_count']}개 이상 기대 사례 검색·핵심어·형식 정상 | "
        f"{quality['correct']}/{quality['scenarios']} | {_mark(quality['G1_pass'])} |",
        f"| G2 사례 검색 적중 | {quality['scenarios']}개 중 {quality['pass_count']}개 이상 기대 사례가 상위 {settings_info.get('top_k')}건 안 | "
        f"{quality['retrieval_hits']}/{quality['scenarios']} | {_mark(quality['G2_pass'])} |",
        f"| G3 답변 형식 | 답변 100% 사례 번호·상황·대응 표시 + 추천 조치 | "
        f"{quality['format_ok']}/{quality['format_checked']} | {_mark(quality['G3_pass'])} |",
        f"| G4 실행 성공 | 전 실행 오류 없음 | {timing['successes']}/{timing['runs']} | {_mark(g4)} |",
        f"| G5 응답 시간 | 그래프 전체 시간 p95 ≤ {timing['p95_target']:.0f}초 | p95 {_fmt(t['p95'])}s | {_mark(timing['p95_met'])} |",
        f"| G6 추가 측정 | 첫 토큰 시간·초당 토큰 수 측정 | 아래 표 | {'✅ 측정함' if g6 else '❌ 측정 안 됨'} |",
        "",
        "G1~G3은 자동 채점 결과다. 시나리오별 CSV의 `사람확인` 칸으로 최종 확인한다.",
        "",
        "## 응답 시간 (성공한 실행 기준, 초)",
        "",
        "| 항목 | 평균 | p50 | p95 | 최대 |",
        "|---|---|---|---|---|",
    ]
    for label, key in (
        ("그래프 전체 시간", "total_time"),
        ("첫 토큰 시간 (reasoning)", "gen_ttft_reasoning"),
        ("첫 토큰 시간 (답변)", "gen_ttft_content"),
    ):
        s = timing[key]
        lines.append(f"| {label} | {_fmt(s['mean'])} | {_fmt(s['p50'])} | {_fmt(s['p95'])} | {_fmt(s['max'])} |")
    tps = timing["gen_tokens_per_second"]
    rtok = timing["gen_reasoning_tokens"]
    lines += [
        f"| 초당 토큰 수 (tok/s) | {_fmt(tps['mean'], 1)} | {_fmt(tps['p50'], 1)} | {_fmt(tps['p95'], 1)} | {_fmt(tps['max'], 1)} |",
        f"| reasoning 토큰 수 | {_fmt(rtok['mean'], 0)} | {_fmt(rtok['p50'], 0)} | {_fmt(rtok['p95'], 0)} | {_fmt(rtok['max'], 0)} |",
        "",
        "첫 토큰 시간은 추천 생성(generate) 호출 시작부터 잰 값이다. 초당 토큰 수는 reasoning 토큰을 포함한다.",
        "",
        "## 노드별 평균 시간 (실행 1회당, 초)",
        "",
        "| 노드 | 평균 시간 |",
        "|---|---|",
    ]
    lines += [f"| {node} | {sec:.3f} |" for node, sec in timing["node_mean_seconds"].items()]
    lines += [
        "",
        f"실행 1회당 LLM 호출 평균 {_fmt(timing['llm_calls_per_run']['mean'])}회.",
        "",
        "## 시나리오별 결과",
        "",
        "| 시나리오 | 유형 | 판정 | 검색 사례 | 정답 회차 | 회차 일치 | p95 (s) | 사유 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    per_q = timing.get("per_scenario", {})
    for s in scores:
        q = q_by_id.get(s.scenario_id)
        p95 = per_q.get(s.scenario_id, {}).get("total_time", {}).get("p95")
        lines.append(
            f"| {s.scenario_id} | {q.유형 if q else ''} | {'정답' if s.correct else '**오답**'} | "
            f"{', '.join(s.first.retrieved) or '-'} | {s.correct_runs}/{s.total_runs} | "
            f"{'일치' if s.consistent else '**불일치**'} | {_fmt(p95)} | {s.first.reason or '-'} |"
        )
    if quality["wrong"]:
        lines += ["", "오답: " + ", ".join(quality["wrong"])]
    if quality["inconsistent"]:
        lines += ["", "회차 간 불일치: " + ", ".join(quality["inconsistent"])]
    if notes:
        lines += ["", "## 비고", ""] + [f"- {n}" for n in notes]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 저장
# ---------------------------------------------------------------------------


def write_report(
    out_dir: Path,
    *,
    settings: Settings,
    repeats: int,
    scenarios: Sequence[Scenario],
    records: Sequence[RunRecord],
    scores: Sequence[ScenarioScore],
    quality: dict[str, Any],
    timing: dict[str, Any],
    notes: Sequence[str] = (),
    started_at: datetime | None = None,
    stem: str | None = None,
) -> ReportPaths:
    """결과 파일 4개를 out_dir에 저장하고 경로를 돌려준다."""
    started_at = started_at or datetime.now()
    stem = stem or f"eval_{started_at:%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = ReportPaths(
        json=out_dir / f"{stem}.json",
        runs_csv=out_dir / f"{stem}_runs.csv",
        scenarios_csv=out_dir / f"{stem}_scenarios.csv",
        markdown=out_dir / f"{stem}_report.md",
    )
    info = settings_public(settings)
    started = started_at.isoformat(timespec="seconds")

    paths.json.write_text(
        json.dumps(
            {
                "started_at": started,
                "note": NETWORK_NOTE,
                "settings": info,
                "repeats": repeats,
                "quality": quality,
                "timing": timing,
                "scores": [s.to_dict() for s in scores],
                "runs": [r.to_dict() for r in records],
                "notes": list(notes),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_csv(paths.runs_csv, RUN_COLUMNS, run_rows(records))
    write_csv(paths.scenarios_csv, SCENARIO_COLUMNS, scenario_rows(scenarios, scores, timing))
    paths.markdown.write_text(
        render_markdown(
            started_at=started,
            settings_info=info,
            repeats=repeats,
            quality=quality,
            timing=timing,
            scores=scores,
            scenarios=scenarios,
            notes=notes,
        ),
        encoding="utf-8",
    )
    return paths
