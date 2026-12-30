"""평가 CLI: 날씨 경고 시나리오 × N회 → 사례 기반 조치 추천 채점·통계 → results/에 보고서 4개 저장.

실행: betty_workspace 폴더에서
    uv run python -m scripts.evaluate                    # 전체 시나리오 × 5회 (본 평가)
    uv run python -m scripts.evaluate --repeats 1        # 전체 시나리오 × 1회 (시험 실행)
    uv run python -m scripts.evaluate --ids S1,S2,S3     # 일부 시나리오만
    uv run python -m scripts.evaluate --top-k 5          # 설정을 바꿔 실험
    uv run python -m scripts.evaluate --no-reasoning     # generate reasoning 끄고 실험

시나리오(data/scenarios.json)는 영상 감시까지 끝난 상황을 State 값으로 갖고 있다.
날씨 그래프의 조치 추천 부분(build_guide_graph: retrieve → generate → finalize | guide_fallback)만
실행한다. 검색 대상은 침수 사례 색인(flood_cases, scripts/build_case_index.py로 만듦)이다.
기상청 조회·영상 감시는 실제 API·영상이 필요해 평가에서 빼고, 단위 테스트로 확인한다.

오류가 나도 멈추지 않고 실패로 기록한다. Ctrl+C로 중단하면 그때까지의 결과를 저장한다.
시간은 모두 네트워크 시간이 포함된 값이다.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

from preciguard.clients import ChatClient, EmbeddingClient
from preciguard.config import RESULTS_DIR, SCENARIOS_PATH, Settings, WeatherSettings, load_settings
from preciguard.ingest import Retriever, get_collection
from preciguard.metrics import RunRecord, RunResult, aggregate, record_from_run
from preciguard.nodes import RAGNodes
from preciguard.report import ReportPaths, write_report
from preciguard.scoring import Scenario, load_scenarios, score_run, score_scenario, summarize_quality
from preciguard.state import initial_weather_state
from preciguard import tracing
from preciguard.weather_graph import build_guide_graph, invoke_traced
from preciguard.weather_nodes import WeatherNodes

# 예상 시간 계산용 추정값: 사례 검색 + 추천 생성 약 9초
EST_SECONDS_PER_RUN = 9.0
LLM_CALLS_PER_RUN = 1  # generate (검색 문장은 상황 보고에서 코드로 만든다)

# 평가용 측정 시각 (State의 checked_at). 조치 추천 내용에는 쓰이지 않는다.
EVAL_CHECKED_AT = datetime(2026, 7, 15, 14, 0)


@dataclass
class EvaluationResult:
    records: list[RunRecord]
    paths: ReportPaths | None
    quality: dict[str, Any] | None
    timing: dict[str, Any] | None
    interrupted: bool


def scenario_state(scenario: Scenario, checked_at: datetime = EVAL_CHECKED_AT) -> dict[str, Any]:
    """시나리오의 상황 값을 넣은 시작 State. 경고 상황이 기본(alert=True)이고 상황 값이 덮어쓴다."""
    state = initial_weather_state(checked_at)
    state["alert"] = True
    state.update(scenario.상황)
    return state


def run_scenario(
    app: Any, scenario: Scenario, clock: Callable[[], float] = time.perf_counter
) -> RunResult:
    """시나리오 하나를 조치 추천 그래프로 실행하고 최종 State와 전체 시간을 돌려준다."""
    t0 = clock()
    final = invoke_traced(app, scenario_state(scenario), trace_name="evaluate-flood-guide",
                          metadata={"feature": "evaluation", "scenario": scenario.id})
    return RunResult(state=final, total_time=clock() - t0)


def build_eval_graph(settings: Settings) -> Any:
    """실제 RNGD 채팅·임베딩 클라이언트와 Chroma 사례 검색기를 연결한 조치 추천 그래프."""
    chat = ChatClient(settings)
    weather_nodes = WeatherNodes(None, chat, settings, WeatherSettings(api_key="evaluation"))
    retriever = Retriever(EmbeddingClient(settings), get_collection(), top_k=settings.top_k)
    return build_guide_graph(weather_nodes, RAGNodes(chat, retriever, settings))


def estimate(scenarios: Sequence[Scenario], repeats: int, warmup: int) -> tuple[int, int, float]:
    """(그래프 실행 수, LLM 호출 수, 예상 초)."""
    runs = len(scenarios) * repeats + warmup
    return runs, runs * LLM_CALLS_PER_RUN, runs * EST_SECONDS_PER_RUN


def run_evaluation(
    app: Any,
    scenarios: Sequence[Scenario],
    *,
    settings: Settings,
    repeats: int,
    out_dir: Path,
    warmup: int = 0,
    notes: Sequence[str] = (),
    log: Callable[[str], None] = print,
    runner: Callable[[Any, Scenario], RunResult] = run_scenario,
) -> EvaluationResult:
    started_at = datetime.now()
    records: list[RunRecord] = []
    interrupted = False

    try:
        for i in range(warmup):
            sc = scenarios[i % len(scenarios)]
            r = runner(app, sc)
            log(f"[워밍업 {i + 1}/{warmup}] {sc.id} {r.total_time:.1f}s (기록 안 함)")

        total = len(scenarios) * repeats
        done = 0
        for sc in scenarios:
            for rep in range(1, repeats + 1):
                run = runner(app, sc)
                rec = record_from_run(run, sc.id, rep)
                records.append(rec)
                done += 1
                if not rec.ok:
                    status = f"❌ 오류 {rec.error}"
                else:
                    s = score_run(sc, rec)
                    status = "정답" if s.correct else f"오답 ({s.reason})"
                    status = ("✅ " if s.correct else "⚠️ ") + status
                cases = ",".join(str(d.get("사례")) for d in rec.retrieved)
                log(f"[{done}/{total}] {sc.id} {rep}/{repeats} {rec.total_time:5.1f}s [{cases}] {status}")
    except KeyboardInterrupt:
        interrupted = True
        log(f"\n중단됨: 지금까지 {len(records)}회 결과를 저장합니다.")

    if not records:
        return EvaluationResult(records, None, None, None, interrupted)

    done_ids = {r.scenario_id for r in records}
    scored = [sc for sc in scenarios if sc.id in done_ids]
    scores = [score_scenario(sc, records) for sc in scored]
    quality = summarize_quality(scores)
    timing = aggregate(records)
    all_notes = list(notes)
    if interrupted:
        all_notes.append(f"중단된 평가: 계획 {len(scenarios) * repeats}회 중 {len(records)}회만 실행됨")
    paths = write_report(
        out_dir,
        settings=settings,
        repeats=repeats,
        scenarios=scored,
        records=records,
        scores=scores,
        quality=quality,
        timing=timing,
        notes=all_notes,
        started_at=started_at,
    )
    return EvaluationResult(records, paths, quality, timing, interrupted)


def print_summary(result: EvaluationResult, log: Callable[[str], None] = print) -> None:
    q, t = result.quality, result.timing
    if q is None or t is None:
        log("실행된 결과가 없습니다.")
        return
    tt = t["total_time"]
    log("\n" + "=" * 60)
    log(f"G1 정확도     : {q['correct']}/{q['scenarios']} (기준 {q['pass_count']}) {'✅' if q['G1_pass'] else '❌'}")
    log(f"G2 검색 적중  : {q['retrieval_hits']}/{q['scenarios']} (기준 {q['pass_count']}) {'✅' if q['G2_pass'] else '❌'}")
    log(f"G3 답변 형식  : {q['format_ok']}/{q['format_checked']} {'✅' if q['G3_pass'] else '❌'}")
    log(f"G4 실행 성공  : {t['successes']}/{t['runs']} {'✅' if t['failures'] == 0 else '❌'}")
    p95 = "-" if tt["p95"] is None else f"{tt['p95']:.2f}s"
    log(f"G5 p95        : {p95} (목표 {t['p95_target']:.0f}s) {'✅' if t['p95_met'] else '❌'}")
    ttft = t["gen_ttft_content"]["mean"]
    tps = t["gen_tokens_per_second"]["mean"]
    log(
        "G6 추가 측정  : 추천 첫 토큰 평균 "
        + ("-" if ttft is None else f"{ttft:.2f}s")
        + ", 초당 토큰 평균 "
        + ("-" if tps is None else f"{tps:.1f}")
    )
    if q["wrong"]:
        log("오답: " + ", ".join(q["wrong"]))
    if q["inconsistent"]:
        log("회차 불일치: " + ", ".join(q["inconsistent"]))
    log("측정값은 네트워크 시간이 포함된 값입니다.")
    if result.paths:
        log(f"\n보고서: {result.paths.markdown.name} 외 3개 → {result.paths.markdown.parent}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="날씨 경고 시나리오로 사례 기반 조치 추천을 평가한다.")
    p.add_argument("--repeats", type=int, default=5, help="시나리오별 반복 횟수 (기본 5)")
    p.add_argument("--ids", help="실행할 시나리오 id (쉼표 구분, 예: S1,S2,S3)")
    p.add_argument("--warmup", type=int, default=0, help="측정 전 기록하지 않는 실행 횟수")
    p.add_argument("--scenarios", type=Path, default=SCENARIOS_PATH, help="시험 시나리오 JSON")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR, help="결과 저장 폴더")
    p.add_argument("--top-k", type=int, help="검색 사례 수 덮어쓰기 (기본 3)")
    p.add_argument("--no-reasoning", action="store_true", help="generate 노드 reasoning 끄기")
    p.add_argument("--note", action="append", default=[], help="보고서 비고 (여러 번 가능)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    scenarios = load_scenarios(args.scenarios)
    if args.ids:
        wanted = [s.strip() for s in args.ids.split(",") if s.strip()]
        unknown = set(wanted) - {sc.id for sc in scenarios}
        if unknown:
            print(f"없는 시나리오 id: {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2
        scenarios = [sc for sc in scenarios if sc.id in wanted]

    if get_collection().count() == 0:
        print("사례 색인이 비어 있습니다. 먼저 `uv run python -m scripts.build_case_index`를 실행하세요.",
              file=sys.stderr)
        return 2

    overrides: dict[str, Any] = {}
    if args.top_k is not None:
        overrides["top_k"] = args.top_k
    if args.no_reasoning:
        overrides["generate_reasoning"] = False
    settings = load_settings(**overrides)

    runs, min_calls, seconds = estimate(scenarios, args.repeats, args.warmup)
    print(f"시험 시나리오 {len(scenarios)}개 × {args.repeats}회 (+워밍업 {args.warmup}회) = 그래프 {runs}회")
    print(f"예상 LLM 호출: 약 {min_calls}회, 예상 시간 약 {seconds / 60:.0f}분")
    print(
        f"설정: 검색 사례 수 {settings.top_k}, 생성 max_tokens {settings.generate_max_tokens}, "
        f"생성 reasoning {'켬' if settings.generate_reasoning else '끔'}\n"
    )

    app = build_eval_graph(settings)
    t0 = time.perf_counter()
    result = run_evaluation(
        app,
        scenarios,
        settings=settings,
        repeats=args.repeats,
        out_dir=args.out_dir,
        warmup=args.warmup,
        notes=args.note,
    )
    tracing.flush()  # 짧게 끝나는 스크립트: 쌓인 trace를 보내고 끝낸다
    print(f"\n총 소요 {(time.perf_counter() - t0) / 60:.1f}분")
    print_summary(result)
    return 130 if result.interrupted else 0


if __name__ == "__main__":
    sys.exit(main())
