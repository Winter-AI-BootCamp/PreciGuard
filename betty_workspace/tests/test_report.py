"""report.py 테스트 (사례 기반 조치 추천 평가)."""

import csv
import json
from datetime import datetime

from preciguard.cases import compose_final_answer
from preciguard.config import NO_EVIDENCE_MESSAGE, Settings
from preciguard.ingest import RetrievedDoc
from preciguard.metrics import RunRecord, RunResult, aggregate, record_from_run
from preciguard.report import (
    NETWORK_NOTE,
    RUN_COLUMNS,
    SCENARIO_COLUMNS,
    settings_public,
    write_report,
)
from preciguard.scoring import Scenario, score_scenario, summarize_quality

SETTINGS = Settings(
    api_key="sk-very-secret",
    chat_base_url="https://secret-host.example.invalid/v1",
    embed_base_url="https://secret-host.example.invalid/v1",
    chat_model="test/chat",
    embed_model="test/embed",
)

S4 = Scenario(
    id="S4", 설명="침수 확인, 하천 범람 우려", 상황={"precip_type": "rain", "scene_report": "하천 범람 우려"},
    기대사례=["CASE-005"], 정답핵심어=["우회"], 기대답변="사전 통제, 우회 안내", 유형="침수 확인",
)
S9 = Scenario(id="S9", 설명="폭설", 상황={"precip_type": "snow"}, 기대사례=["CASE-009"], 정답핵심어=["제설"],
              유형="폭설")
ROUTE = ["retrieve", "generate", "finalize"]


def doc(case_id, sim=0.8):
    return RetrievedDoc(id=case_id, content=f"{case_id} 상황",
                        metadata={"case_id": case_id, "precip_type": "rain", "depth_cm": 5.0,
                                  "response": f"{case_id} 대응", "source": "가상 사례"}, similarity=sim)


def final(cases, recommendation):
    return compose_final_answer([doc(c) for c in cases], recommendation)


def make_records():
    records = []
    for i in (1, 2):
        records.append(RunRecord(
            scenario_id="S4", repeat=i, ok=True, total_time=6.0 + i,
            final_answer=final(["CASE-005", "CASE-004", "CASE-001"], "- 우회도로 안내 (CASE-005)"),
            retrieved=[{"사례": c, "유사도": 0.8} for c in ("CASE-005", "CASE-004", "CASE-001")],
            route=ROUTE, node_seconds={"generate": 5.0, "retrieve": 0.3}, llm_call_count=1,
            gen_ttft_reasoning=0.2, gen_ttft_content=4.0, gen_tokens_per_second=63.0,
            gen_completion_tokens=300, gen_reasoning_tokens=250, gen_finish_reason="stop",
        ))
        records.append(RunRecord(
            scenario_id="S9", repeat=i, ok=True, total_time=5.5,
            final_answer=final(["CASE-009", "CASE-010", "CASE-011"], "- 제설제 살포 (CASE-009)"),
            retrieved=[{"사례": c, "유사도": 0.7} for c in ("CASE-009", "CASE-010", "CASE-011")],
            route=ROUTE, node_seconds={"generate": 4.5, "retrieve": 0.3}, llm_call_count=1,
        ))
    return records


def build(tmp_path, records=None, notes=()):
    records = records or make_records()
    scenarios = [S4, S9]
    scores = [score_scenario(q, records) for q in scenarios]
    quality = summarize_quality(scores, ratio=1.0)
    timing = aggregate(records)
    return write_report(
        tmp_path, settings=SETTINGS, repeats=2, scenarios=scenarios, records=records,
        scores=scores, quality=quality, timing=timing, notes=notes,
        started_at=datetime(2026, 12, 28, 15, 0, 0),
    )


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_files_created(tmp_path):
    paths = build(tmp_path)
    for p in (paths.json, paths.runs_csv, paths.scenarios_csv, paths.markdown):
        assert p.exists()
    assert paths.json.name == "eval_20261228_150000.json"
    assert paths.markdown.name == "eval_20261228_150000_report.md"


def test_no_secrets_anywhere(tmp_path):
    paths = build(tmp_path)
    for p in (paths.json, paths.runs_csv, paths.scenarios_csv, paths.markdown):
        text = p.read_text(encoding="utf-8-sig")
        assert "sk-very-secret" not in text
        assert "secret-host" not in text
    info = settings_public(SETTINGS)
    assert "api_key" not in info and info["top_k"] == 3
    assert "similarity_threshold" not in info and "max_retries" not in info


def test_csv_bom_and_columns(tmp_path):
    paths = build(tmp_path)
    assert paths.runs_csv.read_bytes().startswith(b"\xef\xbb\xbf")
    runs = read_csv(paths.runs_csv)
    assert list(runs[0].keys()) == RUN_COLUMNS and "retry_count" not in RUN_COLUMNS
    assert len(runs) == 4
    assert runs[0]["route"] == "retrieve > generate > finalize"

    scenarios = read_csv(paths.scenarios_csv)
    assert list(scenarios[0].keys()) == SCENARIO_COLUMNS
    s4 = scenarios[0]
    assert s4["상황설명"] == "침수 확인, 하천 범람 우려"
    assert s4["기대사례"] == "CASE-005"
    assert s4["검색사례_1회차"] == "CASE-005, CASE-004, CASE-001"
    assert s4["자동판정"] == "정답" and s4["검색적중"] == "적중" and s4["답변형식"] == "정상"
    assert s4["정답회차"] == "2/2"
    assert s4["사람확인"] == ""


def test_json_content(tmp_path):
    data = json.loads(build(tmp_path).json.read_text(encoding="utf-8"))
    assert data["note"] == NETWORK_NOTE
    assert data["settings"]["chat_model"] == "test/chat"
    assert data["settings"]["generate_reasoning"] is False
    assert data["quality"]["correct"] == 2 and data["quality"]["retrieval_hits"] == 2
    assert len(data["runs"]) == 4
    assert data["timing"]["runs"] == 4


def test_markdown_content(tmp_path):
    md = build(tmp_path, notes=["비고 한 줄"]).markdown.read_text(encoding="utf-8")
    assert NETWORK_NOTE in md
    assert "사례 기반 조치 추천" in md and "실행 범위: retrieve → generate → finalize" in md
    for goal in ("G1", "G2", "G3", "G4", "G5", "G6"):
        assert f"| {goal} " in md
    assert "| G1 조치 추천 정확도 |" in md and "2/2 | ✅ 충족" in md
    assert "| G2 사례 검색 적중 |" in md and "상위 3건" in md
    assert "검색 사례 수(top_k)=3" in md and "생성 reasoning=아니오" in md
    assert "| generate |" in md
    assert "| CASE-005, CASE-004, CASE-001 |" in md
    assert "## 비고" in md and "비고 한 줄" in md


def test_markdown_shows_wrong_and_failures(tmp_path):
    records = make_records()
    records[0].retrieved = [{"사례": "CASE-001", "유사도": 0.8}]  # 기대 사례(CASE-005) 놓침
    records[1].ok = False
    records[1].error = "generate: TimeoutError"
    md = build(tmp_path, records=records).markdown.read_text(encoding="utf-8")
    assert "**오답**" in md
    assert "오답: S4, S9" in md
    assert "기대 사례 없음: CASE-005" in md
    assert "G4 실행 성공 | 전 실행 오류 없음 | 3/4 | ❌ 미달" in md


# ---------------------------------------------------------------------------
# scripts/evaluate.py: 가짜 그래프로 전체 흐름 확인
# ---------------------------------------------------------------------------


def test_run_evaluation_with_fake_graph(tmp_path):
    from scripts.evaluate import estimate, print_summary, run_evaluation

    def fake_runner(app, scenario):
        cases = ["CASE-009"] if scenario.상황["precip_type"] == "snow" else ["CASE-005"]
        rec_text = "- 제설 (CASE-009)" if cases == ["CASE-009"] else "- 우회 (CASE-005)"
        state = {"final_answer": final(cases, rec_text), "no_evidence": False,
                 "documents": [doc(c) for c in cases], "route": ROUTE,
                 "timings": [{"node": "generate", "seconds": 5.0}],
                 "llm_calls": [{"node": "generate", "ttft_content": 4.0, "tokens_per_second": 60.0}]}
        return RunResult(state, 6.0)

    logs = []
    result = run_evaluation(None, [S4, S9], settings=SETTINGS, repeats=2, out_dir=tmp_path,
                            warmup=1, log=logs.append, runner=fake_runner)
    assert len(result.records) == 4
    assert result.quality["correct"] == 2
    assert result.timing["p95_met"] is True
    assert result.paths.markdown.exists()
    assert any("워밍업" in line for line in logs)
    assert sum("✅ 정답" in line for line in logs) == 4
    assert any("[CASE-005]" in line for line in logs)  # 진행 로그에 검색 사례
    print_summary(result, log=logs.append)
    assert any(line.startswith("G1 정확도") for line in logs)
    assert any(line.startswith("G2 검색 적중") for line in logs)
    assert estimate([S4, S9], 5, 1) == (11, 11, 99.0)  # 실행당 LLM 1회 (generate)


def test_run_evaluation_no_cases_is_wrong(tmp_path):
    from scripts.evaluate import run_evaluation

    def runner(app, scenario):
        return RunResult({"final_answer": NO_EVIDENCE_MESSAGE, "no_evidence": True,
                          "route": ["retrieve", "guide_fallback"]}, 1.0)

    result = run_evaluation(None, [S4], settings=SETTINGS, repeats=1, out_dir=tmp_path,
                            log=lambda s: None, runner=runner)
    assert result.quality["correct"] == 0 and result.quality["wrong"] == ["S4"]


def test_run_evaluation_interrupt_saves_partial(tmp_path):
    from scripts.evaluate import run_evaluation

    calls = {"n": 0}

    def runner(app, scenario):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return RunResult({"final_answer": final(["CASE-005"], "- 우회"), "route": []}, 5.0)

    result = run_evaluation(None, [S4, S9], settings=SETTINGS, repeats=2, out_dir=tmp_path,
                            log=lambda s: None, runner=runner)
    assert result.interrupted
    assert len(result.records) == 2
    assert "중단된 평가" in result.paths.markdown.read_text(encoding="utf-8")


def test_run_scenario_with_guide_graph():
    """scenario_state → build_guide_graph → RunResult가 실제 노드·분기로 이어지는지 (NPU·검색은 가짜)."""
    from preciguard.clients import ChatResult
    from preciguard.config import WeatherSettings
    from preciguard.nodes import RAGNodes
    from preciguard.weather_graph import build_guide_graph
    from preciguard.weather_nodes import WeatherNodes
    from scripts.evaluate import run_scenario, scenario_state

    class Chat:
        def complete(self, messages, **kwargs):
            raise AssertionError("평가 그래프는 generate(stream)만 부른다")

        def stream(self, messages, **kwargs):  # generate
            self.user = messages[1]["content"]
            return ChatResult(content="지금 상황에서는 다음과 같이 대응하기를 추천합니다.\n[통제 여부]\n- 우회도로 안내 (CASE-005)",
                              finish_reason="stop", t_start=0.0, t_end=2.0)

    class Retriever:
        def __init__(self):
            self.calls = []

        def search_many(self, queries, top_k=None, precip_type=None):
            self.calls.append((queries, top_k, precip_type))
            return [doc("CASE-005", 0.9), doc("CASE-001", 0.6), doc("CASE-004", 0.5)]

    chat, retriever = Chat(), Retriever()
    app = build_guide_graph(WeatherNodes(None, chat, SETTINGS, WeatherSettings(api_key="evaluation")),
                            RAGNodes(chat, retriever, SETTINGS))
    state = scenario_state(S4)
    assert state["alert"] is True and state["precip_type"] == "rain" and state["question"] == ""
    run = run_scenario(app, S4)
    assert run.ok and run.state["route"] == ROUTE
    assert retriever.calls == [(["하천 범람 우려"], 3, "rain")]  # 제목 없는 상황 보고는 전체를 검색 문장으로
    assert "[상황 보고]\n하천 범람 우려" in chat.user
    rec = record_from_run(run, S4.id, 1)
    assert [d["사례"] for d in rec.retrieved] == ["CASE-005", "CASE-001", "CASE-004"]
    assert score_scenario(S4, [rec]).correct is True
