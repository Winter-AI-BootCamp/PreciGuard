# PRD: 지하차도 침수·폭설 감시 날씨 그래프 + 사례·규정 RAG

- 작성일: 2026-12-31 (이미 구현된 현재 시스템을 기록하는 PRD)
- 상태: 구현 완료, 기록용 기준 문서
- 이전 PRD: [prd-langgraph-rag.md](prd-langgraph-rag.md) (질문 답변용 RAG, 폐기됨)
- 작업 목록: [tasks-prd-weather-graph.md](tasks-prd-weather-graph.md)

## 1. 개요

PreciGuard는 지하차도의 침수와 폭설을 자동으로 감시한다. 기상청 관측값과 CCTV 사진·영상을 FuriosaAI RNGD NPU로 판정해 경고를 내고, 경고가 나면 비슷한 실제 사례와 관련 규정·지침을 찾아 관리자에게 조치를 추천한다. 모든 단계는 LangGraph 그래프 하나(`preciguard/weather_graph.py`)로 이어진다.

해결할 문제: 사람이 날씨와 CCTV를 계속 보고 있지 않아도 위험을 빨리 알아채고, 경고가 났을 때 무엇을 해야 하는지 근거와 함께 바로 알려 준다.

## 2. 목표

| 번호 | 목표 |
|---|---|
| G1 | 정시와 위험도에 맞춘 간격으로 기상청 관측값을 자동 조회하고 경고 여부를 판정한다 |
| G2 | 경고가 나면 영상으로 침수를 확인하고 상황 보고를 만든다 |
| G3 | 실제 사례 3건과 규정·지침 2건을 근거로 추천 조치를 만들고, 항목마다 근거 번호를 붙인다 |
| G4 | 근거가 없거나 맞지 않으면 숨기지 않고 "출처 없음"으로 밝힌다 |
| G5 | 담당자에게 정해진 경우에만 메일을 보낸다 (경고가 길어져도 메일이 쏟아지지 않게) |
| G6 | 대시보드에서 실제 날씨와 시뮬레이션으로 모든 기능을 직접 써 볼 수 있다 |

## 3. 사용자 스토리

- 도로관리 담당자로서, 지하차도에 물이 차기 시작하면 바로 메일을 받고 싶다. 그래야 통제 여부를 빨리 정할 수 있다.
- 재난상황실 근무자로서, 추천 조치가 어느 사례·규정에서 나왔는지 보고 싶다. 근거 없는 조언은 그대로 믿을 수 없다.
- 개발자로서, 실제 비가 오지 않아도 대시보드 시뮬레이션으로 경고 흐름 전체를 시험하고 싶다. 시험 메일이 실제 경고로 오해받지 않아야 한다.

## 4. 기능 요구사항

### 날씨 조회와 판정
1. 시스템은 기상청 초단기실황(`KMA_API_KEY`)으로 감시 지점(기본 격자 62, 124)의 강수형태(PTY)와 지난 1시간 강수량(RN1)을 가져와야 한다.
2. 강수형태에 따라 비(`assess_rain`)·눈(`assess_snow`)·진눈깨비(`assess_mixed`) 판정 노드로 나눠야 한다. 맑음이나 조회 오류는 다음 일정만 정한다(`schedule`).
3. RN1이 40mm 이상이면 바로 경고해야 한다.
4. 40mm 미만이면 `estimate_depth`가 사진(비·진눈깨비는 폭우 사진, 눈은 폭설 사진)으로 깊이를 추정해야 한다. 4cm 이상이면 경고하고, 3cm·2cm·1cm면 1·2·3시간 뒤 다시 측정하고, 그 미만이면 정시(기본 00:10·06:10·12:10·18:10)에 측정한다.
5. 사진 판정을 쓸 수 없으면(사진 없음, NPU 오류, 신뢰도 낮음) 기상청 기준표로 대신 판정해야 한다.

### 영상 감시와 상황 보고
6. 경고가 나면 `watch_video`가 영상 프레임을 0.5초 간격, 동시 4개까지 NPU로 보내 수위를 추정해야 한다. 4cm 이상이 3초 이어지면 침수 확인으로 보고 바로 멈춘다. 최대 600초 안에 확인되지 않으면 끝낸다.
7. 침수가 확인되면 `describe_scene`이 처음 확인된 프레임으로 `[침수 상황] [주변 상황] [주변 구조물]` 보고를 만들어야 한다.

### 사례·규정 RAG
8. 검색 데이터는 `data/cases/knowledge.jsonl` 하나다. 각 줄은 `doc_id, kind(case|rule), precip_type, text, response(case) 또는 scope(rule), source`를 가진다.
9. 색인은 Chroma 컬렉션 `flood_knowledge` 하나로 만들어야 한다(`scripts/build_case_index.py --reset`). `chroma_db/`에는 이 컬렉션만 있어야 한다.
10. `retrieve`는 상황 보고(없으면 측정값 문장)를 로컬 임베딩 모델로 한 번 임베딩해 사례 3건(`top_k`)과 규정 2건(`rule_top_k`)을 찾아야 한다. 같은 강수형태(비 → 비·진눈깨비, 눈 → 눈·진눈깨비) 문서를 먼저 채운다.
11. 유사도가 `min_similarity`(기본 0.55, `RAG_MIN_SIMILARITY`) 미만인 문서는 근거로 쓰지 않고 `rejected`에 남겨야 한다.
12. `generate`는 사례 대응과 규정을 근거로 `[통제 여부] [즉시 조치] [보고·전파]` 형식의 추천을 만들고, 항목마다 근거 번호를 `(CASE-001, 홍수_039)`처럼 붙여야 한다. RAG에서 LLM 호출은 이것 한 번뿐이다.
13. `finalize`는 `[비슷한 과거 사례] + [관련 규정·지침] + [추천 조치]`를 조립해야 한다. 검색 문서에 없는 근거 번호는 지우고 그 항목에 `(출처 없음)`을 붙인다.
14. 남은 근거가 0건이면 출처 없는 일반 권고를 만들고, 출처 없이 만들었다고 밝혀야 한다(`no_evidence`).
15. `generate`가 실패해도 사례·규정은 보여 주고, 추천 자리에 오류 문장을 넣어야 한다. 검색 자체가 실패하면 `guide_fallback`으로 간다. RAG 오류는 `error`(관측 실패 전용)가 아니라 `rag_error`에 남긴다.

### 자동 감시와 메일
16. `scripts/weather_monitor.py`(`monitor.WeatherMonitor`)는 다음 측정 시각에 그래프를 반복 실행하고 기록을 `results/weather_log.jsonl`에 남겨야 한다.
17. 메일은 경고 발생(영상 판독 전 즉시), 판독 결과(상황 보고·사례·규정·추천 조치, 침수 화면 첨부), 경고 해제, 시스템 오류(Langfuse trace id 포함)만 보내야 한다. 경고가 이어질 때와 복구 때는 보내지 않는다.
18. 관측 오류가 나도 직전 경고 상태를 유지해야 한다. 그래야 경고 → 오류 → 정상일 때도 해제 메일이 간다. 다시 시작하면 마지막 정상 기록에서 경고 상태를 되살린다.

### 대시보드
19. `uv run streamlit run test_frontend/app.py`(`betty_workspace`에서 실행)로 실제 날씨 측정과 시뮬레이션(강수형태·강수량·시각·사진 선택)을 할 수 있어야 한다.
20. 대시보드는 앞으로의 조회 일정 4회, 영상 판독 진행과 수위 그래프, 상황 보고, 사례·규정(출처·유사도), 추천 조치, 버린 문서, 출처 없음 안내를 보여야 한다.
21. 시뮬레이션에서는 '🔁 다시 보기'로 영상 판독부터 다시 실행할 수 있어야 하고(`build_video_graph`), '사진 전체 점검' 중에는 버튼과 설정을 잠가야 한다.
22. 대시보드도 경고 발생·판독 결과·경고 해제 메일을 보내야 한다. 시뮬레이션 메일은 제목에 `[시험]`과 실제 상황이 아니라는 안내를 붙인다. 다시 보기, 정지, 오류로 끝난 실행은 메일을 보내지 않는다.

### 관측성
23. Langfuse 키가 있으면 측정 1회를 trace 1개로 남겨야 한다. 이미지는 `describe_scene`에 보낸 것만 올린다. 테스트에서는 끈다.

## 5. 범위 밖 (Non-Goals)

- 사용자 질문을 받는 질의응답 (이전 PRD에서 폐기)
- 시험 질문 자동 채점·평가 보고서 (평가 파이프라인과 `scenarios.json` 삭제)
- RNGD 임베딩 API 사용 (`clients.EmbeddingClient`는 주석 처리)
- 가상 사례 데이터
- 경고 지속·복구 메일

## 6. 설계 고려사항

```
START → get_weather ─(비/눈/진눈깨비)→ assess_* ─(RN1 ≥ 40mm)──────────────→ alert
                   │                           └(미만)→ estimate_depth ─(≥ 4cm)→ alert
                   │                                                  └(그 외)→ schedule → END
                   └(맑음/오류)──────────────────────────────────────────────→ schedule → END

alert → watch_video ─(침수 확인)→ describe_scene ─┐
                    └(그 외)──────────────────────┴→ retrieve ─(정상)→ generate → finalize → END
                                                           └(검색 오류)→ guide_fallback → END
```

| 단계 (노드) | 모델 | 설정 |
|---|---|---|
| 사진·영상 깊이 판정 (`estimate_depth`, `watch_video`) | RNGD 채팅 모델 | `RNGD_DEPTH_MODEL` (비우면 `RNGD_CHAT_MODEL`) |
| 상황 보고 (`describe_scene`) | RNGD 채팅 모델 (이미지 입력) | `RNGD_SCENE_MODEL` |
| 추천 조치 (`generate`) | RNGD 채팅 모델 | `RNGD_GENERATE_MODEL` |
| 검색 임베딩 (`retrieve`) | 로컬 `jhgan/ko-sbert-multitask` | `LOCAL_EMBED_MODEL` |

## 7. 기술 고려사항

- 오케스트레이션: LangGraph `StateGraph`, 공유 상태 `WeatherGraphState` (`preciguard/state.py`)
- 채팅: RNGD `/v1/chat/completions` (OpenAI 호환, base URL은 `/v1`까지). reasoning 기본 끔
- 임베딩: sentence-transformers, 768차원, 정규화, 최대 128토큰. 처음 한 번 내려받고 그 뒤로는 캐시에서 읽는다. 모델을 바꾸면 색인을 다시 만든다
- 벡터 DB: Chroma (코사인), 메타데이터 `kind`, `precip_type`, `source` 등
- 메일: Gmail SMTP (`ALERT_SMTP_USERNAME`, `ALERT_SMTP_PASSWORD`, `ALERT_EMAIL_TO`)
- 환경: Python 3.11, uv. 필수 변수 `FURIOSA_RNGD_API`, `RNGD_BASE_URL`, `RNGD_CHAT_MODEL`, `KMA_API_KEY`

## 8. 성공 지표

- 단위 테스트가 모두 통과한다 (`betty_workspace`에서 `uv run pytest -q`, 2026-12-31 기준 380개). LLM·임베딩·메일은 가짜 객체로 대신한다.
- 실제 RNGD로 경고 흐름을 끝까지 실행했을 때 오류 없이 사례·규정과 근거 번호가 붙은 추천이 나온다 (2026-12-31 확인, generate 약 4초).
- 유사도 기준을 일부러 높이면(0.80) 모든 문서가 버려지고 출처 없음 안내가 붙는다 (2026-12-31 확인).

## 9. 미해결 질문

1. LLM이 맞는 근거 번호를 붙였지만 내용은 그 문서에 없는 경우를 잡을 방법 (지금 `check_citations`는 번호만 확인한다)
2. 규정 1건이 임베딩 최대 길이(128토큰)를 1토큰 넘는다. 잘라도 되는지
3. 출처에 날짜가 없는 문서 10건을 보완할지
4. uv 의존성 정리 (안 쓰는 `langchain-openai`, `pymupdf`, `pandas` 제거, 쓰는데 선언 안 된 `numpy`, `opentelemetry-sdk` 추가, Python 3.11 고정)
