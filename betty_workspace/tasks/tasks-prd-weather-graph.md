# 작업 목록: 지하차도 침수·폭설 감시 날씨 그래프 + 사례·규정 RAG

- PRD: [prd-weather-graph.md](prd-weather-graph.md)
- 진행 규칙: [process-task-list.md](../3_files_system/process-task-list.md). 하위 작업은 하나씩 진행하고, 끝날 때마다 승인을 받는다.
- 2026-12-31 기준 이미 구현된 작업은 `[x]`로 기록했다. 남은 작업만 `[ ]`이다.

## Relevant Files

- `betty_workspace/preciguard/config.py` - 루트 `.env` 로드, 설정값(노드별 모델, 로컬 임베딩 모델, top_k 3, rule_top_k 2, min_similarity 0.55, 경로, 기상청·영상 설정)
- `betty_workspace/tests/test_config.py` - config.py 테스트
- `betty_workspace/preciguard/clients.py` - RNGD 채팅 클라이언트, `LocalEmbeddingClient`(sentence-transformers). API 임베딩 클라이언트는 주석 처리
- `betty_workspace/tests/test_clients.py` - clients.py 테스트
- `betty_workspace/preciguard/weather.py` - 기상청 초단기실황 조회, 판정 기준
- `betty_workspace/tests/test_weather.py` - weather.py 테스트
- `betty_workspace/preciguard/video.py` - 영상 프레임 판정, 수위 중앙값, 침수 확인
- `betty_workspace/preciguard/weather_nodes.py` - 날씨·판정·사진·경고·영상·상황 보고 노드, `guide_fallback`
- `betty_workspace/preciguard/weather_graph.py` - 그래프 조립과 분기, `build_video_graph`(다시 보기)
- `betty_workspace/tests/test_video.py` - 영상·그래프 분기·RAG 흐름 테스트
- `betty_workspace/preciguard/situation.py` - 검색 문장·상황 설명을 코드로 만든다
- `betty_workspace/preciguard/state.py` - `WeatherGraphState`
- `betty_workspace/preciguard/ingest.py` - `Retriever.search_knowledge`(사례 + 규정, 강수형태 우선)
- `betty_workspace/tests/test_ingest.py` - ingest.py 테스트
- `betty_workspace/preciguard/cases.py` - 사례·규정 표시, 짧은 출처, 최종 답 조립, 출처 없음 안내
- `betty_workspace/tests/test_cases.py` - cases.py와 실제 `knowledge.jsonl`·색인 테스트
- `betty_workspace/preciguard/prompts.py` - 상황 보고·추천 조치 프롬프트(근거 있음/없음)
- `betty_workspace/preciguard/nodes.py` - `retrieve`, `generate`, `finalize`, `check_citations`
- `betty_workspace/tests/test_nodes.py` - nodes.py 테스트
- `betty_workspace/preciguard/monitor.py` - 주기 실행, 경고 시작·해제 판단, 기록
- `betty_workspace/tests/test_monitor.py` - monitor.py 테스트
- `betty_workspace/preciguard/notify.py` - 메일(경고 발생·판독 결과·경고 해제·시스템 오류, `[시험]` 표시)
- `betty_workspace/tests/test_notify.py` - notify.py 테스트
- `betty_workspace/preciguard/tracing.py` - Langfuse 트레이싱
- `betty_workspace/tests/test_tracing.py` - tracing.py 테스트
- `betty_workspace/scripts/build_case_index.py` - `knowledge.jsonl` 검증과 `flood_knowledge` 색인
- `betty_workspace/scripts/weather_monitor.py` - 자동 감시 CLI (`--once`, `--no-npu`, `--no-rag`, `--no-mail`, `--mail-dry-run`, `--mail-test`)
- `betty_workspace/scripts/check_endpoint.py` - RNGD 연결·로컬 임베딩 확인
- `betty_workspace/test_frontend/app.py` - Streamlit 대시보드
- `betty_workspace/test_frontend/runner.py` - 그래프 백그라운드 실행, 대시보드 메일
- `betty_workspace/test_frontend/view.py` - 화면 표시용 변환
- `betty_workspace/test_frontend/test_runner.py`, `test_view.py` - 대시보드 테스트
- `betty_workspace/data/cases/knowledge.jsonl` - 실제 사례 59건 + 규정·지침 92건
- 루트 `README.md`, `.env.example`, `pyproject.toml` - 사용법, 환경 변수, 의존성

### Notes

- 테스트 실행: `betty_workspace` 폴더에서 `uv run pytest -q` (`tests/`와 `test_frontend/` 모두 실행)
- `.env`는 읽거나 고치지 않는다. 변수 이름은 루트 `.env.example`을 본다.

## Tasks

- [x] 1.0 날씨 감시 그래프 하나로 합치기
  - [x] 1.1 기상청 초단기실황 조회와 강수형태별 판정 노드
  - [x] 1.2 사진 깊이 추정과 기상청 기준표 대체 판정
  - [x] 1.3 경고 뒤 영상 감시(0.5초 간격, 동시 4개, 4cm 3초 지속 확인)와 상황 보고
  - [x] 1.4 노드별 모델 변수(`RNGD_DEPTH_MODEL`, `RNGD_SCENE_MODEL`, `RNGD_GENERATE_MODEL`)
  - [x] 1.5 안 쓰는 코드와 `__init__.py` 삭제, 주석 정리, `build_guide_graph` 삭제
- [x] 2.0 사례·규정 RAG
  - [x] 2.1 임베딩을 로컬 `jhgan/ko-sbert-multitask`로 바꾸기 (`LocalEmbeddingClient`, API 클라이언트는 주석 처리, `sentence-transformers` 추가)
  - [x] 2.2 `cases.jsonl` + `rules.jsonl`을 `knowledge.jsonl` 하나로 합치기 (원본 두 파일, `flood_cases.json`, `scenarios.json` 삭제)
  - [x] 2.3 `chroma_db` 폴더째 지우고 `flood_knowledge` 하나만 다시 색인 (151건, 768차원)
  - [x] 2.4 `retrieve`: 사례 3건 + 규정 2건, 같은 강수형태 우선
  - [x] 2.5 `generate`·`finalize`: 규정 함께 사용, 항목마다 근거 번호
  - [x] 2.6 유사도 0.55 기준(`RAG_MIN_SIMILARITY`), 버린 문서 기록, 근거 0건이면 출처 없는 권고와 안내, 맞지 않는 번호는 `(출처 없음)`
  - [x] 2.7 평가 파이프라인 삭제 (`evaluate.py`, `scoring.py`, `metrics.py`, `report.py`와 테스트)
- [x] 3.0 자동 감시와 메일
  - [x] 3.1 메일 정책: 경고 발생·판독 결과·경고 해제·시스템 오류만
  - [x] 3.2 경고 → 관측 오류 → 정상일 때 해제 메일이 빠지던 빈틈 수정 (오류 때 경고 상태 유지, 다시 시작하면 마지막 정상 기록에서 복원)
- [x] 4.0 대시보드
  - [x] 4.1 조회 일정 표시, 사진 전체 점검 중 잠금, '🔁 다시 보기'
  - [x] 4.2 대시보드 메일 (시뮬레이션은 `[시험]`)
  - [x] 4.3 사례·규정·출처·버린 문서·출처 없음 표시
- [x] 5.0 문서
  - [x] 5.1 README: 개발 환경 설정, 주요 기능, 대시보드 사용법, 자동 감시, 테스트
  - [x] 5.2 3-file 시스템 문서를 현재 구조에 맞추기 (이 PRD·작업 목록 작성, 이전 PRD 안내 정리)
- [ ] 6.0 남은 일
  - [ ] 6.1 uv 의존성 정리: `uv remove langchain-openai pymupdf pandas`, `uv add numpy`, `uv add --dev opentelemetry-sdk`, `uv python pin 3.11` **(승인 필요)**
  - [ ] 6.2 근거 번호는 맞지만 내용이 그 문서에 없는 추천을 잡는 방법 검토 (PRD 미해결 질문 1)
  - [ ] 6.3 흐름도 아티팩트를 현재 구조(실제 사례·규정, 로컬 임베딩)로 갱신

## Notes

### 2026-12-31 로컬 임베딩 확인
- `jhgan/ko-sbert-multitask`: klue/bert-base를 KorNLI·KorSTS로 학습한 모델. 처음 내려받기 107초, 그 뒤 불러오기 약 6.5초.
- 관련 문장 유사도 0.767, 무관 문장 −0.007. 색인 151건 약 14초.
- 사례 29~63토큰, 규정 41~129토큰 (1건이 최대 128토큰을 1토큰 넘음).

### 2026-12-31 유사도 기준
- 지하차도 상황 문장의 검색 유사도 0.573~0.770, 무관한 문장 최대 0.517 → 기준 0.55.
- NPU 실행: 사례 CASE-007/006/026, 규정 홍수_166/041 검색, generate 4.1초, 근거 번호 붙음.
- 기준을 0.80으로 올리면 5건 모두 버려지고 출처 없음 안내가 붙음.
- 알려진 한계: LLM이 맞는 번호를 붙였지만 그 문서에 없는 내용일 때가 있다 (예: "통제 해제 조건 (홍수_166)"). `check_citations`는 번호만 확인한다.
