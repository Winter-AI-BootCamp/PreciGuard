# 작업 목록: LangGraph 기반 Modular RAG + RNGD NPU 추론 연동

> **⚠ 폐기됨 (2026-12-31)**: 이 작업 목록이 다루는 질문 답변용 RAG는 더 이상 코드에 없다. 체크하지 않은 4.8과 5.x는 진행하지 않는다. 아래 Notes의 엔드포인트 확인 결과(1.7: `/v1` base URL, reasoning 끄는 방법, 이미지 전달 형식)는 지금도 유효하다. 단, 바뀐 것이 있다.
> - "기본값은 reasoning 켬" 결정은 바뀌어 현재 기본값은 끔이다(`generate_reasoning=False`).
> - 임베딩은 RNGD API(`Qwen3-Embedding-8B`, 4096차원)가 아니라 로컬 `jhgan/ko-sbert-multitask`(768차원)를 쓴다. Notes의 임베딩 차원·유사도 값은 더 이상 맞지 않는다.
>
> 현재 구조는 아래를 참고한다.
> - 현재 시스템 PRD·작업 목록: [prd-weather-graph.md](prd-weather-graph.md), [tasks-prd-weather-graph.md](tasks-prd-weather-graph.md)
> - 그래프 흐름과 노드 역할: `betty_workspace/preciguard/weather_graph.py` 맨 위 설명
> - 화면: `betty_workspace/test_frontend/app.py` 맨 위 설명
> - RAG 데이터: `betty_workspace/data/cases/knowledge.jsonl` → Chroma 컬렉션 `flood_knowledge`
> - 아래 Relevant Files의 평가 파일(`evaluate.py`, `scoring.py`, `metrics.py`, `report.py`, 그 테스트)과 `scenarios.json`은 삭제되었다.

- PRD: [prd-langgraph-rag.md](prd-langgraph-rag.md)
- 진행 규칙: [process-task-list.md](../3_files_system/process-task-list.md). 하위 작업은 하나씩 진행하고, 끝날 때마다 승인을 받는다.

## Relevant Files

- `pyproject.toml`, `uv.lock` (루트) - 패키지 추가 (`uv add`, 승인 필요)
- `.gitignore` (루트) - `betty_workspace/chroma_db/`, `betty_workspace/results/` 추가 (승인 필요)
- `betty_workspace/preciguard/__init__.py` - 패키지 표시
- `betty_workspace/preciguard/config.py` - 루트 `.env` 로드, 설정값(모델명, top-k, 임계값, max_tokens, 재시도 횟수, 경로, generate reasoning 켬/끔 `generate_reasoning`)
- `betty_workspace/tests/test_config.py` - config.py 테스트
- `betty_workspace/preciguard/clients.py` - RNGD 채팅(스트리밍·reasoning 분리)·임베딩 호출
- `betty_workspace/tests/test_clients.py` - clients.py 테스트 (가짜 스트림 사용)
- `betty_workspace/scripts/check_endpoint.py` - RNGD 연결·스트리밍·reasoning·임베딩·이미지 확인
- `betty_workspace/data/docs/guideline_2025.json` - 가상 지침 (AI 작성 → 사용자 검토)
- `betty_workspace/data/questions.json` - 시험 질문 20개 (AI 작성 → 사용자 검토)
- `betty_workspace/data/image_questions.json` - 이미지 스모크 테스트 질문 2~3개
- `betty_workspace/data/images/` - 이미지 파일 (사용자 준비)
- `betty_workspace/preciguard/ingest.py` - 지침 JSON → 청크 → 임베딩 → Chroma, `Retriever.search_many`(질의 여러 개 검색 후 병합)
- `betty_workspace/tests/test_ingest.py` - ingest.py 테스트 (가짜 임베딩, 임시 Chroma)
- `betty_workspace/scripts/build_index.py` - 색인 CLI
- `betty_workspace/preciguard/state.py` - LangGraph 공유 State
- `betty_workspace/preciguard/prompts.py` - 노드별 프롬프트
- `betty_workspace/preciguard/citations.py` - 출처 문자열 생성, 답변 속 조항 추출, 답변 정리(`answer_body`: 사용 조항·지시문 노출 제거)
- `betty_workspace/tests/test_citations.py` - citations.py 테스트
- `betty_workspace/preciguard/nodes.py` - 노드 8개 (`generate`의 reasoning은 `settings.generate_reasoning`을 따름, `retrieve`는 검색 질의 + 원래 질문으로 검색)
- `betty_workspace/tests/test_nodes.py` - nodes.py 테스트 (가짜 LLM·검색기)
- `betty_workspace/preciguard/graph.py` - StateGraph 조립, 조건부 분기, 재시도 제한
- `betty_workspace/tests/test_graph_routing.py` - graph.py 분기·루프 테스트
- `betty_workspace/scripts/ask.py` - CLI 단건 질의
- `betty_workspace/preciguard/metrics.py` - 시간·토큰 계산, p50/p95 통계, 진단 기록(검색 질의·검색 조항·판정 이유·생성 원문, JSON에만)
- `betty_workspace/tests/test_metrics.py` - metrics.py 테스트
- `betty_workspace/preciguard/scoring.py` - 답변 품질 자동 채점
- `betty_workspace/tests/test_scoring.py` - scoring.py 테스트
- `betty_workspace/preciguard/report.py` - JSON·CSV·Markdown 보고서 생성 (설정에 생성 reasoning 켬/끔 기록)
- `betty_workspace/tests/test_report.py` - report.py 테스트
- `betty_workspace/scripts/evaluate.py` - 20문항 × 5회 평가 CLI (`--no-reasoning`: generate reasoning 끄기)
- `betty_workspace/app.py` - Streamlit 화면
- `betty_workspace/conftest.py` - pytest가 `preciguard` 패키지를 찾도록 경로 설정
- `betty_workspace/results/` - 평가 결과 (gitignore)
- `betty_workspace/chroma_db/` - Chroma 저장소 (gitignore)

### Notes

- 테스트는 해당 코드와 짝을 맞춰 `betty_workspace/tests/`에 둔다.
- 테스트 실행: `betty_workspace` 폴더에서 `uv run pytest` (특정 파일만: `uv run pytest tests/test_ingest.py`)
- 스크립트 실행: `betty_workspace` 폴더에서 `uv run python -m scripts.<이름>` (예: `uv run python -m scripts.ask "질문"`)
- `.env`는 저장소 루트에 있다. 값은 읽지 않고, 코드가 실행할 때 불러온다.
- 환경 변수: `FURIOSA_RNGD_API`, `RNGD_BASE_URL`, `RNGD_CHAT_MODEL`, `RNGD_EMBED_BASE_URL`, `RNGD_EMBED_MODEL` (루트 `.env.example` 참고)
- 단위 테스트는 RNGD를 호출하지 않는다. 실제 호출은 **(승인 필요)** 표시가 있는 작업에서만 한다.
- API 키와 endpoint URL은 로그, 결과 파일, 화면에 남기지 않는다.

## Tasks

- [ ] 1.0 환경 준비와 RNGD 엔드포인트 확인
  - [x] 1.1 패키지 추가: 루트에서 `uv add langgraph openai python-dotenv` 와 `uv add --dev pytest` **(승인 필요)**
  - [x] 1.2 루트 `.gitignore`에 `betty_workspace/chroma_db/`, `betty_workspace/results/` 추가 **(승인 필요)**
  - [x] 1.3 `betty_workspace/` 기본 구조 만들기: `preciguard/__init__.py`, `scripts/__init__.py`, `tests/`, `conftest.py`, `data/docs/`, `data/images/`
  - [x] 1.4 `config.py` 작성: 상위 폴더로 올라가며 루트 `.env`를 찾아 로드, 환경 변수 5개 읽기(없으면 변수 이름을 알려주는 오류), 설정값(top-k, 유사도 임계값, 생성 `max_tokens` 2048, 최대 재시도 2, 근거 없음 문구, 데이터·DB·결과 경로를 `betty_workspace` 기준 절대경로로) 정의. `test_config.py` 작성
  - [x] 1.5 `clients.py` 작성: 채팅 클라이언트(일반 호출 + 스트리밍 호출), 스트리밍에서 reasoning 토큰과 답변 토큰을 나눠 모으고 시각(reasoning 첫 토큰, 답변 첫 토큰, 마지막 토큰)과 usage·`finish_reason`을 반환, reasoning 끄기 옵션, 이미지(base64 data URL) 메시지 생성, 임베딩 클라이언트(배치 입력). 필드 이름처럼 아직 모르는 부분은 설정값으로 둠. 가짜 스트림으로 `test_clients.py` 작성
  - [x] 1.6 `scripts/check_endpoint.py` 작성: 아래 항목을 하나씩 호출하고 결과를 표로 출력 (키·URL은 출력 안 함)
    - 채팅 일반 호출 / 스트리밍 호출 / usage 수신 여부
    - reasoning 토큰이 오는 필드 이름
    - `chat_template_kwargs: {"enable_thinking": false}`로 reasoning이 꺼지는지
    - 임베딩 호출, 벡터 차원
    - 작은 이미지 + 질문 호출
  - [x] 1.7 `check_endpoint.py` 실행 (예상 호출 약 6~8회) **(승인 필요)**
  - [x] 1.8 확인 결과를 이 파일 아래 `## Notes`와 PRD의 미해결 질문 1~5번에 반영하고, 필요하면 `clients.py` 설정값 수정

- [ ] 2.0 테스트용 데이터 작성과 Chroma 색인
  - [x] 2.1 `data/docs/guideline_2025.json` 작성: "지하차도 침수 대응지침"(2025), 조항 15~20개, 레코드 필드 `id`·`문서명`·`연도`·`조항`·`쪽`·`본문`. `2.1.7 (7)항`(24~25쪽), `2.1.7 (8)항 ②호`(25쪽) 필수 포함. 실시간 정보는 넣지 않음
  - [x] 2.2 `data/questions.json` 작성: 20개, 필드 `id`·`질문`·`기대답변`·`정답핵심어`·`근거조항`·`근거있음`. Q1~Q3 그대로 포함, 근거 없는 질문 4~5개 포함, 정답핵심어와 근거조항이 2.1의 지침과 맞는지 대조
  - [x] 2.3 `data/image_questions.json` 작성: 이미지 스모크 테스트 질문 2~3개, 필드 `id`·`질문`·`이미지`(파일 이름)
  - [x] 2.4 **사용자 검토**: 2.1~2.3 JSON을 사용자가 확인하고 수정 (확인 전에는 색인하지 않음)
  - [x] 2.5 `ingest.py` 작성: JSON 로드와 필드 검증, 조항 1개 = 청크 1개, 문서 임베딩(접두어 없음), Chroma `upsert`(같은 `id` 덮어쓰기), 메타데이터 `문서명`·`연도`·`조항`·`쪽`·`원본경로`, 유사도 계산 방식(코사인) 설정. 질문 임베딩용 `Instruct: ...\nQuery: ...` 함수도 여기에 둠
  - [x] 2.6 `test_ingest.py` 작성: 가짜 임베딩 + 임시 Chroma 폴더로 저장 개수, 메타데이터, 재실행 시 중복 없음, 필드 누락 오류 검증
  - [x] 2.7 `scripts/build_index.py` 작성: 색인 실행, 저장 개수와 샘플 검색 결과 출력
  - [x] 2.8 `build_index` 실행 (임베딩 호출: 조항 수만큼, 배치면 1~2회) **(승인 필요)**
  - [x] 2.9 Q1·Q2 질문으로 검색만 실행해 정답 조항이 top-k 안에 드는지 확인하고 유사도 값을 기록 (임베딩 호출 2회) **(승인 필요)**

- [ ] 3.0 LangGraph 그래프 구현
  - [x] 3.1 `state.py` 작성: PRD 요구사항 14의 필드를 가진 State 정의
  - [x] 3.2 `citations.py` 작성: 메타데이터로 출처 문자열(`근거: ① 지하차도 침수 대응지침(2025) 2.1.7 (8)항 ②호, 25쪽`) 생성, 답변 속 조항 번호 추출. `test_citations.py` 작성
  - [x] 3.3 `prompts.py` 작성: 질문 분석(검색 필요 여부 + 검색 질의를 JSON으로 출력), 질문 재작성, 답변 생성(근거 밖 내용 금지, 근거 없으면 근거 없음 문구, 사용한 조항 표시) 프롬프트
  - [x] 3.4 `nodes.py`에 `analyze_query`, `direct_answer` 구현: reasoning 끔, 이미지가 있으면 함께 전달, LLM 출력 파싱 실패 시 "검색 필요"로 처리
  - [x] 3.5 `nodes.py`에 `retrieve`, `grade_documents` 구현: 질문 임베딩 → Chroma top-k, 최고 유사도 ≥ 임계값이면 충분
  - [x] 3.6 `nodes.py`에 `rewrite_query` 구현: reasoning 끔, `retry_count` 1 증가
  - [x] 3.7 `nodes.py`에 `generate` 구현: reasoning 켬, 스트리밍, 검색 문서(+이미지) 전달, reasoning 내용은 시간 측정용으로만 저장, 시간·토큰 기록
  - [x] 3.8 `nodes.py`에 `grade_answer`, `finalize` 구현: PRD 요구사항 17 규칙, 출처는 검색 문서 메타데이터로 생성. 모든 노드는 `route`와 `timings`를 기록하고 오류는 `error`에 저장
  - [x] 3.9 `test_nodes.py` 작성: 가짜 LLM·검색기로 각 노드의 입출력 검증 (파싱 실패, 근거 없음 답변, 잘린 답변 포함)
  - [x] 3.10 `graph.py` 작성: 노드 연결, 조건부 분기 3개, 재시도 2회 초과 시 `direct_answer`
  - [x] 3.11 `test_graph_routing.py` 작성: 직접 응답 경로, 정상 경로, 문서 부족 → 재작성 → 성공, 재시도 소진 → 근거 없음, 답변 부족 → 재작성 경로 검증
  - [x] 3.12 `scripts/ask.py` 작성: 질문과 이미지 경로(선택)를 받아 답변, 근거, 지나간 노드, 노드별 시간 출력
  - [x] 3.13 `ask.py`로 Q1~Q3 실행해 결과 확인 (그래프 3회, LLM 호출 약 6~12회) **(승인 필요)**

- [ ] 4.0 평가와 NPU 측정
  - [x] 4.1 `metrics.py` 작성: 그래프 전체 시간, 노드별 시간, 첫 토큰 시간 2종(reasoning·답변, `generate` 호출 시작 기준), 초당 토큰 수(출력 토큰 ÷ 첫 토큰~마지막 토큰 시간), p50·p95·최대·평균 계산. `test_metrics.py` 작성
  - [x] 4.2 `scoring.py` 작성: 근거 있는 질문(정답핵심어 전부 + 근거조항 전부 일치), 근거 없는 질문(근거 없음 문구), 출처 표시(문서명·연도·조항) 채점, 5회 결과 불일치 표시. `test_scoring.py` 작성
  - [x] 4.3 `report.py` 작성: 전체 기록 JSON, 실행별 CSV, 질문별 CSV(`사람확인` 칸 포함), Markdown 요약(합격 기준 G1~G6 충족 여부, "측정값은 네트워크 시간 포함" 문구, 노드별 시간 병목). `test_report.py` 작성
  - [x] 4.4 `scripts/evaluate.py` 작성: 옵션(반복 횟수 기본 5, 질문 id 선택), 실행 전 예상 호출 횟수 출력, 오류가 나도 계속 진행, `results/eval_<시각>.*`로 저장
  - [x] 4.5 소규모 시험 실행: 20문항 × 1회 (LLM 호출 약 40~80회) **(승인 필요)**
  - [x] 4.6 4.5 결과로 유사도 임계값과 프롬프트 조정. 바꾼 값과 이유를 `## Notes`에 기록
  - [x] 4.7 본 평가 실행: 20문항 × 5회, `--no-reasoning` 사용 (LLM 호출 약 200~400회) **(승인 필요)**
  - [x] 4.7.1 결과 기록 보강: 실행별 검색 질의·검색된 조항·유사도, `grade_answer` 판정 이유를 결과 JSON에 남김
  - [x] 4.7.2 Q16 근거 없음 원인 확인 (검색 결과에 (9)항이 있었는지, 생성 단계 판단 문제인지) **(RNGD 호출 시 승인 필요)**
  - [x] 4.7.3 검색·프롬프트 수정: 원래 질문 함께 검색(`search_many`), 분석 프롬프트(질문에 없는 용어 추가 금지), 생성 프롬프트(지시문 노출, 근거 밖 해설 금지, 조치 방법 누락 방지), 문장 끝 `사용 조항:` 처리, 답변 정리 함수
  - [x] 4.7.4 재측정: 20문항 × 5회, `--no-reasoning` **(승인 필요)**
  - [x] 4.7.5 4.7.3 회귀 수정: 꺾쇠 형식 틀 제거, `사용 조항` 예시 복원, 조항 파싱 보강(괄호·'항' 누락), 꺾쇠 정리
  - [x] 4.7.6 재측정: 20문항 × 5회, `--no-reasoning` **(승인 필요)**
  - [ ] 4.8 **사용자 확인**: 질문별 CSV의 `사람확인` 칸으로 자동 채점 결과 최종 확인, 합격 기준 판정을 보고서에 반영

- [ ] 5.0 Streamlit 화면과 이미지 스모크 테스트
  - [ ] 5.1 `app.py` 작성: 질문 입력, 이미지 업로드(선택), 실행 버튼, 답변, 근거, 지나간 노드, 노드별 시간, 첫 토큰 시간 표시. 오류는 화면에 메시지로 표시(키·URL 노출 금지)
  - [ ] 5.2 Streamlit 실행 확인: `uv run streamlit run app.py`로 Q1 질문 1회 **(승인 필요)**
  - [ ] 5.3 **사용자 준비**: 이미지 스모크 테스트용 사진 2~3장을 `data/images/`에 넣기
  - [ ] 5.4 `ask.py`로 이미지 스모크 테스트 실행, 오류 없이 끝까지 가는지 기록 (그래프 2~3회) **(승인 필요)**
  - [ ] 5.5 이미지 스모크 테스트 결과를 평가 보고서와 `## Notes`에 추가

## Notes

- (작업 중 알게 된 사실, 엔드포인트 확인 결과, 바꾼 설정값과 이유를 여기에 기록한다)

### 2026-12-28 엔드포인트 확인 (1.7)
- **`.env` base URL은 `/v1`까지만** 쓴다. OpenAI SDK가 `/chat/completions`, `/embeddings`를 자동으로 붙인다. 경로까지 넣었을 때 모든 호출이 404였다. 채팅·임베딩 모두 같은 호스트를 쓴다.
- **스트리밍**: 지원함. `stream_options.include_usage`로 마지막 청크에 usage가 온다.
- **reasoning 필드**: 일반 응답 `message.reasoning`, 스트리밍 `delta.reasoning`. 태그(`<think>`) 방식은 아니다. usage에 `completion_tokens_details.reasoning_tokens`도 온다.
- **reasoning 끄기**: `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`로 꺼진다. 간단한 질문 기준 출력 토큰 287 → 8, 시간 4.6s → 0.34s.
- **임베딩**: `furiosa-ai/Qwen3-Embedding-8B`, 벡터 차원 **4096**. 관련 문장 코사인 유사도 0.83, 무관 문장 0.21.
- **이미지 입력**: base64 data URL(`image_url`) 방식이 동작한다. 64×64 빨간 PNG를 "적색"으로 답했다.
- **속도 기준값** (reasoning 켬, 간단한 질문, 스트리밍, 네트워크 포함): reasoning 첫 토큰 0.14s, 답변 첫 토큰 6.5s, 전체 6.6s, 출력 378토큰(그중 reasoning 368), 초당 약 58토큰.
- **p95 10초 위험 (1.7)**: reasoning이 시간의 대부분을 차지한다. RAG 답변은 생각이 더 길어질 수 있고 분석·재작성 호출이 더해진다. 4.5 시험 실행에서 10초를 넘으면 대안(생성 프롬프트로 생각 줄이기, reasoning 토큰 상한, reasoning 끄고 품질 비교)을 사용자와 정한다.

### 2026-12-28 색인과 검색 확인 (2.8, 2.9)
- 조항 20개 색인 완료: 벡터 차원 4096, 임베딩 2회 0.87s, `chroma_db/` 컬렉션 `guideline_2025`.
- **Q1**: 정답 `2.1.7 (8)항 ②호` **1위**, 유사도 0.8618. 2위 `1.1 목적` 0.7532, 3위 `(8)항 ①호` 0.7392, 4위 `(5)항` 0.7049.
- **Q2**: 정답 `2.1.7 (7)항` **1위**, 유사도 0.9224. 그러나 2위 `(5)항`(이력 없는 지하차도) 0.9221로 **차이 0.0003**. 두 조항이 함께 검색되므로 답변 생성에서 이력 유무를 구분해야 한다(프롬프트에서 강조, 3.3).
- 질문 검색 1회 약 0.04s (네트워크 포함). 그래프 전체 시간에 미치는 영향은 작다.
- **유사도 임계값 주의**: 관련 없는 조항(`1.1 목적`)도 0.70~0.75가 나온다. 기본값 0.5로는 근거 없는 질문을 거르지 못할 가능성이 크다. 4.5 시험 실행에서 근거 없는 질문 5개의 최고 유사도를 보고 임계값을 정한다. 근거 없음 판정은 임계값만이 아니라 질문 분석(실시간 정보 분류)과 생성 프롬프트(근거 없으면 근거 없음 문구)가 함께 맡는다.

### 2026-12-28 Q1~Q3 실제 실행 (3.13)
| 질문 | 결과 | 경로 | 그래프 전체 | generate (reasoning 토큰) | 답변 첫 토큰 |
|---|---|---|---|---|---|
| Q1 범람 우려 | ✅ 즉시 통제, 근거 `2.1.7 (8)항 ②호, 25쪽` | 정상 6노드 | 6.30s | 4.78s (229) | 3.95s |
| Q2 이력 지하차도 | ✅ 5cm 이하, 예외 15cm, 근거 `2.1.7 (7)항, 24~25쪽` | 정상 6노드 | **13.72s** | **12.34s (716)** | 11.44s |
| Q3 해제 시각 | ✅ 근거 없음 문구 | analyze → direct_answer | 0.93s | - | - |

- 세 질문 모두 재시도 없이 끝났다. Q2에서 (5)항과 (7)항을 정확히 구분했다(reasoning에서 "조건 구분" 규칙을 따름).
- Q3는 질문 분석 단계에서 실시간 정보로 분류되어 검색 없이 끝났다(임계값까지 가지 않음).
- **p95 10초 위험이 실제로 확인됨**: Q2는 reasoning 716토큰 때문에 13.7초. 초당 토큰 수는 약 64로 일정하므로, 시간은 reasoning 길이에 거의 비례한다.
- `analyze_query`가 1.3~1.4초 걸린다(출력 60~70토큰). 출력의 `reason` 필드와 긴 `search_query`가 원인이다. 줄이면 약 0.5초 절약 가능.
- 4.5 시험 실행 후 대안 검토 후보: ① 생성 프롬프트에 "짧게 생각" 지시, ② reasoning 토큰 상한, ③ analyze 출력 축소(`reason` 제거), ④ reasoning 끄고 품질 비교.

### 2026-12-28 시험 실행 20문항 × 1회 (4.5) — `results/eval_20261228_172755_*`
- 설정: 임계값 0.5, top_k 4, 최대 재시도 2, 생성 max_tokens 2048, 생성 reasoning 켬. 총 2.7분.
- **품질**: G1 20/20, G2 5/5, G3 15/15, G4 20/20 — 모두 충족. 재시도 0회, 추가 인용 0건.
- **G5 미달**: 그래프 전체 시간 p95 **14.70s** (목표 10s). 10초 초과 10개(Q1, Q2, Q4, Q5, Q8, Q9, Q12, Q17, Q20 등), 최대 Q20 24.4s.
- **병목은 reasoning**: 실행 1회당 평균 generate 6.99s, analyze 1.08s, retrieve 0.07s. reasoning 토큰 평균 526, p95 969, 최대 1444(Q20). 초당 토큰 약 64로 일정 → 생성 시간 ≈ reasoning 토큰 ÷ 64.
- 답변 첫 토큰 평균 8.44s (reasoning이 끝나야 답변이 시작되므로 reasoning 시간과 거의 같음).
- **근거 없는 질문 5개는 모두 analyze 단계에서 걸러짐** (0.7~0.9s). 유사도 임계값까지 간 경우가 없다. 근거 있는 질문의 최고 유사도는 최소 0.766(Q8), 최대 0.925(Q2).
- 결론: 임계값 조정으로는 p95가 바뀌지 않는다. p95는 generate의 reasoning 처리 방식으로만 줄일 수 있다.

### 2026-12-29 generate reasoning 끔 비교 (4.6) — `results/eval_20261229_152306_*`
- 변경: `Settings.generate_reasoning` 추가(기본 `True` 유지), `evaluate.py --no-reasoning` 옵션, 보고서 설정에 reasoning 켬/끔 기록. 테스트 194개 통과.
- 실행: 20문항 × 1회, reasoning 끔, 나머지 설정은 4.5와 같음(임계값 0.5, top_k 4, 재시도 2, max_tokens 2048). 총 0.7분.

| 항목 | reasoning 켬 (4.5) | reasoning 끔 (4.6) |
|---|---|---|
| G1 / G2 / G3 / G4 | 20/20, 5/5, 15/15, 20/20 | 20/20, 5/5, 15/15, 20/20 |
| 그래프 전체 평균 / p50 | 8.14s / 8.13s | 2.00s / 2.12s |
| **G5 p95** | **14.70s ❌** | **3.08s ✅** |
| 최대 | 24.38s (Q20) | 3.54s (Q17) |
| generate 평균 / 최대 | 9.32s / 23.33s | 1.17s / 1.59s |
| 생성 출력 토큰 평균 | 585 | 66 |
| 답변 첫 토큰 평균 | 8.44s | 0.17s |
| 재시도 | 0회 | 1회 (Q17) |

- **Q2**: (5)항과 (7)항 구분이 필요한 질문. 두 설정의 답변·출처가 같았다.
- **Q17**: 첫 답변이 `grade_answer`에서 부족 판정 → 재작성 1회 → 정답. 부족 판정 이유는 결과 파일에 남지 않아 확인하지 못했다.
- **Q20**: 정답이지만 reasoning 끈 답변에 지침에 없는 해설("운전자의 안전한 우회 유도를 위한 조치이다")이 붙었다. 자동 채점(핵심어·조항)은 이를 잡지 못하므로 4.8 사람 확인에서 근거 밖 내용을 본다.
- 1회 실행 결과라 변동 가능성이 있다. 일관성은 4.7(5회 반복)에서 확인한다.
- 유사도 임계값과 프롬프트는 바꾸지 않았다. 근거 없는 질문은 모두 analyze 단계에서 걸러져 임계값이 결과에 영향을 주지 않았다(4.5 참고).
- **결정 (사용자)**: 기본값은 reasoning 켬으로 두고, 4.7 본 평가는 `--no-reasoning`으로 실행한다. PRD의 "generate reasoning 켬" 내용은 아직 고치지 않았다.

### 2026-12-29 본 평가 20문항 × 5회, reasoning 끔 (4.7) — `results/eval_20261229_152715_*`
- 그래프 100회, 3.3분. G1 20/20, G2 5/5, G3 15/15, G4 100/100, **G5 p95 2.86s** ✅. 답변 첫 토큰 평균 0.16s, 초당 토큰 약 67.
- **G1은 질문별 첫 번째 실행만 채점한다(PRD 요구사항 33).** 회차 단위로는 **94/100**.
  - **Q16 (통제 해제 조건)**: 5회 중 3회 "근거 없음". 6단계 경로를 다 거쳤으므로 생성 단계가 근거 없음 문구를 냈다. 최고 유사도 0.74~0.79. 검색된 조항이 결과에 남지 않아 (9)항 포함 여부는 미확인.
  - **Q12**: 5회 중 1회 근거 없음 (유사도 0.82).
  - **Q1**: 2회 핵심어 "진입차단설비" 누락.
- **프롬프트 지시문 노출**: Q4 #2, Q12 #3, Q16 #2 답변 첫 줄이 "결론을 먼저 쓰고, 2~4문장으로 간결하게 답한다." Q1 #5는 `사용 조항:` 줄이 최종 답변에 남음. reasoning 끈 뒤 나타남.
- **근거 밖 해설**: Q12 #4 "사고 위험을 높이므로 절대 허용되지 않는다", Q9 #4 "사전 승인 없이 담당자의 재량으로" (4.6 Q20과 같은 유형).
- **회차 불일치 6개**: Q1, Q4, Q9, Q12, Q14, Q16. Q4·Q9·Q14는 정답이고 함께 인용한 조항만 다름.
- reasoning 켬은 1회만 측정(4.5)해서 일관성 비교는 불가.
- **결정 (사용자)**: 4.8 전에 프롬프트 문제와 Q16 원인을 고치고 다시 측정한다(4.7.1~4.7.4 추가).

### 2026-12-29 Q12·Q16 근거 없음 원인 (4.7.2) — `results/eval_20261229_160033_*`
- Q12, Q16 각 5회, reasoning 끔. 재현됨: Q12 2/5, Q16 2/5 근거 없음.
- **원인은 생성이 아니라 검색이다.** 근거 없음 4회 모두 정답 조항((4)항, (9)항)이 top-4에 없었다. 이때 생성은 규칙대로 근거 없음 문구를 냈다(정상 동작). 정답 조항이 검색된 6회는 모두 정답.
- **검색 질의가 원인**: `analyze_query`가 질문에 없는 지침 용어를 덧붙인다(Q16: "침수심, 수위계, 호우경보 해제 기준", Q12: "진입 차단, 안전 절차"). 분석 프롬프트가 지침 용어 목록을 주며 그 용어로 다시 쓰라고 해서 생긴다. 질의가 매번 달라 결과도 흔들린다.
  - 성공 예 Q16: "…통제 해제 조건… 배수펌프 운영…" → (9)항 1위 0.765
  - 실패 예 Q16: "지하차도 통제 해제 조건 침수심 수위계 기준" → (5)항 0.776, (8)항 ①호, (7)항, 2.1.5 (9)항 없음
- **재시도로 이어지지 않음**: 유사도가 0.72~0.78로 임계값 0.5를 넘어 `grade_documents`가 충분으로 판정했고, 생성이 근거 없음을 내면 `grade_answer`가 재시도 없이 끝낸다.
- 지시문 노출이 계속 나타남: "결론을 먼저 쓴다:", "결론:", "결론은 …" (4.7.3에서 처리).

### 2026-12-29 검색·프롬프트 수정 (4.7.3)
- **사전 확인 (임베딩 1회, scratchpad 스크립트)**: 원래 질문으로 검색하면 Q16 (9)항 1위 0.838, Q12 (4)항 1위 0.789. 4.7.2에서 실패한 검색 질의 4개는 정답이 5~6위였지만, 원래 질문 결과와 합치면 4개 모두 정답이 top-4 1위.
- **검색**: `retrieve`가 `[search_query, 원래 질문]`(같으면 하나)을 `Retriever.search_many`로 검색. 한 번에 임베딩하고, 같은 조항은 최고 유사도만 남겨 top-k. 재작성 루프에서도 원래 질문을 함께 쓴다.
- **분석 프롬프트**: 질문의 일상 표현만 지침 용어로 바꾸고, 질문에 없는 조건·기준·설비 이름은 추가하지 않도록 규칙 추가.
- **생성 프롬프트**: "결론을 먼저 쓰고, 2~4문장으로…" 지시문(답변에 베껴짐)을 없애고 꺾쇠 형식 틀로 대체. 조항에 없는 이유·목적·해설 금지 예시 추가. 기준값과 조치 방법을 빠뜨리지 않도록 규칙 4 변경. 테스트 질문을 예시로 쓰지 않았다(평가 오염 방지).
- **후처리**: `사용 조항:`이 문장 끝에 붙어도 인식·제거. `clean_answer_body`가 지시문 섞인 줄과 첫 줄 "결론:", "결론을 먼저 쓴다:", "결론부터 말하면," 머리말을 제거("결론은 …" 같은 자연스러운 문장은 둠).
- 생성이 근거 없음을 냈을 때 재작성 재시도는 넣지 않았다(근거 없는 질문 응답 시간 증가 우려).
- 테스트 209개 통과.

### 2026-12-29 재측정 (4.7.4) — `results/eval_20261229_160644_*`
- G1 20/20, G2 5/5, G3 15/15, G4 100/100, G5 p95 **6.40s** ✅ (4.7은 2.86s). 4.6분.
- **검색 수정은 효과 있음**: Q12·Q16 근거 없음 오답 0건 (4.7은 4건).
- **4.7.3 프롬프트 수정이 회귀를 만들었다.**
  - **꺾쇠 노출**: 최종 답변 100개 중 **44개**에 `<…>`가 남음 (첫 문장을 꺾쇠로 감쌈). 형식 틀의 꺾쇠를 모델이 그대로 따라 씀.
  - **사용 조항 형식 깨짐**: `사용 조항: [2.1.7 (5)항]`(괄호), `사용 조항: 2.1.7 (6)`('항' 빠짐). 4.7.3에서 구체적 예시(`예) 사용 조항: 2.1.7 (7)항`)를 지운 영향으로 보인다. `grade_answer`가 "검색 문서에 없는 조항"으로 판정 → 재작성.
  - **재작성 급증**: 26회 실행이 재시도(그중 재시도 2회 소진 11회). 4회는 재시도를 다 쓰고 근거 없음으로 끝남 → 오답 (Q4 #5, Q13 #3, Q20 #3, #4). 답변 내용은 맞았고 형식만 틀렸다. p95 상승 원인도 재시도.
- 회차 단위 정답 **95/100** (위 4건 + Q9 #2 핵심어 "보고" 누락: 즉시 보고 의무를 빠뜨림).
- 회차 불일치 8개: Q1, Q4, Q6, Q9, Q12, Q13, Q14, Q20.
- 지시문 노출("결론을 먼저…")과 최종 답변 속 `사용 조항:`은 0건 (후처리 효과).

### 2026-12-29 4.7.3 회귀 수정 (4.7.5)
- **생성 프롬프트**: 꺾쇠 형식 틀을 지우고 규칙 7("첫 문장에서 질문에 바로 답하고, 이어서 조항의 조건, 기준값, 조치를 1~3문장으로")로 대체. 규칙 6에 `예) 사용 조항: 2.1.7 (7)항` 복원, "괄호로 감싸지 않고" 추가.
- **파싱 보강**: `사용 조항` 항목을 감싼 `[ ]`, `< >`, `「 」` 제거(조항 안 `(5)`는 유지). '항'이 빠진 번호(`2.1.7 (6)`)는 검색 문서 중 `…(6)항…`이 하나뿐일 때만 맞춘다(`(8)` → (8)항 ①호·②호 둘이면 맞추지 않음).
- **정리 함수**: 줄 전체를 감싼 `<…>`, 줄 앞·뒤의 짝 없는 `<`, `>` 제거. 지시문 표지에 규칙 6·7 문구 추가. 줄 끝 공백 두 칸(마크다운 줄바꿈)은 유지.
- **오프라인 재생 (RNGD 호출 없음)**: 4.7.4 생성 원문 75개에 새 파싱·정리를 적용 → "검색 문서에 없는 조항" **0건** (4.7.4에서 재시도·오답을 만든 형식 오류 모두 해결), 꺾쇠 남음 44건 → **3건**. 남은 3건은 지운 옛 형식 틀 문구(`<질문에 대한 답을 바로 말하는 첫 문장>`)를 그대로 쓴 경우라 프롬프트 수정 후에는 나오지 않을 것으로 본다(4.7.6에서 확인).
- 테스트 220개 통과.

### 2026-12-29 재측정 (4.7.6) — `results/eval_20261229_161623_*`
- G1 **19/20** (Q12 첫 실행 오답, 기준 18 충족), G2 5/5, G3 14/14, G4 100/100, G5 p95 **2.71s** ✅ (평균 1.86s, 최대 3.06s). 3.1분.
- 회차 단위 정답 **97/100** (4.7 94, 4.7.4 95). 재작성 **0회**, 꺾쇠·지시문·`사용 조항` 노출 **0건**. 4.7.5 수정 효과 확인.
- 회차 불일치 5개: Q1, Q8, Q14(정답, 인용 조항만 다름), Q9 4/5, Q12 3/5.
- **남은 오답 3건은 모두 생성 단계 판단 문제** (검색은 정상):
  - **Q12 #1, #2**: 정답 조항 (4)항이 검색 1위(0.79)인데 근거 없음 답변. 조항에 "들어가서는 아니 된다"는 있지만 질문의 "차량 안내" 표현이 조항에 없어 답할 수 없다고 본 것으로 추정. 4.7.3에서 "조항에 없는 내용 금지"를 강화한 영향일 수 있다.
  - **Q9 #5**: 올바른 답을 쓴 뒤 근거 없음 문구와 `사용 조항: 없음`을 덧붙임 → `grade_answer`가 근거 없음으로 처리해 맞는 답이 버려짐.
