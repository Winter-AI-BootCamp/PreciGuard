# 규칙: PRD에서 작업 목록 만들기

## 목표
기존 PRD를 바탕으로, 구현 순서가 드러나는 단계별 작업 목록을 Markdown으로 만든다. 개발자가 이 목록을 위에서부터 하나씩 따라가면 기능이 완성되어야 한다.

## 출력
- **형식**: Markdown
- **위치**: `betty_workspace/tasks/`
- **파일 이름**: `tasks-<PRD 파일 이름>.md` (예: `prd-weather-graph.md` → `tasks-prd-weather-graph.md`)

## 절차
1. **PRD 받기**: 사용자가 PRD 파일을 지정한다.
2. **PRD 분석**: 기능 요구사항, 사용자 스토리, 기술 고려사항, 성공 지표를 읽는다.
3. **현재 코드 확인**: `betty_workspace/` 아래 기존 코드, 재사용할 수 있는 부분, 루트 `pyproject.toml`의 의존성을 확인한다.
4. **1단계: 상위 작업 만들기**: 기능 구현에 필요한 상위 작업을 만든다. 보통 5개 안팎이다.
   - 상위 작업만 사용자에게 보여주고 이렇게 말한다:
     "PRD를 바탕으로 상위 작업을 만들었습니다. 하위 작업으로 나눌까요? 진행하려면 'Go'라고 답해 주세요."
5. **기다리기**: 사용자가 "Go"라고 답할 때까지 멈춘다. 수정 요청이 있으면 상위 작업을 고친 뒤 다시 묻는다.
6. **2단계: 하위 작업 만들기**: "Go"를 받으면 각 상위 작업을 작고 실행 가능한 하위 작업으로 나눈다.
   - 하위 작업 하나는 한 번에 끝내고 확인할 수 있는 크기로 한다.
   - 테스트 작성도 하위 작업에 포함한다.
7. **관련 파일 정리**: 만들거나 수정할 파일과 그 테스트 파일을 `Relevant Files`에 적는다.
8. **저장**: 위 위치와 이름으로 저장한다.
9. **멈추기**: 저장 후 구현을 시작하지 않는다. 사용자가 `process-task-list.md`로 진행하라고 할 때까지 기다린다.

## 출력 형식

```markdown
## Relevant Files

- `betty_workspace/preciguard/weather_graph.py` - LangGraph 날씨 그래프 조립, 조건부 분기
- `betty_workspace/tests/test_video.py` - 그래프 분기·영상·RAG 흐름 테스트
- `betty_workspace/preciguard/ingest.py` - Chroma `flood_knowledge` 검색 (`Retriever.search_knowledge`)
- `betty_workspace/tests/test_ingest.py` - ingest.py 테스트

### Notes

- 테스트는 해당 코드와 짝을 맞춰 `betty_workspace/tests/`에 둔다. 대시보드 테스트는 `betty_workspace/test_frontend/`에 있다.
- 테스트 실행: `betty_workspace` 폴더에서 `uv run pytest` (특정 파일만: `uv run pytest tests/test_ingest.py`)
- `.env`는 저장소 루트에 있다. 값은 읽지 않고, 코드가 실행할 때 불러온다.
- 환경 변수: 필수 `FURIOSA_RNGD_API`, `RNGD_BASE_URL`, `RNGD_CHAT_MODEL`, `KMA_API_KEY`. 선택 `RNGD_DEPTH_MODEL`, `RNGD_SCENE_MODEL`, `RNGD_GENERATE_MODEL`, `LOCAL_EMBED_MODEL`, `RAG_MIN_SIMILARITY`, `WEATHER_*`, `ALERT_*`, `LANGFUSE_*` (루트 `.env.example` 참고)

## Tasks

- [ ] 1.0 상위 작업 제목
  - [ ] 1.1 하위 작업 설명
  - [ ] 1.2 하위 작업 설명
- [ ] 2.0 상위 작업 제목
  - [ ] 2.1 하위 작업 설명
```

## 이 프로젝트에서 지킬 것
- **위치**: 새로 만드는 모든 파일은 `betty_workspace/` 아래에 둔다. 루트의 `pyproject.toml`, `uv.lock`, `.env`는 공용이다.
- **패키지 설치**: `uv add <패키지>`로 적고, 저장소 루트에서 실행한다. 이 작업에는 **(승인 필요)**라고 표시한다.
- **승인 필요 표시**: 패키지 설치, `.gitignore` 수정, 루트 파일 수정, 외부 endpoint를 호출하는 실행(비용·시간이 드는 작업)에는 **(승인 필요)**라고 표시한다.
- **측정 작업**: NPU 실행 작업에는 호출 횟수, 측정 항목(노드별 시간 등)과 반복 횟수를 하위 작업에 구체적으로 적는다.
- **reasoning 모델**: `furiosa-ai/EXAONE-4.5-33B-FP8`은 reasoning 모델이다. 현재 기본은 끔(`generate_reasoning=False`)이다. 켜는 작업이 있으면 생각 내용이 최종 답·출처 판정에 섞이지 않게 분리하는 처리를 함께 넣는다.
- **노드별 모델**: 새 LLM 노드는 어떤 모델 변수를 쓰는지 정한다. 비우면 `RNGD_CHAT_MODEL`로 돌아가게 한다.
- **RAG 데이터 변경**: `knowledge.jsonl`이나 임베딩 모델을 바꾸는 작업 뒤에는 색인 재생성(`uv run python -m scripts.build_case_index --reset`) 작업을 둔다. `chroma_db`에는 `flood_knowledge` 하나만 남아야 한다.
- **엔드포인트 확인 작업**: RNGD 연결이 바뀌면 `scripts/check_endpoint.py`로 먼저 확인하는 작은 작업을 둔다. **(승인 필요)**
- **메일**: 메일 동작이 바뀌면 메일 정책(경고 발생·판독 결과·경고 해제·시스템 오류만, 대시보드 시뮬레이션은 `[시험]`)을 지키는지 테스트를 넣는다.

## 독자
작업 목록의 주 독자는 주니어 개발자다. 각 하위 작업만 읽어도 무엇을 해야 하는지 알 수 있게 쓴다.
