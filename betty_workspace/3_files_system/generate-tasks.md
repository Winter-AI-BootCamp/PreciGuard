# 규칙: PRD에서 작업 목록 만들기

## 목표
기존 PRD를 바탕으로, 구현 순서가 드러나는 단계별 작업 목록을 Markdown으로 만든다. 개발자가 이 목록을 위에서부터 하나씩 따라가면 기능이 완성되어야 한다.

## 출력
- **형식**: Markdown
- **위치**: `betty_workspace/tasks/`
- **파일 이름**: `tasks-<PRD 파일 이름>.md` (예: `prd-langgraph-rag.md` → `tasks-prd-langgraph-rag.md`)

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

- `betty_workspace/preciguard/graph.py` - LangGraph StateGraph 조립, 조건부 분기
- `betty_workspace/tests/test_graph_routing.py` - graph.py 분기 테스트
- `betty_workspace/preciguard/ingest.py` - 문서 청킹, 임베딩, Chroma 저장
- `betty_workspace/tests/test_ingest.py` - ingest.py 테스트

### Notes

- 테스트는 해당 코드와 짝을 맞춰 `betty_workspace/tests/`에 둔다.
- 테스트 실행: `betty_workspace` 폴더에서 `uv run pytest` (특정 파일만: `uv run pytest tests/test_ingest.py`)
- `.env`는 저장소 루트에 있다. 값은 읽지 않고, 코드가 실행할 때 불러온다.
- 환경 변수: `FURIOSA_RNGD_API`, `RNGD_BASE_URL`, `RNGD_CHAT_MODEL`, `RNGD_EMBED_BASE_URL`, `RNGD_EMBED_MODEL` (루트 `.env.example` 참고)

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
- **측정 작업**: NPU 측정 작업에는 측정 항목(그래프 전체 시간, 첫 토큰 시간, 초당 토큰 수, p95)과 반복 횟수(질문별 5회)를 하위 작업에 구체적으로 적는다.
- **reasoning 모델**: 생성 모델 `furiosa-ai/EXAONE-4.5-33B-FP8`은 reasoning 모델이다. 아래 작업을 빠뜨리지 않는다.
  - 노드별로 reasoning을 켜고 끄는 설정 (답변 생성만 켬, 질문 분석·평가는 끔)
  - 응답에서 생각 내용과 최종 답변을 분리하는 처리 (생각 내용이 답변·출처 판정에 섞이지 않게)
  - 첫 토큰 시간을 reasoning 첫 토큰과 답변 첫 토큰으로 나눠 기록
- **엔드포인트 확인 작업**: 구현 초기에 RNGD 채팅·임베딩 endpoint 연결, 스트리밍 지원, reasoning 끄는 방법을 확인하는 작은 작업을 먼저 둔다. **(승인 필요)**
- **이미지 입력**: PRD에서 범위에 넣은 경우에만 작업으로 만든다.

## 독자
작업 목록의 주 독자는 주니어 개발자다. 각 하위 작업만 읽어도 무엇을 해야 하는지 알 수 있게 쓴다.
