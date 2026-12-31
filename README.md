# PreciGuard

## 개발 환경 설정 (uv)

### 1. uv 설치 (최초 1회)
- Windows (PowerShell):
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- macOS / Linux:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

### 2. 의존성 설치
```bash
uv sync
```

### 3. 가상환경 활성화
- Windows (PowerShell): `.venv\Scripts\activate`
- macOS / Linux: `source .venv/bin/activate`

> 활성화하지 않고 `uv run streamlit run test_frontend/app.py`처럼 `uv run`을 앞에 붙여 실행해도 됩니다.
> 실행 명령은 모두 `betty_workspace` 폴더에서 입력합니다.

### 4. `.env` 설정
루트의 `.env.example`을 `.env`로 복사한 뒤 값을 채웁니다. `.env`는 git에 올리지 않습니다.

| 구분 | 변수 | 설명 |
|---|---|---|
| 필수 | `FURIOSA_RNGD_API`, `RNGD_BASE_URL`, `RNGD_CHAT_MODEL` | RNGD(NPU) 채팅 endpoint와 기본 모델 |
| 필수 | `KMA_API_KEY` | 기상청 초단기실황 인증키 (실제 날씨 측정, 자동 감시) |
| 선택 | `RNGD_DEPTH_MODEL`, `RNGD_SCENE_MODEL`, `RNGD_GENERATE_MODEL` | 노드별 모델. 비우면 `RNGD_CHAT_MODEL` |
| 선택 | `LOCAL_EMBED_MODEL`, `RAG_MIN_SIMILARITY` | 로컬 임베딩 모델(기본 `jhgan/ko-sbert-multitask`), 근거 채택 최소 유사도(기본 0.55) |
| 선택 | `ALERT_SMTP_USERNAME`, `ALERT_SMTP_PASSWORD`, `ALERT_EMAIL_TO` | 담당자 메일. 세 값이 모두 있어야 메일이 켜짐 (Gmail은 앱 비밀번호) |
| 선택 | `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | Langfuse 트레이싱 |
| 선택 | `WEATHER_*` | 감시 지점 격자, 정시 측정 시각, 감시 영상 등 (`.env.example` 주석 참고) |

### 5. 검색 문서 색인 (최초 1회)
```bash
cd betty_workspace
uv run python -m scripts.build_case_index --reset
```
- `data/cases/knowledge.jsonl`(실제 사례 59건 + 규정·지침 92건)을 Chroma 컬렉션 `flood_knowledge`에 넣습니다.
- 처음 실행할 때 로컬 임베딩 모델(약 440MB)을 내려받고, 그 뒤로는 캐시에서 읽어 인터넷 없이 동작합니다.
- 임베딩 모델이나 `knowledge.jsonl`을 바꾸면 다시 실행합니다.

## 주요 기능

PreciGuard는 지하차도 침수·폭설을 자동으로 감시하고, 경고가 나면 영상으로 확인한 뒤 관리자에게 조치를 추천하는 시스템입니다. 모든 단계는 LangGraph 그래프(`preciguard/weather_graph.py`) 하나로 이어집니다.

1. **날씨 자동 조회**: 기상청 초단기실황으로 감시 지점(기본: 성남시 가천대학교)의 강수형태와 시간당 강수량을 가져옵니다. 정시(기본 00:10·06:10·12:10·18:10)와 위험도에 따라 다음 조회 시각을 정합니다.
2. **경고 판정**: 시간당 강수량 40mm 이상이면 바로 경고합니다. 그보다 낮으면 CCTV 사진으로 물·눈 깊이를 NPU로 추정해 4cm 이상이면 경고하고, 깊이에 따라 다음 조회 간격(1~3시간)을 정합니다.
3. **영상 판독**: 경고가 나면 CCTV 영상을 실시간으로 보며 차오르는 높이를 NPU로 판정해 침수를 확인합니다.
4. **상황 보고**: 침수가 처음 확인된 화면으로 침수 상황, 주변 상황, 주변 구조물을 글로 정리합니다.
5. **사례·규정 기반 조치 추천 (RAG)**
   - 상황 보고로 비슷한 **실제 사례 3건**과 **관련 규정·지침 2건**을 찾습니다 (로컬 임베딩 모델, 같은 강수형태 우선).
   - 유사도 0.55 미만인 문서는 근거로 쓰지 않습니다.
   - 사례 대응과 규정을 근거로 `[통제 여부] [즉시 조치] [보고·전파]` 형식의 추천 조치를 만들고, 항목마다 근거 번호를 붙입니다.
   - 근거 번호가 맞지 않는 항목에는 `(출처 없음)`을, 근거가 하나도 없으면 "출처 없이 만든 일반 권고"라는 안내를 붙입니다.
6. **담당자 메일**: 경고 발생, 판독 결과(상황 보고·사례·규정·추천 조치·침수 화면 첨부), 경고 해제, 시스템 오류를 메일로 보냅니다. 경고가 이어지는 동안에는 다시 보내지 않습니다.
7. **Langfuse 트레이싱** (선택): 측정 1회를 trace 1개로 남겨 노드별 입력·출력·시간과 NPU 호출을 확인할 수 있습니다.

### 단계별 사용 모델
| 단계 (노드) | 모델 | 설정 |
|---|---|---|
| 사진·영상 깊이 판정 (`estimate_depth`, `watch_video`) | RNGD 채팅 모델 | `RNGD_DEPTH_MODEL` (비우면 `RNGD_CHAT_MODEL`) |
| 상황 보고 (`describe_scene`) | RNGD 채팅 모델 (이미지 입력) | `RNGD_SCENE_MODEL` |
| 추천 조치 생성 (`generate`) | RNGD 채팅 모델 | `RNGD_GENERATE_MODEL` |
| 문서 검색 임베딩 (`retrieve`) | 로컬 `jhgan/ko-sbert-multitask` | `LOCAL_EMBED_MODEL` |

## 대시보드로 사용하기

```bash
cd betty_workspace
uv run streamlit run test_frontend/app.py
```

이 명령으로 대시보드를 띄우면 브라우저에서 PreciGuard를 **실제로 사용할 수 있습니다.** 실제 기상청 관측값과 RNGD(NPU)로 위 기능이 모두 그대로 동작합니다.

> 반드시 `betty_workspace` 폴더에서 실행합니다. 루트에서 실행하면 `File does not exist: test_frontend\app.py` 오류가 납니다.

대시보드에서 할 수 있는 일:
- **실제 날씨**: 지금 기상청 관측값으로 측정하고, 경고 여부와 앞으로의 조회 일정 4회를 봅니다.
- **시뮬레이션**: 강수형태, 시간당 강수량, 측정 날짜·시각, CCTV 사진을 골라 경고 상황을 재현합니다.
- **🎥 비디오 판독**: 경고 뒤 영상 판독 진행, 수위 추이 그래프, 상황 보고, 사례·규정과 추천 조치를 봅니다. '정지'로 판독을 멈추고, 시뮬레이션에서는 '🔁 다시 보기'로 영상과 NPU 판정을 처음부터 다시 할 수 있습니다.
- **사진 전체 점검** (시뮬레이션): 모든 테스트 사진의 깊이를 NPU로 한 번에 추정합니다. 점검 중에는 버튼과 설정이 잠깁니다.
- **자동 감시 상태** (사이드바): 아래 자동 감시 프로그램의 마지막 조회, 다음 조회, 최근 기록, 마지막 조치 추천을 봅니다.
- **담당자 메일**: `.env`에 메일 설정이 있으면 경고 발생, 판독 결과, 경고 해제 메일을 보냅니다. 시뮬레이션 메일은 제목에 `[시험]`이 붙습니다.

사이드바의 'NPU 사용'을 끄면 NPU 없이 기상청 기준표로만 판정하고, '사례 기반 조치 추천'을 끄면 조치 추천을 만들지 않습니다.

## 자동 감시 (백그라운드)

```bash
cd betty_workspace
uv run python -m scripts.weather_monitor
```
- 켜 두면 정해진 시각마다 스스로 날씨를 조회하고, 경고가 나면 영상 판독부터 메일까지 진행합니다.
- 기록은 `results/weather_log.jsonl`, 상태는 `results/weather_monitor_status.json`에 남고 대시보드 사이드바에서 볼 수 있습니다.

| 옵션 | 설명 |
|---|---|
| `--once` | 한 번만 측정하고 끝냅니다 |
| `--mail-test` | 시험 메일 한 통만 보내고 끝냅니다 (메일 설정 확인용) |
| `--mail-dry-run` | 메일을 보내지 않고 `.eml` 파일로 저장합니다 |
| `--no-mail` | 메일을 보내지 않습니다 |
| `--no-npu` | NPU 없이 기상청 기준표로만 판정합니다 |
| `--no-rag` | 조치 추천을 만들지 않습니다 |

## 테스트
```bash
cd betty_workspace
uv run pytest -q
```
