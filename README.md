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

> 활성화하지 않고 `uv run streamlit run app.py`처럼 `uv run`을 앞에 붙여 실행해도 됩니다.

## 협업 규칙

### 브랜치
- `main`: 최종 버전. 형상관리 담당자가 합칩니다.
- `develop`: 팀원이 만든 기능을 모읍니다.
- `Feat/기능이름`: 각자 기능을 만듭니다. 합친 뒤 지웁니다.
- `test`: 자료와 시험 결과를 확인합니다.

### 작업 순서
1. `git switch develop` 후 `git pull`로 최신 상태를 받습니다.
2. `git switch -c Feat/기능이름`으로 브랜치를 만듭니다.
3. 작업하고 commit, push 합니다.
4. base를 `develop`으로 골라 Pull request를 만들고, 바꾼 내용을 적습니다.
5. CI가 통과하고 리뷰를 받으면, 만든 사람이 합치고 브랜치를 지웁니다.

### 약속
- 만드는 중인 Pull request는 Draft로 둡니다.
- CI가 도는 중이거나 실패하면 합칠 수 없습니다.
- 작업 전에 어떤 파일을 고칠지 서로 알리고, 작게 나눠 자주 합칩니다.
- API 키는 `.env`에만 넣고 올리지 않습니다.
- 라이브러리는 `uv add 이름`으로 넣고 `pyproject.toml`과 `uv.lock`을 함께 올립니다.
- Python은 3.12를 씁니다.
