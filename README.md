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
