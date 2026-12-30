"""pytest 공통 설정: betty_workspace 폴더를 import 경로에 추가하고, Langfuse 트레이싱을 끈다."""

import os
import sys
from pathlib import Path

# 테스트가 루트 .env의 Langfuse 키로 실제 trace를 보내지 않게 한다 (.env는 이미 있는 값을 덮어쓰지 않음)
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"

WORKSPACE = Path(__file__).resolve().parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))
