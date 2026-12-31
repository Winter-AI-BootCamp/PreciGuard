"""날씨 자동 감시 CLI: 실제 기상청 초단기실황으로 날씨 그래프를 정해진 시각마다 반복 실행한다.

실행: betty_workspace 폴더에서
    uv run python -m scripts.weather_monitor            # 계속 감시 (Ctrl+C로 종료)
    uv run python -m scripts.weather_monitor --once     # 한 번만 측정
    uv run python -m scripts.weather_monitor --no-npu   # NPU 없이 (사진 판정 대신 기상청 기준표, 영상 판정·상황 보고·조치 추천 생략)
    uv run python -m scripts.weather_monitor --no-rag   # 영상 감시 뒤 사례 기반 조치 추천을 만들지 않는다
    uv run python -m scripts.weather_monitor --no-mail       # 담당자 메일을 보내지 않는다
    uv run python -m scripts.weather_monitor --mail-dry-run  # 메일을 보내지 않고 results/mail_outbox/에 .eml로 저장
    uv run python -m scripts.weather_monitor --mail-test     # 시험 메일 한 통만 보내고 끝낸다

- 시작하자마자 한 번 측정하고, 이후 그래프가 정한 다음 측정 시각(next_check_at)마다 측정한다
  (정시 WEATHER_CHECK_TIMES, 강수 간격 3·2·1시간, 경고 뒤 1시간, 기상청 오류 30분).
- 경고면 그래프가 영상 감시(watch_video)와 상황 보고(describe_scene)까지 실행한다.
  NPU를 쓰고 문서 색인(Chroma flood_knowledge)이 있으면 영상 감시 뒤 비슷한 사례 3건·관련 규정 2건과 추천 조치도 만든다.
  경고가 이어지면 측정마다 다시 만든다.
- 기록: results/weather_log.jsonl, 상태: results/weather_monitor_status.json, 상황 보고 화면: results/scenes/
  대시보드(test_frontend/app.py) 사이드바의 '자동 감시' 창이 이 파일들을 읽는다.
- 화면 출력과 기록에는 오류 종류와 가려진 메시지만 남는다 (키·주소는 노드가 가림).
- 담당자 메일 (preciguard/notify.py): 루트 .env의 ALERT_SMTP_USERNAME, ALERT_SMTP_PASSWORD, ALERT_EMAIL_TO가
  모두 있으면 경고 발생(즉시)·판독 결과·경고 해제·시스템 오류(Langfuse trace id 포함) 메일을 보낸다.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from preciguard.clients import ChatClient, LocalEmbeddingClient
from preciguard.config import (
    MONITOR_LOG_PATH,
    MONITOR_SCENE_DIR,
    MONITOR_STATUS_PATH,
    RESULTS_DIR,
    Settings,
    load_settings,
    load_weather_settings,
)
from preciguard import tracing
from preciguard.ingest import Retriever, get_collection
from preciguard.monitor import EVENT_ALERT, EVENT_CONTINUE, EVENT_RELEASE, WeatherMonitor
from preciguard.notify import Notifier, OutboxSender, SmtpSender, load_mail_settings
from preciguard.nodes import RAGNodes
from preciguard.weather import KmaClient
from preciguard.weather_graph import build_weather_graph
from preciguard.weather_nodes import WeatherNodes

EVENT_TEXT = {EVENT_ALERT: "⚠ 경고 발생", EVENT_CONTINUE: "⚠ 경고 지속", EVENT_RELEASE: "✅ 경고 해제"}
PTYPE_TEXT = {"rain": "비", "snow": "눈", "mixed": "진눈깨비", "none": "맑음"}
MAIL_TEXT = {"alert_started": "경고 발생", "alert_result": "판독 결과", "release": "경고 해제",
             "system_error": "시스템 오류", "test": "시험"}
MAIL_OUTBOX = RESULTS_DIR / "mail_outbox"
DEFAULT_PLACE_GRID = (62, 124)  # 성남시 가천대학교


def place_text(nx: int, ny: int) -> str:
    place = f"기상청 격자 {nx},{ny}"
    return place + " · 성남시 가천대학교" if (nx, ny) == DEFAULT_PLACE_GRID else place


def level_text(level: str | None) -> str:
    """normal → 정상(정시 측정), 180m → 3시간 간격, 그 외 그대로."""
    if level == "normal":
        return "정상(정시 측정)"
    if level and level.endswith("m") and level[:-1].isdigit():
        minutes = int(level[:-1])
        return f"주의({minutes // 60}시간 간격)" if minutes % 60 == 0 else f"주의({minutes}분 간격)"
    return level or "-"


def format_record(r: dict[str, Any]) -> str:
    checked = (r.get("checked_at") or "-").replace("T", " ")[:16]
    nxt = (r.get("next_check_at") or "-").replace("T", " ")[:16]
    if r.get("error"):
        weather = f"관측 오류: {r['error']}"
    else:
        obs = (r.get("observed_at") or "-").replace("T", " ")[11:16]
        weather = f"관측 {obs} · {PTYPE_TEXT.get(r.get('precip_type', 'none'), '-')} {r.get('rn1_mm', 0):g}mm"
    level = "경고" if r.get("alert") else level_text(r.get("level"))
    line = f"[{checked}] {weather} · 판정 {level} · 다음 조회 {nxt} ({r.get('duration_sec', 0):.1f}초)"
    if r.get("event"):
        line += f"  {EVENT_TEXT[r['event']]}"
        if r.get("alert_reason") and r["event"] != EVENT_RELEASE:
            line += f" ({r['alert_reason']})"
    if r.get("video_status"):
        line += f"\n    영상 감시: {r['video_status']}"
        if r.get("video_confirmed_at") is not None:
            line += f" (영상 {r['video_confirmed_at']:.1f}초에 침수 확인, 수위 약 {r.get('video_depth_cm') or 0:.1f}cm)"
        elif r.get("video_note"):
            line += f" ({r['video_note']})"
    if r.get("scene_report"):
        line += "\n    상황 보고:\n      " + r["scene_report"].replace("\n", "\n      ")
    if r.get("rag_error"):
        line += f"\n    사례 검색·추천 오류: {r['rag_error']}"
    if "search_query" in r:
        cases = [f"{d.get('case_id')}({d.get('similarity', 0):.2f})" for d in r.get("documents") or []]
        rules = [f"{d.get('case_id')}({d.get('similarity', 0):.2f})" for d in r.get("rules") or []]
        line += f"\n    사례 검색: {r.get('search_query', '')} → {', '.join(cases) or '없음'}"
        line += f"\n    관련 규정: {', '.join(rules) or '없음'}"
        if r.get("rejected"):
            line += "\n    유사도 미달 제외: " + ", ".join(f"{d['doc_id']}({d['similarity']:.2f})" for d in r["rejected"])
        if r.get("no_evidence"):
            line += "\n    ※ 근거 문서 없이 만든 일반 권고"
        if r.get("unsourced_items"):
            line += f"\n    출처 없음 항목: {r['unsourced_items']}개"
    if r.get("recommend_error"):
        line += f"\n    추천 조치 실패 이유: {r['recommend_error']}"
    if r.get("final_answer"):
        line += "\n    조치 추천:\n      " + r["final_answer"].replace("\n", "\n      ")
    if r.get("mail"):
        sent = [f"{MAIL_TEXT.get(m['kind'], m['kind'])} {'보냄' if m['ok'] else '실패(' + m.get('error', '') + ')'}"
                for m in r["mail"]]
        line += "\n    메일: " + ", ".join(sent)
    if r.get("trace_id"):
        line += f"\n    Langfuse trace: {r.get('trace_url') or r['trace_id']}"
    return line


def build_rag_nodes(chat: ChatClient, settings: Settings) -> RAGNodes | None:
    """사례 검색·추천 노드. 사례 색인이 비었거나 준비에 실패하면 None (검색 없이 감시)."""
    try:
        collection = get_collection()
        if collection.count() == 0:
            print("사례 색인이 비어 있어 검색 없이 감시합니다 (scripts.build_case_index 먼저 실행)", file=sys.stderr)
            return None
        retriever = Retriever(LocalEmbeddingClient(settings), collection, top_k=settings.top_k)
        return RAGNodes(chat, retriever, settings)
    except Exception as exc:
        print(f"사례 검색을 준비하지 못해 검색 없이 감시합니다: {type(exc).__name__}", file=sys.stderr)
        return None


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="날씨 자동 감시 (기상청 초단기실황 → 날씨 그래프 반복 실행)")
    p.add_argument("--once", action="store_true", help="한 번만 측정하고 끝낸다")
    p.add_argument("--no-npu", action="store_true", help="NPU를 쓰지 않는다 (사진·영상 판정, 상황 보고, 조치 추천 생략)")
    p.add_argument("--no-rag", action="store_true", help="영상 감시 뒤 사례 기반 조치 추천을 만들지 않는다")
    p.add_argument("--no-mail", action="store_true", help="담당자 메일을 보내지 않는다")
    p.add_argument("--mail-dry-run", action="store_true",
                   help="메일을 보내지 않고 results/mail_outbox/에 .eml 파일로 저장한다")
    p.add_argument("--mail-test", action="store_true", help="시험 메일 한 통만 보내고 끝낸다")
    return p.parse_args(argv)


def build_notifier(args: argparse.Namespace, place: str) -> tuple[Notifier | None, str]:
    """메일 알림과 화면에 보일 설명. 끄거나 설정이 없으면 (None, 이유)."""
    if args.no_mail:
        return None, "안 씀 (--no-mail)"
    mail = load_mail_settings()
    if mail is None:
        return None, "안 씀 (.env의 ALERT_SMTP_USERNAME·ALERT_SMTP_PASSWORD·ALERT_EMAIL_TO 확인)"
    if args.mail_dry_run:
        return Notifier(OutboxSender(MAIL_OUTBOX), mail, place), f"파일로만 저장 ({MAIL_OUTBOX})"
    return Notifier(SmtpSender(mail), mail, place), f"받는 사람 {len(mail.to)}명 ({mail.host}:{mail.port})"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        weather_settings = load_weather_settings()
    except Exception as exc:
        print(f"기상청 설정을 불러오지 못했습니다: {type(exc).__name__} (루트 .env의 KMA_API_KEY 확인)",
              file=sys.stderr)
        return 2

    place = place_text(weather_settings.nx, weather_settings.ny)
    notifier, mail_text = build_notifier(args, place)
    if args.mail_test:
        if notifier is None:
            print(f"메일을 보낼 수 없습니다: {mail_text}", file=sys.stderr)
            return 2
        result = notifier.test()
        print(f"시험 메일: {'보냄' if result.ok else '실패 (' + result.error + ')'} · {mail_text}")
        if not result.ok and result.error in ("SMTPAuthenticationError", "SMTPServerDisconnected"):
            print("  → 로그인 단계 실패일 수 있습니다. Gmail은 계정 비밀번호가 아니라 앱 비밀번호가 필요하고, "
                  "ALERT_SMTP_USERNAME이 앱 비밀번호를 만든 계정과 같아야 합니다.", file=sys.stderr)
        return 0 if result.ok else 1

    chat = settings = None
    if not args.no_npu:
        try:
            settings = load_settings()
            chat = ChatClient(settings)
        except Exception as exc:
            print(f"RNGD 설정이 없어 NPU 없이 감시합니다: {type(exc).__name__}", file=sys.stderr)

    rag_nodes = build_rag_nodes(chat, settings) if chat is not None and not args.no_rag else None
    nodes = WeatherNodes(KmaClient(weather_settings), chat, settings, weather_settings)
    monitor = WeatherMonitor(
        build_weather_graph(nodes, rag_nodes),
        MONITOR_LOG_PATH,
        MONITOR_STATUS_PATH,
        MONITOR_SCENE_DIR,
        error_retry_minutes=weather_settings.error_retry_minutes,
        on_record=lambda r: print(format_record(r), flush=True),
        notifier=notifier,
    )
    times = ", ".join(t.strftime("%H:%M") for t in weather_settings.check_times)
    print(f"날씨 자동 감시 시작 · 격자 {weather_settings.nx},{weather_settings.ny} · 정시 {times} · "
          f"NPU {'사용' if chat else '안 씀'} · 사례 검색 {'사용' if rag_nodes else '안 씀'} · "
          f"메일 {mail_text} · 기록 {MONITOR_LOG_PATH}", flush=True)
    try:
        monitor.run_forever(max_runs=1 if args.once else None)
    except KeyboardInterrupt:
        print("감시를 종료합니다.")
    finally:
        tracing.flush()  # 마지막 측정의 trace를 보내고 끝낸다
    return 0


if __name__ == "__main__":
    sys.exit(main())
