"""깃허브에 올릴 때마다 자동으로 하는 검사(CI). 하나라도 틀리면 실패로 끝난다."""
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
bad = []


def check(name, errors):
    print(("통과" if not errors else "실패"), "-", name)
    for e in errors[:10]:
        print("    ", e)
    bad.extend(errors)


if not (ROOT / "data").exists():
    print("건너뜀 - 이 브랜치에는 RAG 자료가 아직 없음")
else:
    rows = [json.loads(x) for x in (ROOT / "data/RAG_목록.jsonl").read_text(encoding="utf-8").splitlines()]
    listed = {r["파일"] for r in rows}
    real = {f"{d}/{p.name}" for d in ("홍수", "대설") for p in (ROOT / "data" / d).glob("*.md")}
    check(f"RAG 파일이 목록과 같음 (홍수 {sum(x.startswith('홍수') for x in real)}, 대설 {sum(x.startswith('대설') for x in real)})",
          [f"파일 없음: {x}" for x in sorted(listed - real)] + [f"목록에 없음: {x}" for x in sorted(real - listed)]
          + ([] if len({r["id"] for r in rows}) == len(rows) else ["id가 겹침"]))

    errors = []
    for f in sorted(real):
        text = (ROOT / "data" / f).read_text(encoding="utf-8")
        for part in ("상황 설명", "대응책", "출처"):
            if not re.search(rf"(?m)^## {part}\n+(?!#)\S", text):
                errors.append(f"'{part}' 없음: {f}")
    check("파일마다 상황 설명, 대응책, 출처가 있음", errors)


    def table(name):
        with open(ROOT / "test" / name, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))


    q, p = table("시험질문_20개.csv"), table("사진시험_정답표.csv")
    check("시험 질문 20개와 사진 정답 12개",
          ([] if len(q) == 20 and all(r["질문"] and r["정답"] for r in q) else ["질문이 20개가 아니거나 빈칸이 있음"])
          + ([] if len(p) == 12 and all(r["사진파일"] and r["정답"] for r in p) else ["사진 정답이 12개가 아니거나 빈칸이 있음"]))

files = [x for x in subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True).stdout.decode().split("\0") if x]
errors = [f"올리면 안 되는 파일: {f}" for f in files
          if Path(f).name in (".env", ".DS_Store") or f.endswith((".pem", ".key")) or f.startswith("test_images/")]
for f in files:
    path = ROOT / f
    if path.is_file() and path.stat().st_size < 2_000_000 and re.search(rb"furiosa-[A-Za-z0-9]{30,}", path.read_bytes()):
        errors.append(f"API 키가 들어 있음: {f}")
check("API 키와 올리면 안 되는 파일이 없음", errors)

errors = []
for f in files:
    if f.endswith(".py") and (ROOT / f).is_file():
        try:
            compile((ROOT / f).read_text(encoding="utf-8"), f, "exec")
        except SyntaxError as e:
            errors.append(f"문법 오류: {f} {e.lineno}번째 줄")
check("파이썬 코드에 문법 오류가 없음", errors)

print("\n결과:", "모두 통과" if not bad else f"{len(bad)}개 문제 발견")
sys.exit(bool(bad))
