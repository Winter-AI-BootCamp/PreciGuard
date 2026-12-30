"""PreciGuard 8차. final.jsonl에서 비교·검증 그래프를 생성한다.

실행  python -B src/charts8.py
환경  Pillow와 맑은 고딕(Windows) 또는 Noto Sans CJK(리눅스)
"""
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
SIZE, SCALE = (1600, 1000), 2
INK, MUTED, PAPER, WHITE = "#142e47", "#485f76", "#edf3f7", "#ffffff"
GREEN, BLUE, PURPLE, RUST, GREY = "#007568", "#126491", "#7352b2", "#a9481b", "#667e9e"
MINT, PEACH, PALE, STROKE = "#e3f5ef", "#fff0e1", "#c8d9e9", "#dce7ee"
BOLD_COLORS = [GREEN, BLUE, PURPLE, RUST]
TITLES = ["과거 대응과 공식 자료", "과거 대응만", "공식 자료만", "보류"]
WEATHER = [("rain", "침수", 92), ("snow", "폭설", 80)]


@lru_cache(maxsize=None)
def font(size, bold):
    candidates = [
        Path("C:/Windows/Fonts") / ("malgunbd.ttf" if bold else "malgun.ttf"),
        Path("/usr/share/fonts/opentype/noto") / ("NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"),
    ]
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size * SCALE, index=1 if path.suffix == ".ttc" else 0)
    raise FileNotFoundError("맑은 고딕 또는 Noto Sans CJK 글꼴이 필요합니다.")


def pct(n, d):
    return f"{100*n/d:.2f}%" if d else "-"


def fraction(n, d):
    return f"{n} / {d}장" if d else "-"


def gap(new, old, n):
    if old == new:
        return "변화 없음"
    return f"{100*(new-old)/n:+.2f}%p"


def statistics(rows):
    n = len(rows)
    if n != 803 or len({r["id"] for r in rows}) != n:
        raise ValueError("중복 없는 사진 803장이 필요합니다.")
    for r in rows:
        if r["stage"] not in (1, 2, 3, 4) or r["weather"] not in ("rain", "snow"):
            raise ValueError(r["id"])
        for k in ("pair_ok", "top_hit", "old_hit"):
            if r[k] is not None and type(r[k]) is not bool:
                raise ValueError((r["id"], k))
        if (r["top_hit"] is None) != (r["old_hit"] is None):
            raise ValueError("7차와 8차 채점 대상이 다릅니다.")
        if (r["pair_ok"] is None) != (r["stage"] == 4 or r["top_hit"] is None):
            raise ValueError(f"표시 자료 채점 범위 오류 {r['id']}")
    old_hold = sum(r["old_hold"] for r in rows)
    if old_hold != 717:
        raise ValueError("7차 보류 건수를 확인하세요.")
    search = []
    for key, name, target in WEATHER:
        scored = [r for r in rows if r["weather"] == key and r["top_hit"] is not None]
        old = sum(r["old_hit"] for r in scored)
        new = sum(r["top_hit"] for r in scored)
        gained = sum(r["top_hit"] and not r["old_hit"] for r in scored)
        lost = sum(r["old_hit"] and not r["top_hit"] for r in scored)
        if (old, len(scored)) != {"rain": (301, 327), "snow": (100, 134)}[key]:
            raise ValueError(f"7차 {name} 검색 기준 확인이 필요합니다.")
        search.append((name, target, len(scored), old, new, gained, lost))

    def counts(group):
        m = len(group)
        k = sum(r["pair_ok"] is not None for r in group)
        h = sum(r["pair_ok"] is True for r in group)
        return m, k, h

    stages = [counts([r for r in rows if r["stage"] == i]) for i in range(1, 5)]
    shown = [r for r in rows if r["stage"] < 4]
    by_weather = [counts([r for r in shown if r["weather"] == k]) for k, _, _ in WEATHER]
    return dict(n=n, old_hold=old_hold, hold=stages[3][0], search=search,
                stages=stages, shown=counts(shown), by_weather=by_weather)


class Chart:
    def __init__(self, number, title, sub):
        self.canvas = Image.new("RGB", tuple(i*SCALE for i in SIZE), PAPER)
        self.draw = ImageDraw.Draw(self.canvas)
        self.box(0, 0, 1600, 147, INK)
        self.text(50, 32, "PRECIGUARD    /    RAG    ·    8차 검증", 19, "#8adbd0", True)
        self.text(1548, 32, f"0{number}    /    02", 20, PALE, True, "r")
        self.text(49, 76, title, 39, WHITE, True)
        self.text(51, 121, sub, 21, PALE, limit=1497)

    def box(self, x, y, w, h, color, radius=0):
        if w <= 0 or h <= 0:
            return
        coords = tuple(round(i*SCALE) for i in (x, y, x+w, y+h))
        self.draw.rounded_rectangle(coords, radius=round(min(radius, w/2, h/2)*SCALE), fill=color)

    def text(self, x, y, s, size=21, color=INK, bold=False, align="l", limit=None):
        s = str(s)
        f = font(size, bold)
        x0, y0, x1, y1 = self.draw.textbbox((0, 0), s, font=f)
        width, height = x1-x0, y1-y0
        if limit is not None and width > limit*SCALE:
            raise ValueError(f"문자열 너비 초과 {width/SCALE} > {limit}  {s}")
        dx = round(x*SCALE - width*{"l": 0, "m": .5, "r": 1}[align])
        dy = round(y*SCALE - height/2)
        if dx < 0 or dy < 0 or dx + width > self.canvas.width or dy + height > self.canvas.height:
            raise ValueError(f"문자열 화면 이탈 {s}")
        self.draw.text((dx-x0, dy-y0), s, font=f, fill=color)

    def pill(self, right, y, label, passed):
        w = self.draw.textlength(label, font=font(19, True))/SCALE + 36
        self.box(right-w, y-21, w, 42, MINT if passed else PEACH, 10)
        self.text(right-w/2, y, label, 19, GREEN if passed else RUST, True, "m")

    def bars(self, x, y, width, cutoff, old, new, n, color):
        for j, v in enumerate((old, new)):
            mid = y+64*j
            self.text(x, mid, f"{7+j}차", 23, INK if not j else color, True)
            self.box(x+74, mid-15, width, 30, PAPER, 6)
            self.box(x+74, mid-15, width*v/n, 30, GREY if not j else color, 6)
            self.text(x+width+217, mid, pct(v,n), 28, INK if not j else color, True, "r", 135)
            self.text(x+width+365, mid, fraction(v,n), 21, MUTED, j==1, "r", 136)
        marker = x+74+width*cutoff/100
        self.text(marker, y-48, f"{cutoff}%", 19, RUST, True, "m")
        for top in range(y-31, y+96, 13):
            self.box(marker-2.5, top, 5, 8, WHITE)
            self.box(marker-1.5, top, 3, 8, RUST)

    def footer(self, lines):
        self.box(44, 821, 1512, 143, INK, 16)
        for j, (key, body) in enumerate(lines):
            self.text(75, 865+54*j, key, 21, "#8adbd0", True, limit=192)
            self.text(282, 865+54*j, body, 21, WHITE, limit=1245)

    def image(self):
        return self.canvas.resize(SIZE, Image.Resampling.LANCZOS)


def comparison(s):
    n, old, new = s["n"], s["old_hold"], s["hold"]
    c = Chart(1, "7차와 8차 비교   |   보류율과 과거 대응 검색 적중률",
              "보류율은 전체 사진에서 계산했습니다. 검색은 정답이 연결된 사진 461장에 대해 보류 여부와 관계없이 1순위 후보를 채점했습니다.")
    c.box(44, 167, 1512, 267, WHITE, 16)
    c.text(74, 210, "전체 사진 보류율", 29, INK, True)
    c.text(334, 211, "7차 답변 보류   /   8차 4단계 보류", 20, MUTED)
    passed = 100*new <= 30*n
    color = GREEN if passed else RUST
    c.pill(1525, 210, f"목표 30% 이하   ·   {30*n//100}장 이하   ·   "+("달성" if passed else "미달"), passed)
    c.bars(75, 309, 766, 30, old, new, n, color)
    c.box(1242, 262, 282, 135, MINT if passed else PEACH, 12)
    c.text(1383, 305, gap(new, old, n), 34, color, True, "m", 268)
    change = f"보류 {abs(new-old)}장 " + ("감소" if new < old else "증가") if old != new else "보류 장수 동일"
    c.text(1383, 358, change, 21, INK, True, "m")

    for j, (name, target, total, old, new, gained, lost) in enumerate(s["search"]):
        x = (44, 811)[j]
        required = (total*target+99)//100
        passed = new >= required
        color = GREEN if passed else RUST
        c.box(x, 453, 745, 348, WHITE, 16)
        c.text(x+29, 497, f"{name} 1순위 적중률", 28, INK, True)
        goal = "92% 유지" if name == "침수" else "80% 이상"
        c.pill(x+715, 497, f"목표 {goal}   ·   {required}장 이상   ·   "+("달성" if passed else "미달"), passed)
        c.bars(x+30, 604, 317, target, old, new, total, color)
        c.box(x+25, 719, 695, 58, PAPER, 9)
        c.text(x+43, 748, gap(new,old,total), 23, color, True, limit=170)
        result = f"새 적중 {gained}장   ·   새 오답 {lost}장" if gained or lost else "사진별 적중 여부 동일"
        c.text(x+696, 748, result, 20, MUTED, True, "r", 440)

    c.footer([
        ("채점 기준", "7차와 같은 복수 정답 중 하나를 맞히면 적중입니다. 점선은 각 지표의 목표이며, 달성 여부는 반올림 전에 판정했습니다."),
        ("해석 범위", "8차는 과거 대응이나 공식 자료 한 가지만 표시해도 보류에서 제외합니다. 보류율 감소만으로 근거의 적합성을 판단할 수 없습니다."),
    ])
    return c.image()


def evidence(s):
    n = s["n"]
    m, k, h = s["shown"]
    c = Chart(2, "8차 표시 근거   |   단계별 분포와 적합률",
              "적합률은 근거를 표시하고 정답과 대조할 수 있었던 사진만으로 계산했습니다. 한 장에 두 근거가 있으면 둘 다 맞아야 적합합니다.")
    badges = [
        ("근거 표시", f"{m}장", f"전체의 {pct(m,n)}", INK),
        ("표시 후 채점 가능", f"{k}장", f"표시 중 {pct(k,m)}", BLUE),
        ("표시 후 미채점", f"{m-k}장", "정답 미연결", RUST),
        ("표시 근거 모두 적합", pct(h,k), fraction(h,k), GREEN),
    ]
    for j, (title, value, desc, color) in enumerate(badges):
        x = 44+382*j
        c.box(x, 167, 366, 122, WHITE, 15)
        c.text(x+21, 201, title, 20, MUTED, True)
        c.text(x+21, 251, value, 35, color, True, limit=160)
        c.text(x+344, 252, desc, 19, MUTED, True, "r", 174)

    c.box(44, 309, 1512, 376, WHITE, 16)
    c.text(74, 349, "표시 단계", 21, MUTED, True)
    for x, title in [(674, "전체 803장 중 비중"), (831, "사진 수"), (986, "채점 가능"),
                     (1135, "미채점"), (1356, "적합 / 채점"), (1525, "적합률")]:
        c.text(x, 349, title, 20, MUTED, True, "r")
    c.box(73, 378, 1453, 2, STROKE)
    for j, (a, b, good) in enumerate(s["stages"]):
        y = 416+73*j
        color = BOLD_COLORS[j]
        c.box(74, y-20, 40, 40, color, 9)
        c.text(94, y, str(j+1), 22, WHITE, True, "m")
        c.text(133, y, TITLES[j], 22, INK, True, limit=253)
        c.box(397, y-11, 161, 22, PAPER, 5)
        c.box(397, y-11, 161*a/n, 22, color, 5)
        c.text(674, y, pct(a,n), 23, color, True, "r", 108)
        c.text(831, y, f"{a}장", 23, INK, True, "r")
        if j < 3:
            c.text(986, y, f"{b}장", 22, BLUE, True, "r")
            c.text(1135, y, f"{a-b}장", 22, RUST, True, "r")
            c.text(1356, y, fraction(good,b), 22, MUTED, True, "r")
            c.text(1525, y, pct(good,b), 24, GREEN, True, "r", 148)
            c.box(74, y+36, 1452, 1, STROKE)
        else:
            c.text(1525, y, "표시 근거 없음   ·   적합률 계산에서 제외", 21, MUTED, False, "r")

    for j, (_, name, _) in enumerate(WEATHER):
        x = (44, 811)[j]
        total, scored, good = s["by_weather"][j]
        c.box(x, 704, 745, 97, WHITE, 15)
        c.text(x+29, 752, name, 26, INK, True)
        desc = f"표시 {total}장   ·   미채점 {total-scored}장"
        c.text(x+126, 752, desc, 20, MUTED, True, limit=299)
        c.text(x+556, 752, fraction(good,scored), 21, MUTED, True, "r", 159)
        c.text(x+717, 752, pct(good,scored), 27, GREEN, True, "r", 151)
    c.footer([
        ("표시한 사진", f"{m}장 중 {h}장은 근거가 모두 맞았고 {k-h}장은 하나 이상 맞지 않았습니다. 정답 미연결 {m-k}장은 적합 여부를 알 수 없습니다."),
        ("해석 범위", f"2·3단계는 한 종류만 채점하며 2단계의 채점 대상은 {s['stages'][1][1]}장입니다. 실제 현장 판단의 정확성이나 조치의 효과는 평가하지 않았습니다."),
    ])
    return c.image()


def save_checked(path, image):
    data = BytesIO()
    image.save(data, format="PNG")
    if not path.exists():
        with path.open("xb") as f:
            f.write(data.getvalue())
    with Image.open(path) as check:
        check.load()
        if check.format != "PNG" or check.size != SIZE or check.tobytes() != image.tobytes():
            raise ValueError(f"저장 결과 불일치 {path}")
    print(path.name, path.stat().st_size, "bytes", SIZE)


def main():
    with (ROOT/"results/final.jsonl").open(encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    stats = statistics(rows)
    print(stats)
    first, second = comparison(stats), evidence(stats)
    OUT.mkdir(exist_ok=True)
    save_checked(OUT/"01_개선전후.png", first)
    save_checked(OUT/"02_근거유형.png", second)


if __name__ == "__main__":
    main()
