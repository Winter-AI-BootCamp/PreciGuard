"""Rebuild the offline timeline from v3 and the frozen phase 7 image index."""
from collections import Counter, defaultdict
from datetime import datetime
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

BASE = Path(__file__).resolve().parents[1]
# Manually read at full resolution in the upper right of the original CCTV frames.
# AC4459 and AC4462 have the same group/fold, but different fixed views.
CLOCKS = {
    "AC4459-02": "2026-07-09 04:59:05", "AC4459-03": "2026-07-09 05:01:31",
    "AC4459-04": "2026-07-09 05:03:58", "AC4459_P04": "2026-07-09 05:06:25",
    "AC4462-02": "2026-07-09 05:33:11", "AC4462-03": "2026-07-09 05:36:40",
    "AC4462-04": "2026-07-09 05:40:08", "AC4462_P04": "2026-07-09 05:43:37",
}
VIEWS = {
    "AC4459": ("AC4459 · 건물과 난간", "우측 상단 CCTV 시계 직접 전사"),
    "AC4462": ("AC4462 · 보행로와 나무", "우측 상단 CCTV 시계 직접 전사"),
    "AC4467": ("AC4467 · 원당2교", "하단 CCTV 시계와 사진목록 시각 원표기 대조"),
    "K20200723-01": ("초량제1지하차도 02", "그림 7 하단 CCTV 시계와 사진목록 시각 원표기 대조"),
}


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f]


def build(source, phase7):
    with (source / "00_전체사진목록.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    images = read_jsonl(phase7 / "data/images.jsonl")
    obs = read_jsonl(phase7 / "phase5/input/observations.jsonl")
    assert len(images) == len(rows) == len(obs) == 803
    result, chains = {}, defaultdict(list)
    for row, im, meta in zip(rows, images, obs):
        key, bundle = row["사진ID"], row["묶음ID"]
        assert key == meta["id"] and key not in result and bundle == meta["bundle"]
        assert row["파일 SHA256"] == im["sha"] == meta["sha"]
        assert row["사진 경로"] == im["path"]
        reason = "고정 지점과 개별 사진의 선후 관계를 함께 입증할 근거 부족"
        if row["사진 종류"] == "블랙박스":
            reason = "이동식 카메라로 고정 지점 비교 제외"
        elif row["자료군"] == "수원 TSBOW":
            reason = "별도 영상의 대표 사진으로 영상 간 촬영 순서 미확인"
        elif key.startswith("AC"):
            reason = "검증된 화면 시각 없음. 포털 자료일과 미리보기 순번 제외"
        current = result[key] = dict(id=key, prev_id="", time="", prev_time="",
                                     delta_s=None, site="", basis=reason, mode="none")
        code = row["지점코드"]
        if code and row["자료군"] == "부산 71793":
            match = re.fullmatch(r"[EI]__\d+_(\d+)\^(\d{8}-\d{6})[-_](\d{8}-\d{6})_(\d+)",
                                 row["원자료 식별"])
            assert match and match[1] == code
            start, end = [datetime.strptime(match[i], "%Y%m%d-%H%M%S") for i in (2, 3)]
            number = int(match[4])
            assert start < end and str(start) == row["구간 시작"] and str(end) == row["구간 끝"]
            assert number == int(row["원본 구간 순번"])
            assert str(start.date()) == row["촬영일 확인분"]
            site = f"부산 71793 · {code} · {row['장소']}"
            value = f"{start}~{end} #{number}"
            basis = "부산 71793 원자료 식별자의 녹화 구간과 원본 구간 순번"
            kind = "sequence"
        elif key in CLOCKS or (bundle in ("AC4467", "K20200723-01") and row["시각 원표기"]):
            assert row["사진 종류"].startswith("CCTV")
            site, basis = VIEWS[bundle]
            value = CLOCKS.get(key) or (row["자료일"] + " " + row["시각 원표기"])
            start = end = datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
            number, kind = 0, "timestamp"
        else:
            continue
        assert hashlib.sha256((source / im["path"]).read_bytes()).hexdigest() == im["sha"]
        current.update(time=value, site=site, basis=basis + " · 같은 묶음의 첫 확인 사진")
        chain = (meta["group"], meta["fold"], bundle, site, start.date(), kind)
        chains[chain].append((start, end, number, key, basis))
    for chain, entries in chains.items():
        entries.sort()
        for past, now in zip(entries, entries[1:]):
            a, b, n, old_id, _ = past
            c, d, m, new_id, basis = now
            old, new = result[old_id], result[new_id]
            kind = chain[-1]
            if kind == "timestamp":
                assert a < c
                new["delta_s"] = int((c - a).total_seconds())
            elif (a, b) == (c, d):
                assert n < m
                basis += " · 같은 녹화 구간의 원본 순번 증가"
            else:
                assert b <= c
                basis += " · 서로 겹치지 않는 녹화 구간"
            new.update(prev_id=old_id, prev_time=old["time"], basis=basis, mode=kind)
    assert Counter(item["mode"] for item in result.values()) == {
        "timestamp": 13, "sequence": 116, "none": 674}
    return list(result.values())


if __name__ == "__main__":
    # Optional positional overrides: v3 directory, phase7 directory, output JSONL.
    paths = [BASE.parents[1] / "PreciGuard_전국확장_v3",
             BASE.parents[1] / "PreciGuard_RAG_7차" / "PreciGuard7",
             BASE / "data/timeline.jsonl"]
    paths[:len(sys.argv)-1] = map(Path, sys.argv[1:])
    source, phase7, target = paths
    data = build(source, phase7)
    if not target.exists():
        with target.open("x", encoding="utf-8", newline="\n") as out:
            for row in data:
                print(json.dumps(row, ensure_ascii=False), file=out)
    if read_jsonl(target) != data:
        raise ValueError(f"Existing output differs, preserved {target}")
    print(len(data), Counter(row["mode"] for row in data))
