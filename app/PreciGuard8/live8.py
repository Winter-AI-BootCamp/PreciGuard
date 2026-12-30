"""8차 신규 사진 추론. 기존 평가 사진의 성능 측정에는 사용하지 않는다.

python -B live8.py --photo current.jpg --weights kelip --env .env
python -B live8.py --photo current.jpg --weights kelip --env .env --previous earlier.jpg --same-camera --previous-time 2026-12-30T10:00:00+09:00 --current-time 2026-12-30T10:05:00+09:00

--weights는 KeLiP 폴더다. 5종 한국어 인코더는 base7/phase5/weights 또는
PRECIGUARD_WEIGHTS에서 읽는다. --text-weights는 이 명령에서만 환경 변수를 지정한다.
"""
from datetime import datetime
from pathlib import Path
import argparse
import hashlib
import json
import os
import re

SNOW_SHA = "82aa42ea7a671114b97e909c3ab8176a9d9d1169b20dcd29627b1879b34a1abd"
SOURCE_MODELS = ("furiosa-ai/gemma-4-31B-it-FP8-block", "furiosa-ai/EXAONE-4.5-33B-FP8")


def _timestamp(value):
    # Reject date-only strings. Interpret two naive times in the camera's local clock.
    pattern = r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d(?:\.\d{1,6})?)?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)?"
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError("촬영 시각 형식")
    return datetime.fromisoformat(value)


def _previous_path(current, previous, same_camera, previous_time, current_time):
    if previous is None:
        if previous_time is not None or same_camera:
            raise ValueError("비교 사진 누락")
        if current_time is not None:
            _timestamp(current_time)
        return None
    if same_camera is not True:
        raise ValueError("동일 카메라 미확인")
    old, now = _timestamp(previous_time), _timestamp(current_time)
    if old.date() != now.date() or old.utcoffset() != now.utcoffset() or not old < now:
        raise ValueError("촬영 순서 또는 날짜")
    before = Path(previous).resolve(strict=True)
    if before.samefile(current):
        raise ValueError("동일 파일")
    return before


def _hold(app, reason):
    # Do not return API error text, private paths, image data, or credentials.
    if app is not None:
        try:
            row = app.hold(reason)
            if row["stage"] == 4 and row.get("case") is None and row.get("rule") is None:
                return row
        except Exception:
            pass
    return dict(stage=4, case=None, rule=None, reason=reason,
                requires_human=True, answer=None)


def camera(photo, weights, env=None, *, previous=None, same_camera=False,
           previous_time=None, current_time=None):
    """Return app8.decide's review object, or stage 4 on any failed check.

    Only the comparison reader sees the previous photo. Its result never
    alters the raw top-one case. No timestamps or file names enter prompts.
    """
    app = None
    reason = "입력 사진 또는 비교 시각 확인 필요"
    try:
        current = Path(photo).resolve(strict=True)
        before = _previous_path(current, previous, same_camera, previous_time, current_time)
        raw = current.read_bytes()
        old = before.read_bytes() if before is not None else None
        if old == raw:
            raise ValueError("동일한 사진")
        reason = "검색 환경 또는 모델 검증 실패"
        import app8 as a
        app = a
        pg = a.pg
        import image8
        import snow_detail8
        from src import snow_rank

        if not __debug__:
            raise RuntimeError("무결성 검사 필요")
        pg.startup7()
        if (pg.MODEL, pg.EXA) != SOURCE_MODELS or (image8.MODEL, snow_detail8.SNMODEL) != SOURCE_MODELS:
            raise ValueError("판독 모델 확인")
        if pg.hc(snow_rank.WEIGHTS) != SNOW_SHA:
            raise ValueError("폭설 가중치 확인")
        kelip = Path(weights).resolve(strict=True)
        if not all((kelip / f).is_file() for f in ("tokenizer.json", "pytorch_model.bin")):
            raise ValueError("KeLiP 파일 확인")

        reason = "관측 또는 사진 판독 검증 실패"
        frame = pg.photo_payload(raw)
        if old is not None:
            pg.photo_payload(old)
        key = pg.credentials(env)
        x = pg.clean_obs(pg.observe(key, frame))
        if any(re.search(r"\d|(?:센티|밀리)미터|[cm]m\b", x[k], re.I) for k in ("exa","gem")):
            raise ValueError("사진에서 수치 추정 금지")
        gem = pg.first_tag(key, frame)
        exa = pg.secondary(key, frame)
        snow = pg.special(key, frame) if pg.use(x, gem, exa) else "-"

        reason = "후보 검색 또는 입력 무결성 확인 필요"
        vec = pg.prepare(x, current, kelip)
        if pg.hc(current) != hashlib.sha256(raw).hexdigest():
            raise ValueError("현재 사진 변경")
        prior, gate = pg.online(x, vec, pg.load_recipe(), pg.feats()[1], gem, exa, snow)
        prior = dict(prior, status=gate["status"], reason=gate["reason"])
        for name, value in (("gem_tag",gem), ("exa_tag",exa), ("snow_tag",snow)):
            if prior.get(name, value) != value:
                raise ValueError("판독 불일치")
            prior[name] = value
        vectors, views, _, scores = vec
        C, R = pg.average(scores)
        top = snow_rank.predict_new(x, gem, exa, snow, vectors, views, prior)
        if top not in pg.ids or (not snow_rank.active(prior) and top != prior["top1"]):
            raise ValueError("허용되지 않은 순위 변경")

        reason = "장면 또는 시점 비교 판독 검증 실패"
        route = prior["predicted"]
        if route not in ("snow","rain"):
            raise ValueError("재난 판독 불명")
        single_tag = image8.judge(key, raw, route)
        pair_tag = image8.judge(key, raw, "pair", old) if old is not None else "-"
        detail_tag = "XX"
        if route == "snow":
            for attempt in range(2):
                try:
                    detail_tag = snow_detail8.snow_detail(key, raw)
                    break
                except RuntimeError as exc:
                    if str(exc) not in ("invalid_tag","HTTP_429","HTTP_500","HTTP_503"):
                        raise
                    if attempt == 0:
                        import time
                        time.sleep(.5)
        if pg.hc(current) != hashlib.sha256(raw).hexdigest():
            raise ValueError("현재 사진 변경")
        if before is not None and pg.hc(before) != hashlib.sha256(old).hexdigest():
            raise ValueError("비교 사진 변경")

        reason = "대응 기록 또는 공식 자료 무결성 확인 필요"
        result = a.decide(x, prior, top, C[0], R[0], single_tag, pair_tag, detail_tag)
        if before is not None:
            result["time"] = dict(change=a.CHANGE[pair_tag],prev_time=previous_time,time=current_time,
                                  delta_s=(_timestamp(current_time)-_timestamp(previous_time)).total_seconds())
        stage = result["stage"]
        if type(stage) is not int or stage not in (1,2,3,4):
            raise ValueError("잘못된 표시 단계")
        case, rule = result.get("case"), result.get("rule")
        if (case is not None, rule is not None) != (stage in (1,2), stage in (1,3)):
            raise ValueError("표시 단계 불일치")
        if case is not None and case != pg.cases[pg.ids.index(top)]:
            raise ValueError("현재 순위와 대응 기록 불일치")
        if rule is not None and rule not in pg.rules:
            raise ValueError("등록된 원문 확인 필요")
        json.dumps(result, allow_nan=False)
        return result
    except Exception:
        return _hold(app, reason)


def main():
    parser = argparse.ArgumentParser(description="PreciGuard 8차 신규 사진 검토", allow_abbrev=False)
    parser.add_argument("--photo", type=Path, required=True, help="현재 사진")
    parser.add_argument("--weights", type=Path, required=True, help="KeLiP 폴더")
    parser.add_argument("--text-weights", type=Path, help="5종 한국어 인코더 폴더")
    parser.add_argument("--encoder-site", type=Path, help="현재 Python 전용 라이브러리 경로. Chroma 하위 프로세스와 분리")
    parser.add_argument("--env", type=Path, help="프로젝트 .env 경로")
    parser.add_argument("--previous", type=Path, help="같은 카메라의 직전 사진")
    parser.add_argument("--same-camera", action="store_true", help="같은 카메라와 시야임을 확인")
    parser.add_argument("--previous-time", help="직전 촬영 시각 (ISO 8601)")
    parser.add_argument("--current-time", help="현재 촬영 시각 (ISO 8601)")
    args = vars(parser.parse_args())
    site = args.pop("encoder_site")
    if site is not None:
        import sys
        site = site.resolve(strict=True)
        if not (site/"transformers"/"__init__.py").is_file():
            parser.error("transformers 경로를 확인하세요")
        sys.path.insert(0,str(site))
    text_weights = args.pop("text_weights")
    if text_weights is not None:
        os.environ["PRECIGUARD_WEIGHTS"] = str(text_weights.resolve())
    print(json.dumps(camera(**args), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
