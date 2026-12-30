"""Grouped OOF snow case ranking. This module only proposes a case ID.
All publication and incident safety checks must still run independently.
"""
from pathlib import Path
import json
import re
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "base7"
WEIGHTS = ROOT / "data" / "snow_rank.npz"
VECTORS = tuple(f"{model}_{reader}" for model in ("rom","bem","kr","cb","cr")
                for reader in ("exa","gem"))
CODES = "SWCILFAJ"
TAGS = "DKQEMPNTRHUWBXY-"
PROBES = (
    r"정체|밀려|혼잡|교통량|줄지|줄을|줄서|늘어서|행렬|통행.{0,3}(제한|불가)",
    r"미끄|결빙|빙판|살얼음|얼음|얼어|헛바퀴",
    r"산길|고개|산간|산악|언덕|경사|비탈|오르막|내리막",
    r"제설|살포|염화|눈을.{0,4}(치우|쓸|밀)",
    r"보행|횡단|사람|우산|걷|발밑|골목|이면도로|인도 위|보도 위",
    r"차량|자동차|승용차|차들|버스|트럭",
)
MODELS = {"gem": "furiosa-ai/gemma-4-31B-it-FP8-block",
          "exa": "furiosa-ai/EXAONE-4.5-33B-FP8"}


def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream]


def active(prior):
    if prior["predicted"] not in ("rain","snow") or not all(
            re.fullmatch(r"CASE-(?:00[1-9]|0[1-4][0-9]|05[0-9])",prior[k])
            for k in ("base","top1")):
        raise ValueError("invalid stage 7 prior")
    return prior["predicted"] == "snow" and all(
        27 <= int(prior[k].split("-")[1]) <= 59 for k in ("base","top1")
    )


def unit(x):
    a = np.asarray(x, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite features")
    return a / np.maximum(np.linalg.norm(a,axis=-1,keepdims=True), 1e-12)


def observe(obs, tags):
    g,e,z = tags
    if not all(len(k)==1 and k in TAGS for k in tags):
        raise ValueError("unknown visual tag")
    words = obs["gem"] + " " + obs["exa"]
    probes = [bool(re.search(p,words)) for p in PROBES]
    spaces = [obs["gem_space"],obs["exa_space"]]
    space = [p==s for p in spaces for s in ("walk","road","slope","bridge")]
    traffic = [bool(obs[m+"_"+f]) for m in ("gem","exa") for f in ("lane","car")]
    onehot = [float(k==c) for k in tags for c in TAGS]
    # Independent scene cues. A pedestrian tag on the specialised view alone
    # often means that a sidewalk is in the background of a traffic scene.
    prior = np.zeros(len(CODES))
    if "T" in tags:
        hint = "J"
    elif g in "PN" or e in "PN" or spaces.count("walk")==2 or (
            z in "PN" and ("walk" in spaces or probes[4])):
        hint = "A" if "N" in tags else "F"
    elif "E" in tags or probes[1]:
        hint = "I"
    elif "M" in tags or "slope" in spaces or probes[2]:
        hint = "L"
    elif "Q" in tags or probes[0]:
        hint = "C"
    elif "K" in tags or probes[3]:
        hint = "W"
    else:
        hint = "S"
    prior[CODES.index(hint)] = 1
    return onehot, space+traffic+probes, prior


def features(observations, tags, vec, views):
    n = len(tags)
    assert n==len(observations)
    whole = unit(vec["kelip"].reshape(n,512))
    contexts = unit(views.reshape(n,2,512))
    image = unit(np.hstack((whole,contexts[:,0],contexts[:,1])))
    text = unit(np.hstack([unit(vec[k].reshape(n,768)) for k in VECTORS]))
    visual, cues, prior = zip(*(observe(x,t) for x,t in zip(observations,tags)))
    return dict(image=image, text=text, tags=unit(visual), cues=unit(cues), clip=clip_features(vec,views),
                prior=np.asarray(prior))


def kernels(x,b):
    im = x["image"] @ b["image"].T
    txt = x["text"] @ b["text"].T
    semantic = (x["tags"] @ b["tags"].T + x["cues"] @ b["cues"].T +
                x["prior"] @ b["prior"].T) / 3
    vision = (im + im**3)/2
    language = (txt + txt**4)/2
    return np.stack((.70*vision+.15*language+.15*semantic,
                     .38*vision+.22*language+.40*semantic,
                     .22*vision+.08*language+.70*semantic)) + .20


def targets(rows,cases):
    # Only inner/outer training rows are passed here.
    y = np.zeros((len(rows),len(CODES)+2*len(cases)))
    for i,r in enumerate(rows):
        y[i,CODES.index(r["code"])] = 1
        for k in r["allowed"]:
            y[i,len(CODES)+cases.index(k)] = 1
        y[i,len(CODES)+len(cases)+cases.index(r["single"])] = 1
    return y


def coeff(k,y,ix,lam):
    return np.linalg.solve(k[np.ix_(ix,ix)] + lam*np.eye(len(ix)), y[ix])


def scores(z,hint,A):
    scene = z[:,:len(CODES)] @ A
    allowed,single = np.split(z[:,len(CODES):],2,axis=1)
    # Expected relevance from a distribution over situations and direct
    # multi-label regression. Weak tie-break toward the historical ID.
    imp = hint @ A
    return np.stack((.64*scene+.34*allowed+.02*single,
                     .63*scene+.12*allowed+.01*single+.24*imp,
                     .41*scene+.06*allowed+.01*single+.52*imp))


def fit(bank,y,folds,A):
    ks = kernels(bank,bank)
    ix = np.arange(len(y))
    judges = []
    groups = np.unique(folds)
    for k_id,k in enumerate(ks):
        for lam in (.15, .80):
            val = np.zeros_like(y)
            for f in groups:
                inner = ix[folds!=f]
                hold = ix[folds==f]
                val[hold] = k[np.ix_(hold,inner)] @ coeff(k,y,inner,lam)
            for h,z in enumerate(scores(val,bank["prior"],A)):
                a = z.argmax(1)
                m = y[ix,len(CODES)+a]
                independent = (y[:,:len(CODES)] @ A)[ix,a]
                exact = y[ix,len(CODES)+A.shape[1]+a]
                utility = m + .08*independent + .015*exact
                # Balance photo-level accuracy with stability across subgroups.
                score = .70*utility.mean()+.30*np.mean([utility[folds==f].mean() for f in groups])
                judges.append((float(score),k_id,lam,h))
    selected = sorted(judges,key=lambda r:-r[0])[:5]
    fits = [coeff(ks[k],y,ix,lam) for _,k,lam,_ in selected]
    return dict(spec=np.asarray(selected), fit=np.stack(fits), A=A, **bank)


def rank(query,model):
    ks = kernels(query,model)
    estimates = []
    for (_,k,_,h),co in zip(model["spec"], model["fit"]):
        z = ks[int(k)] @ co
        estimates.append(scores(z,query["prior"],model["A"])[int(h)])
    s = np.mean(estimates,axis=0)
    if not np.isfinite(s).all():
        raise ValueError("invalid score")
    return s


def predict_new(obs, gem_tag, exa_tag, snow_tag, vector, views, prior):
    """Production only. Do not use this full-data model to evaluate old photos."""
    if not active(prior):
        return prior["top1"]
    q = features([obs],[(gem_tag,exa_tag,snow_tag)],vector,views)
    with np.load(WEIGHTS, allow_pickle=False) as z:
        model = dict(z)
    return infer(q,model)[0]


def infer(q,model):
    p,margin = conditional_predict(q,model)
    if not np.isfinite(margin).all():
        raise ValueError("invalid pairwise margin")
    return [f"CASE-{27+i:03d}" for i in p]


OBS_KEYS = tuple(m+s for m in ("exa","gem") for s in ("","_space","_lane","_car"))


def inputs():
    obs = read(BASE/"phase5/input/observations.jsonl")
    release = read(BASE/"results/release/search.jsonl")
    tables = [read(BASE/f"data/{p}_tags.jsonl") for p in ("vision","safety","snow")]
    assert len(obs)==len(release)==803 and all(len(t)==803 for t in tables)
    tags = []
    for x,r,g,e,z in zip(obs,release,*tables):
        assert x["id"]==r["id"]==g["id"]==e["id"]==z["id"]
        assert x["sha"]==g["sha"]==e["sha"]==z["sha"]
        assert g["model"]==MODELS["gem"] and e["model"]==MODELS["exa"]
        assert z["tag"]=="-" or z["model"]==MODELS["gem"]
        t = (g["tag"],e["tag"],z["tag"])
        assert t==(r["gem_tag"],r["exa_tag"],r["snow_tag"])
        tags.append(t)
    with np.load(BASE/"phase5/input/vectors.npz",allow_pickle=False) as v:
        vec = {k:v[k] for k in (*VECTORS,"kelip")}
    with np.load(BASE/"phase5/input/views.npz",allow_pickle=False) as v:
        bank = features([{k:r[k] for k in OBS_KEYS} for r in obs],tags,vec,v["views"])
    return obs,release,bank


def select(bank,ix):
    return {k:x[ix] for k,x in bank.items()}


def compute(mask=None):
    obs,release,bank = inputs()
    cases = [r["case_id"] for r in read(BASE/"data/cases.jsonl") if r["precip_type"]=="snow"]
    assert cases == [f"CASE-{i:03d}" for i in range(27,60)]
    rubric = {r["code"]:r["allowed"] for r in read(BASE/"data/rubric.jsonl")}
    A = np.array([[k in rubric[c] for k in cases] for c in CODES],dtype=float)
    answers = read(BASE/"audit/answers.jsonl")
    assert len(answers)==len(release)
    for a,x,r in zip(answers,obs,release):
        assert a["id"]==x["id"]==r["id"] and a["sha"]==x["sha"]
        assert a["fold"]==x["fold"]==r["fold"]
    if mask is not None:
        # Negative control: no answer fields, including weather, survive on this fold.
        answers = [{} if a["fold"]==mask else a for a in answers]
    folds = np.asarray([r["fold"] for r in release])
    assert set(folds)==set(range(1,6))
    rows = [None]*len(answers)
    log = []
    def train_for(indices, production=False):
        # Only use targets on linked snow training photos. No test weather.
        tr = np.array([i for i in indices if answers[i]["single"] in cases])
        y = targets([answers[i] for i in tr],cases)
        x = select(bank,tr)
        production_model = conditional_train(x,y)
        if production:
            return production_model
        return tr,dict(**fit(x,y,folds[tr],A),**production_model)
    for f in range(1,6):
        if mask is not None and f!=mask:
            continue
        tr0 = np.flatnonzero(folds!=f)
        te = np.flatnonzero(folds==f)
        for name in ("group","sha","bundle"):
            assert not {obs[i][name] for i in tr0} & {obs[i][name] for i in te}
        tr,model = train_for(tr0)
        assert np.intersect1d(tr,te).size == 0
        raw = rank(select(bank,te),model)
        pair,margin = conditional_predict(select(bank,te),model)
        expert = case_from_hint(bank["prior"][te])
        log.append((f,len(tr),model["pair"].shape[1],len(te)))
        for i,score,p,h,t in zip(te,raw,pair,expert,margin):
            assert rows[i] is None
            r = release[i]
            route = active(r)
            choice = cases[score.argmax()] if route else r["top1"]
            ambiguous = bool(route and bank["prior"][i,0])
            rows[i] = dict(id=r["id"], fold=f, top1=cases[p] if route else r["top1"],
                           expert=cases[h] if route else r["top1"], kernel=choice,
                           route="snow" if route else "frozen",
                           hint=CODES[bank["prior"][i].argmax()] if route else None,
                           margin=round(float(t),6) if ambiguous else None)
    if mask is not None:
        return [r for r in rows if r is not None]
    assert len({r["id"] for r in rows})==803
    assert all(r["top1"]==p["top1"] for r,p in zip(rows,release) if not active(p))
    return rows,release,answers,log,lambda:train_for(np.arange(len(rows)),production=True)


def check_masked(rows):
    for f in range(1,6):
        masked = compute(mask=f)
        assert masked == [r for r in rows if r["fold"]==f], f
    print("Verified masked targets across all 5 folds")


def case_from_hint(H):
    # Among cases with equivalent rubric relevance for the detected situation,
    # use a broad case covering closely related situations.
    return np.array([27,36,27,33,33,53,53,56])[H.argmax(1)]-27


def pair_kernels(x,b):
    pic = x["image"] @ b["image"].T
    words = x["text"] @ b["text"].T
    signs = x["tags"] @ b["tags"].T
    facts = x["cues"] @ b["cues"].T
    vocabulary = x["clip"] @ b["clip"].T
    return .12 + np.stack([pic,pic**3,.55*pic+.45*vocabulary,
                            .4*pic+.2*words+.1*facts+.20*vocabulary+.1*signs])


def conditional_train(X,Y):
    # Compare C (traffic jam) against I/L (ice, slope). Both candidate records
    # support S/W, so those photos cannot resolve this pairwise comparison.
    ids = np.argmax(Y[:,:len(CODES)],axis=1)
    diff = np.array([1 if CODES[i]=="C" else -1 if CODES[i] in "IL" else 0 for i in ids])
    ix = np.flatnonzero(diff)
    train = select(X,ix)
    ks = pair_kernels(train,train)
    coef = []
    for k in ks:
        for lam in (.25,1.):
            a = np.linalg.solve(k + lam*np.eye(len(ix)),diff[ix])
            coef.append(a)
    return dict(pair=np.array(coef),**{"pair_"+k:v for k,v in train.items() if k!="prior"})


def conditional_predict(X,m):
    # Directly rank the unambiguous visual hints. Compare two overlapping
    # candidate records if all that remains is a generic snowy lane.
    ks = pair_kernels(X,{k:m["pair_"+k] for k in X if k!="prior"})
    contrast = np.mean([ks[i//2]@a for i,a in enumerate(m["pair"])],axis=0)
    h = X["prior"].argmax(1)
    pick = case_from_hint(X["prior"])
    pick[h==0] = np.where(contrast[h==0]>0,27,33)-27
    return pick,contrast


def clip_features(vec,views):
    with np.load(BASE/"phase5/input/views.npz",allow_pickle=False) as z:
        names=z["labels"].tolist()
        take = [names.index(k) for k in ("cars","traffic","empty_road","snowroad",
                "stripe","slush","snowing","drifts","alley","ice","tracks","slope",
                "mountain","city","plow","equipment","workers","walk","people",
                "sidewalk","police","accident","push")]
        concepts=unit(z["concepts"][take])
    input_views = np.concatenate((vec["kelip"].reshape(-1,1,512),
                                  views.reshape(-1,2,512)),axis=1)
    relevance = unit(input_views) @ concepts.T
    rel = relevance - relevance.mean(2,keepdims=True)
    return unit(np.hstack((rel.mean(1),rel.max(1))))


def report(rows,release,answers,log):
    out = [
        "# 폭설 1순위 검색 실험",
        "",
        "7차에서 고정한 803장의 기존 5개 그룹 폴드를 그대로 썼다. 461장에 기존 연결이 있고, "
        "나머지 342장도 1순위를 계산했다. 답변 보류를 이유로 점수에서 제외한 사진은 없다.",
        "",
        "## 고정 분모와 인정 기준",
        "",
        "복수는 7차 allowed, 장면은 independent, 단일은 single에 대해 동일한 1순위를 비교한다. "
        "장면 열의 분모는 해당 장면 판독이 있는 연결 사진 수다. 7차의 인정 기준은 바꾸지 않았다.",
        "",
        "| 구분 | 방법 | 복수 | 비율 | 장면 | 단일 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for weather,desc in (("snow","폭설"),("rain","침수")):
        ix = [i for i,a in enumerate(answers) if a["weather"]==weather and a["single"]]
        for title,output,key in (("7차",release,"top1"),("다중 커널",rows,"kernel"),
                                 ("장면 규칙",rows,"expert"),("조건부 순위",rows,"top1")):
            n = len(ix)
            hits = sum(output[i][key] in answers[i]["allowed"] for i in ix)
            direct = sum(output[i][key] in answers[i]["independent"] for i in ix)
            valid = sum(bool(answers[i]["independent"]) for i in ix)
            hist = sum(output[i][key]==answers[i]["single"] for i in ix)
            out.append(f"| {desc} | {title} | {hits}/{n} | {hits/n:.2%} | {direct}/{valid} | {hist}/{n} |")
    frozen = sum(r["route"]=="frozen" for r in rows)
    changed = sum(r["top1"]!=b["top1"] for r,b in zip(rows,release))
    out.extend([
        "",
        f"7차 predicted가 snow이고 base와 top1이 모두 폭설 사례인 {len(rows)-frozen}장만 재정렬 대상이다. "
        f"{frozen}장은 고정했다. 7차와 1순위가 달라진 사진은 전체 {changed}장이다.",
        "",
        "조건부 순위는 이 실험의 세 후보 중 폭설 복수 적중 수가 가장 컸다. 단일 적중 수는 7차보다 낮다. "
        "같은 자료에서 여러 방법을 비교한 개발 결과다. 별도 외부 검증이 없으며 사진 한 장의 적중 차이로 "
        "80% 선을 넘나드는 표본이다. 사고·통제 여부를 자동 판단하는 성능으로 해석하면 안 된다.",
        "",
        "## 추론 입력과 판정 순서",
        "",
        "- 7차의 Gemma 4와 EXAONE 4.5 자동 관측문과 공간·차량·차로 표시, 두 일반 판독과 폭설 전용 "
        "태그를 사용한다. 영상에는 기존 KeLiP 전체·두 관점 벡터와 기존 23개 관련 개념에 대한 유사도를 쓴다. "
        "문장은 7차의 KLUE RoBERTa, KLUE BERT, KR-BERT 기반 인코더 벡터를 사용한다. 추가 API나 다운로드는 없다.",
        "- 사고 태그, 보행·골목, 결빙, 경사, 정체, 제설, 일반 적설 순으로 관측 신호를 판정한다. "
        "폭설 전용 보행 태그만으로 보도 장면으로 확정하지 않고 다른 관측을 요구한다. 공통 순위 규칙은 "
        "사고→056, 보행·골목→053, 결빙·경사→033, 정체→027, 제설→036이다. 장면 규칙 비교군의 일반 적설은 027이다.",
        "- 조건부 순위는 일반 적설일 때 추가로 027과 033을 비교한다. 고정된 복수 기준에서 두 사례는 "
        "적설·제설을 공유하며 027은 정체(C), 033은 결빙·경사(I·L)에도 해당한다. 그래서 학습 폴드의 "
        "C에 +1, I·L에 −1을 주고 이 비교에 필요한 표본만 이용했다. 영상 코사인, 그 세제곱, 영상·개념 혼합, "
        "영상·문장·개념·관측 혼합 커널을 각 정규화 강도 0.25와 1로 학습한 8개 릿지 점수를 동등 평균했다. "
        "양수는 027, 나머지는 033이다. margin은 이때만 기록하며 확률이 아니다.",
        "- 다중 커널 비교군은 학습 폴드 내에서만 장면별 관련도, 복수 인정, 단일 목표를 각각 회귀한 뒤 "
        "3가지 커널, 2가지 정규화 강도와 3가지 결합 방식 중 내부 폴드 점수 상위 5가지를 평균한다. "
        "이 비교군의 결과는 조건부 순위의 입력이나 가중치에 쓰지 않는다.",
        "- 후보 검색과 화면 공개는 별도로 검사해야 한다. 7차의 근거 허용 코드에 없는 053 등은 "
        "복수 검색 적중이더라도 화면에 과거 대응으로 제시하면 안 된다. 이전 보류 사유와 사고 경보도 유지한다.",
        "",
        "## 학습 분리",
        "",
        "기존 묶음·그룹·사진 해시의 학습 및 시험 교집합이 비었는지 각 폴드에서 검사한다. "
        "입력 정규화는 사진마다 독립적이다. 장소·시각·파일명·사람이 붙인 시설과 설명, 시험 정답과 실제 날씨를 "
        "순위에 쓰지 않는다. 사진 ID는 정렬 확인 및 저장에만 쓰고 사례 ID는 7차 기상 경로 확인과 사례 선택에 쓴다. "
        "전체 자료를 이용한 새 사진용 모델은 803행의 평가 예측을 확정한 뒤 별도로 생성한다.",
        "",
        "| 시험 폴드 | 학습 폭설 연결 | 그중 쌍 비교 학습 | 시험 전체 | 폭설 복수 적중 |",
        "|---:|---:|---:|---:|---:|",
    ])
    for f,n,p,t in log:
        idx = [i for i,a in enumerate(answers) if a["fold"]==f and a["single"] and a["weather"]=="snow"]
        hit = sum(rows[i]["top1"] in answers[i]["allowed"] for i in idx)
        out.append(f"| {f} | {n} | {p} | {t} | {hit}/{len(idx)} |")
    out.extend([
        "",
        "## 재현 및 새 사진용 함수",
        "",
        "PreciGuard8 폴더에서 python -B src/snow_rank.py --verify를 실행하면 7차 고정 자료로 "
        "평가를 재계산하고 803행, 보고서, 새 사진용 가중치를 다시 대조한다. "
        "각 시험 폴드의 정답 행을 통째로 비워 다시 예측한 결과도 원래의 803행과 같아야 한다. "
        "python -B src/snow_rank.py --out 별도폴더는 새 폴더에 복제한다.",
        "",
        "src.snow_rank.predict_new(obs, gem_tag, exa_tag, snow_tag, vector, views, prior)는 CASE-xxx 문자열을 반환한다. "
        "obs는 gem, exa와 각 접두사의 _space, _lane, _car를 가진 사전이다. "
        "태그는 한 글자이며 미호출 폭설 태그는 -이다. vector는 kelip (1,512)와 "
        "{rom,bem,kr,cb,cr} × {_exa,_gem}의 NumPy 배열 10개 (각 1,768)를 담는 사전이다. "
        "views의 크기는 (1,2,512)이다. 배열의 선행 단일 차원은 생략 가능하다. "
        "prior는 7차의 predicted, base, top1을 담은 사전이다. "
        "신규 사진 전용 data/snow_rank.npz를 재평가에 사용하지 않는다.",
    ])
    return "\n".join(out)+"\n"


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    dest = p.add_mutually_exclusive_group(required=True)
    dest.add_argument("--out",type=Path)
    dest.add_argument("--verify",action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable integrity checks")
    output = ROOT if args.verify else args.out.resolve()
    predicted = output/"results/snow_rank.jsonl"
    weights = output/"data/snow_rank.npz"
    audit = output/"audit/폭설실험.md"
    rows,release,answers,log,production = compute()
    summary = report(rows,release,answers,log)
    if not args.verify:
        if output!=ROOT:
            output.mkdir(exist_ok=False)
        for path in (predicted,weights,audit):
            if path.exists():
                raise FileExistsError(path)
            path.parent.mkdir(exist_ok=True)
        with predicted.open("x",encoding="utf8",newline="\n") as stream:
            for r in rows:
                stream.write(json.dumps(r,allow_nan=False,ensure_ascii=False)+"\n")
        with audit.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(summary)
    assert read(predicted)==rows
    assert audit.read_text(encoding="utf8")==summary
    check_masked(rows)
    trained = production()
    if not args.verify:
        with weights.open("xb") as stream:
            np.savez_compressed(stream,**trained)
    with np.load(weights,allow_pickle=False) as z:
        assert set(z.files)==set(trained)=={"pair","pair_image","pair_text","pair_cues",
                                           "pair_tags","pair_clip"}
        for k,v in trained.items():
            assert np.isfinite(z[k]).all() and np.allclose(z[k],v,rtol=1e-7,atol=1e-9)
    print(summary.split("## 추론")[0])
    print("Verified OOF",len(rows),"production pair fits",trained["pair"].shape)


if __name__=="__main__":
    main()
