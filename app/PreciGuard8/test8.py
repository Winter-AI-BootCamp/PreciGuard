"""Deterministic comparison over stored Furiosa observations. No external calls."""
from app8 import ROOT8 as F,pg,CHANGE,decide
from pathlib import Path
from collections import Counter
import json,csv,numpy as np,hashlib,sys
def jl(name):return [json.loads(s)for s in (F/name).read_text('utf-8-sig').splitlines()]
def write(path,rows):
    s=''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n'for r in rows)
    if path.exists():
        assert path.read_bytes()==s.encode(),path
    else:
        with path.open('xb')as f:f.write(s.encode())
    assert [json.loads(l)for l in path.read_text('utf8').splitlines()]==rows
def tab(path,rows):
    import io
    h=io.StringIO(newline='');csv.writer(h).writerows(rows)
    b=h.getvalue().encode('utf-8-sig')
    if not path.exists():
        with path.open('xb')as f:f.write(b)
    assert path.read_bytes()==b
    with path.open('r',encoding='utf-8-sig',newline='')as f:assert len(list(csv.reader(f)))==len(rows)
def evaluate():
    pg.startup7()
    old=jl('base7/results/release/search.jsonl');obs=jl('base7/phase5/input/observations.jsonl')
    with np.load(F/'base7/results/search_scores.npz') as cached, np.load(F/'results/rescored8.npz') as current:
        assert len(cached)==len(current)==20 and all(np.array_equal(cached[k],current[k]) for k in current)
        C,R=pg.average(current)
    rank=jl('results/snow_rank.jsonl');timeline=jl('data/timeline.jsonl');v=jl('data/views8.jsonl')
    assert C.shape==(803,59)and R.shape==(803,92)and np.isfinite(C).all() and np.isfinite(R).all()
    assert len(set(y['id'] for y in old))==803
    ix={x['id']:x for x in obs}
    out=[];serving=[]
    for p,x,n,t,y,c,r in zip(old,obs,rank,timeline,v,C,R,strict=True):
        ident=p['id']
        assert n['id']==x['id']==t['id']==y['id']==ident and p['fold']==n['fold']==x['fold']
        assert x['sha']==y['sha'] and y['single']['route']==p['predicted']
        assert bool(t['prev_id'])==bool(y['pair']) and bool(y['detail'])==(p['predicted']=='snow')
        for fld in ('single','pair','detail'):
            u=y[fld]
            if u:assert u['model']==(pg.EXA if fld=='detail'else pg.MODEL) and u['sha']==x['sha'] and u['id']==ident
        if y['pair']:
            prev=ix[t['prev_id']]
            assert prev['sha']==y['pair']['prev_sha'] and prev['fold']==x['fold'] and prev['bundle']==x['bundle']
            if t['mode']=='timestamp':assert t['delta_s']>0 and t['prev_time']<t['time']
            else:assert t['mode']=='sequence'and t['delta_s']==None
        a=y['single']['tag'];b=(y['pair']or{}).get('tag','-');d=(y['detail']or{}).get('tag','XX')
        top=n['top1']
        q=decide(x,p,top,c,r,a,b,d)
        without=decide(x,p,top,c,r,a,'-',d)
        assert q['stage']==1+(not q['rule'])+2*(not q['case'])
        if q['case']:assert list(q['case'])==list(pg.FIELDS)and q['case']==pg.cases[pg.ids.index(top)]
        if q['rule']:assert q['rule']in pg.rules
        clock=dict(t,change=CHANGE[b])
        resp=dict(id=ident,**q,time=clock)
        serving.append(resp)
        out.append(dict(resp,old_hold=p['status']=='HOLD',top1=top,old_top1=p['top1'],predicted=p['predicted'],
             without_stage=without['stage'],change_tag=b,fold=p['fold'],view=a,detail=d))
    # Load evaluation fields only after all decisions are fixed.
    write(F/'results/responses.jsonl',serving)
    gold=jl('base7/audit/answers.jsonl');ref=jl('base7/phase5/input/reference.jsonl')
    ixs={q['code']:q['ids']for q in jl('base7/audit/independent_rules.jsonl')}
    for q,g,u in zip(out,gold,ref,strict=True):
        assert q['id']==g['id']==u['id']and q['fold']==g['fold']
        w=g['weather'];allowed=g['allowed'];rules=ixs[g['code']]
        if w=='rain':assert q['old_top1']==q['top1']
        case_hit=(q['top1']in allowed)if allowed and q['case']else None
        rule_hit=(q['rule']['rule_id']in rules)if allowed and q['rule']else None
        pair_ok=all(v is not False for v in (case_hit,rule_hit))if allowed and q['stage']!=4 else None
        q.update(weather=w,cctv=u['cctv'],photo_source=u['source'],case_hit=case_hit,rule_hit=rule_hit,pair_ok=pair_ok,
                 top_hit=q['top1']in allowed if allowed else None,old_hit=q['old_top1']in allowed if allowed else None,
                 single_hit=q['top1']==g['single']if g['single']else None,old_single=q['old_top1']==g['single']if g['single']else None)
    write(F/'results/final.jsonl',out)
    records=[['사진 ID','평가 기상','관제 영상','7차 후보','8차 후보','7차 복수','8차 복수','기존 보류','8차 단계','표시 사례','표시 공식 자료','표시 전체 적합','조건부','우선 확인','직전 사진','시각 근거','경과 초','변화','비교 제외 시 단계','판독','판정 이유','안내','사진 출처','사례 출처','지침 출처']]
    def hit(v):return '미채점'if v is None else '일치' if v else '불일치'
    for q in out:
        t=q['time'];c=q['case']or{};r=q['rule']or{}
        records.append([q['id'],'침수'if q['weather']=='rain'else '폭설','CCTV'if q['cctv']else '기타',q['old_top1'],q['top1'],hit(q['old_hit']),hit(q['top_hit']),int(q['old_hold']),q['stage'],c.get('case_id'),r.get('rule_id'),hit(q['pair_ok']),int(q['conditional']),int(q['urgent']),t['prev_id'],t['mode'],t['delta_s'],t['change'],q['without_stage'],q['scene'],q['reason'],q['note'],q['photo_source'],c.get('source'),r.get('source')])
    tab(F/'reports/03_사진별_803장.csv',records)
    summary=[['기상','범위','사진','7차 보류','8차 보류','1단계','2단계','3단계','1순위 채점','7차 복수 적중','8차 복수 적중','7차 단일 적중','8차 단일 적중','표시 중 채점','표시 전체 적합','표시 중 미채점','조건부 참고','보류율','1순위 복수 적중률','표시 적합률','사례 표시 채점','사례 적합','공식 표시 채점','공식 적합','시간비교 제외 보류']]
    for w in ('all','rain','snow'):
        for stage in (0,1,2,3,4):
            part=[q for q in out if w in ('all',q['weather'])and stage in (0,q['stage'])]
            def yes(k):return sum(q[k]is True for q in part)
            def n(k):return sum(q[k]is not None for q in part)
            def percent(num,den):return f'{num/den:.2%}'if den else ''
            count=Counter(q['stage']for q in part)
            summary.append([w,stage or '전체',len(part),yes('old_hold'),count[4],count[1],count[2],count[3],n('top_hit'),yes('old_hit'),yes('top_hit'),yes('old_single'),yes('single_hit'),n('pair_ok'),yes('pair_ok'),len(part)-count[4]-n('pair_ok'),yes('conditional'),percent(count[4],len(part)),percent(yes('top_hit'),n('top_hit')),percent(yes('pair_ok'),n('pair_ok')),n('case_hit'),yes('case_hit'),n('rule_hit'),yes('rule_hit'),sum(q['without_stage']==4 for q in part)])
            if stage==0 or w=='all':print(summary[-1])
    tab(F/'reports/04_기상과_단계별_결과.csv',summary)
    tab(F/'reports/05_표시근거_재검토.csv',[records[0]]+[rec for q,rec in zip(out,records[1:])if q['stage']<4 and q['pair_ok']!=True])
    print(Counter((q['change_tag'],q['without_stage'],q['stage'])for q in out if q['change_tag']!='-'))
    return out
if __name__=='__main__':evaluate()
