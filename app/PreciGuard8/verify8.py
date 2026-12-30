from test8 import *
import live8
from app8 import verified_rule,verified_case
def check():
    pg.startup7()
    a=jl('results/final.jsonl')
    b=jl('results/responses.jsonl')
    obs=jl('base7/phase5/input/observations.jsonl')
    assert len(a)==len(b)==803 and len(set(t['id']for t in a))==803
    assert Counter(t['stage'] for t in a)=={1:378,2:1,3:203,4:221}
    assert Counter(t['time']['mode']for t in a)=={'timestamp':13,'sequence':116,'none':674}
    assert len(set(t['sha']for t in obs))==803
    assert not any(t['case']or t['rule']for t in a if t['stage']==4)
    assert all(not t['case'] for t in a if t['conditional'])
    assert len(pg.cases)==59 and len(pg.rules)==92 and all(tuple(x)==pg.FIELDS and x['depth_cm']==None for x in pg.cases)
    for key in ('cases','rules'):
        assert jl('base7/data/'+key+'.jsonl')==jl('base7/phase5/data/'+key+'.jsonl')
    for x,q in zip(a,b):
        assert all(x[k]==v for k,v in q.items())
        assert not set(q).intersection({'top1','top_hit','old_top1','rule_hit','pair_ok','case_hit','allowed','weather','photo_source'})
        if q['rule']:assert pg.source_ok(q['rule'])and q['rule'] in pg.rules
        if q['case']:assert q['case']['case_id']==x['top1']and tuple(q['case'])==pg.FIELDS and pg.source_ok(q['case'])
    for w,count,n,hit in [('rain',584,327,301),('snow',219,134,108)]:
        p=[q for q in a if q['weather']==w]
        assert len(p)==count and sum(t['top_hit']is not None for t in p)==n and sum(t['top_hit']is True for t in p)==hit
    assert sum(t['pair_ok'] is not None for t in a)==384 and sum(t['pair_ok'] is True for t in a)==274
    assert sum(t['without_stage']==4 for t in a)==260
    assert sum(t['urgent']and not t['requires_human'] for t in a)==0
    assert sum(q['stage']==4 and not q['old_hold'] for q in a)==4
    assert sum(q['stage']<4 and q['old_hold'] for q in a)==500
    # Same input, remove one family's score. A valid independent family must survive.
    q=next(i for i,t in enumerate(a)if t['stage']==1)
    p=jl('base7/results/release/search.jsonl')[q]
    t=a[q]
    with np.load(F/'results/rescored8.npz')as v:C,R=pg.average(v)
    for cvalid,rvalid,stage in [(True,True,1),(True,False,2),(False,True,3),(False,False,4)]:
        o=decide(obs[q],p,t['top1'],C[q]*cvalid,R[q]*rvalid,t['view'],t['change_tag'],t['detail'])
        assert o['stage']==stage and (o['rule'] is not None)==rvalid and (o['case']is not None)==cvalid
    assert verified_case(t['top1'],C[q],'J','snow',False)==None
    assert verified_rule(R[q],'Z','rain',obs[q])==None
    for same,day0,day1 in [(False,1,2),(True,2,1),(True,1,1)]:
        r=live8.camera(__file__,None,previous=F/'app8.py',same_camera=same,previous_time=f'2026-12-30T10:01:0{day0}',current_time=f'2026-12-30T10:01:0{day1}')
        assert r['stage']==4 and not r['rule'] and not r['case'] and '시각' in r['reason']
    print('OK 803 images / 151 documents / 4 levels / blocked mismatches / kept six fields')
if __name__=='__main__':check()
