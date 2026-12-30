"""Rebuild held-out foundation and replay the identical 7th-stage production scorer."""
from preciguard7 import *
import vision7
def csvrows(f):
    with (ROOT/f).open(encoding='utf-8-sig')as q:return list(csv.DictReader(q))
def dump_lines(p,arr):
    with p.open('x',encoding='utf8',newline='')as h:
        for row in arr:h.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    assert jl(p)==arr
def run7(out,scores):
    startup7()
    obs=jl('phase5/input/observations.jsonl')
    x,bank=feats()
    labels=jl('audit/answers.jsonl')
    tags=jl('data/vision_tags.jsonl')
    tags2=jl('data/safety_tags.jsonl')
    assert len(tags2)==803 and all(a['id']==b['id']and a['sha']==b['sha'] and b['model']==EXA and b['prompt']==hashlib.sha256(SECOND.encode()).hexdigest()for a,b in zip(tags,tags2))
    snowview=jl('data/snow_tags.jsonl')
    assert len(snowview)==803 and all(a['id']==b['id'] and a['sha']==b['sha'] for a,b in zip(tags,snowview))
    assert all(s['model']==MODEL and s['prompt']==hashlib.sha256(SPECIAL.encode()).hexdigest()for s in snowview if s['tag']!='-')
    before=csvrows('results/phase6/predictions.csv')
    assert len(obs)==len(tags)==len(before)==len(labels)==803
    sig=hashlib.sha256(vision7.PROMPT.encode()).hexdigest()
    assert all(q['sha']==o['sha']==a['sha'] and q['id']==o['id']==a['id']==b['id'] and q['model']==MODEL and q['prompt']==sig and int(b['fold'])==a['fold']==o['fold'] for q,o,a,b in zip(tags,obs,labels,before))
    folds=orig.validate(obs)
    K=orig.selectmix(similarities(bank,bank),'auto')
    V=vote(x)
    with np.load(scores,allow_pickle=False)as pr:
        P=orig.priors(pr,'auto')
        C,L=average(pr)
    recipes=json.loads((ROOT/'results/phase6/splits.json').read_bytes())
    log=[None]*len(obs);service=[None]*len(obs)
    for f in range(1,6):
        train=np.where(folds!=f)[0];test=np.where(folds==f)[0]
        for k in ('group','bundle','sha'):
            assert not ({labels[i][k]for i in train}&{labels[i][k]for i in test})
        t=encode_targets([a if a['fold']!=f else None for a in labels]);assert not t[test].any()
        spec=recipes[f-1]['selected']
        assert recipes[f-1]['fold']==f
        fits=[coef(K[n],t,train,lam)for _,_,n,lam,mix in spec]
        result=rank_parts(K,P,V,test,(spec,fits,None))
        for j,b in zip(test,result):
            assert ids[b['index']]==before[j]['top1']and b['scene']==before[j]['scene']
            assert abs(b['rank']-float(before[j]['rank_score']))<.00001
            assert log[j]is None
            a,d=decide7(x[j],tags[j]['tag'],tags2[j]['tag'],snowview[j]['tag'],b,C[j],L[j])
            log[j]=dict(id=obs[j]['id'],fold=f,**a,status=d['status'],reason=d['reason'])
            service[j]={'id':obs[j]['id'],'result':d}
        print('fold',f,len(test),'OK')
    assert len(set(z['id'] for z in log))==803
    out.mkdir(exist_ok=False,parents=True)
    dump_lines(out/'search.jsonl',log);dump_lines(out/'responses.jsonl',service)
    print('retrieved',len(log),'shown',sum(t['status']!='HOLD'for t in log))
if __name__=='__main__':run7(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT/'results/production',Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results/search_scores.npz')
