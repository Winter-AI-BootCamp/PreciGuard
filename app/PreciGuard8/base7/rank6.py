"""Frozen labels, out-of-group evaluation and a six-field case adapter."""
from pathlib import Path
import sys,os,csv,json,hashlib
ROOT=Path(__file__).resolve().parent
LEGACY=ROOT/'phase5'
sys.path.insert(0,str(LEGACY))
import ranking as orig
from features import np,encode_observations,similarities
def jl(p):return [json.loads(row)for row in (ROOT/p).read_text('utf-8-sig').splitlines()]
def hc(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check():
    lock=json.loads((ROOT/'audit/locked.json').read_bytes())
    for name,sha in lock['files'].items():assert hc(ROOT/name)==sha,name
    for n in ('cases','rules'):assert hc(ROOT/f'data/{n}.jsonl')==hc(LEGACY/f'data/{n}.jsonl')
    assert len(cases)==59 and all(list(c)==['case_id','situation','precip_type','depth_cm','response','source']and c['depth_cm']is None for c in cases)
    assert len(jl('data/rules.jsonl'))==92
    assert [x['case_id']for x in profiles]==ids
    assert all({ids[i]for i in np.flatnonzero(A[j])}==set(r['allowed'])for j,r in enumerate(rubric))
cases=jl('data/cases.jsonl')
ids=[r['case_id'] for r in cases]
profiles=jl('data/case_profiles.jsonl')
rubric=jl('data/rubric.jsonl')
codes=[r['code'] for r in rubric]
A=np.asarray([[c in p['related_scenes']for p in profiles] for c in codes],float)
snow=np.array([x['precip_type']=='snow'for x in cases])
def feats():
    obs=jl('phase5/input/observations.jsonl')
    cols=('exa','gem','exa_scene','gem_scene','exa_space','gem_space','exa_car','gem_car','exa_lane','gem_lane')
    # No manual captions, ground-truth IDs, weather labels, site or dates in visual features
    clean=[{k:r[k]for k in cols}|{'facility':''} for r in obs]
    with np.load(LEGACY/'input/vectors.npz',allow_pickle=False)as z:
        vec={k:z[k]for k in z if k.endswith(('_exa','_gem')) or k=='kelip'}
    with np.load(LEGACY/'input/views.npz',allow_pickle=False)as z:
        b=encode_observations(clean,vec)
        b[0].update(orig.image_vectors(vec,z['views'],z['concepts']))
    return clean,b
def vote(clean):
    return np.array([np.mean([dict(snow=1,rain=0,unknown=.5)[x[tag+'_scene']]for tag in ('exa','gem')])for x in clean])
def build_inputs(prior_path):
    clean,b=feats()
    K=orig.selectmix(similarities(b,b),'auto')
    with np.load(prior_path,allow_pickle=False)as z:P=orig.priors(z,'auto')
    return K,P,vote(clean)
def encode_targets(rows):
    block=np.zeros((len(rows),120+len(codes)))
    for j,r in enumerate(rows):
        if r is None:continue
        block[j,-1]=r['weather']=='snow'
        if not r['single']:continue
        block[j,-2]=1
        block[j,ids.index(r['single'])]=1
        block[j,[59+ids.index(k) for k in r['allowed']]]=1
        block[j,118+codes.index(r['code'])]=1
    return block
def coef(K,t,train,lam):
    linked=train[t[train,-2]>0]
    out=np.zeros_like(t)
    for ix,sl in [(linked,slice(None,-2)),(train,slice(-2,None))]:
        X=K[np.ix_(ix,ix)]+.18+lam*np.eye(len(ix))
        out[ix,sl]=np.linalg.solve(X,t[ix,sl])
    return out
def rank(z,prior,votes,weight):
    single=z[:,:59]
    many=z[:,59:118]
    scene=z[:,118:-2]
    # Scene-based relevance projects observed facility, risk, traffic and permitted responses to cases.
    explain=scene@A
    accepted=.78*many+.22*explain
    scores=.96*((1-weight)*accepted+weight*single)+.04*prior
    # Gate only from out-of-sample weather prediction and original VLM signals.
    snow_hat=(.78*z[:,-1]+.22*votes)>=.5
    scores=np.where(snow_hat[:,None]==snow[None,:],scores,-np.inf)
    choice=np.argmax(scores,axis=1)
    best=np.sort(scores,axis=1)[:,-1]
    kind=np.argmax(scene,axis=1)
    return choice,snow_hat,kind,best
def learn(K,P,V,t,folds,train):
    # Every validation query stays out of both sub-model fits. The outer test fold is not in train.
    opts=[]
    for n,k in K.items():
        for lam in (.10,.55):
            z=np.zeros_like(t)
            for f in np.unique(folds[train]):
                ix=train[folds[train]!=f];hold=train[folds[train]==f]
                z[hold]=(k[hold]+.18)@coef(k,t,ix,lam)
            for mix in (.12,.32,.55):
                j=train[t[train,-2]>0]
                picked=rank(z[j],P[j],V[j],mix)[0]
                multi=t[j,59+picked];unique=t[j,picked]
                macro=lambda hits:float(np.mean([hits[t[j,-1]==w].mean()for w in (0,1)]))
                opts.append([macro(multi),macro(unique),n,lam,mix])
    # Same importance for rain and snow. Prefer old ID fidelity when scores are similar.
    best=sorted(opts,key=lambda a:-(a[0]+.035*a[1]))[:3]
    models=[coef(K[n],t,train,lam)for m,s,n,lam,mix in best]
    base=[]
    for flag in (0,1):
        it=train[(t[train,-2]>0)&(t[train,-1]==flag)]
        base.append(int(t[it,59:118].sum(axis=0).argmax()))
    return best,np.stack(models),np.array(base)
def predict(K,P,V,idx,recipe):
    spec,fits,base=recipe
    z=sum((K[op[2]][idx]+.18)@m for op,m in zip(spec,fits))/len(spec)
    weight=float(np.mean([op[-1]for op in spec]))
    picked,weather,kind,best=rank(z,P[idx],V[idx],weight)
    expected=np.array([A[c,j]>0 for c,j in zip(kind,picked)])
    # Optional review screen, independent of the mandatory top-one metric
    keep=(z[:,-2]>=.5)&(best>=.35)&expected
    return picked,kind,base[weather.astype(int)],keep,z[:,-2],best
def write_rows(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='')as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with p.open(encoding='utf-8-sig')as h:assert len(list(csv.DictReader(h)))==len(rows)
def main(out,path):
    check()
    answers=jl('audit/answers.jsonl');observations=jl('phase5/input/observations.jsonl')
    assert len(answers)==803 and all(x['id']==y['id'] and x['sha']==y['sha'] and x['fold']==y['fold']for x,y in zip(answers,observations))
    folds=orig.validate(observations)
    K,P,V=build_inputs(path)
    out.mkdir(exist_ok=False,parents=True)
    rows=[None]*len(answers);log=[]
    for fold in range(1,6):
        train=np.where(folds!=fold)[0];test=np.where(folds==fold)[0]
        assert not ({answers[i]['group']for i in test}&{answers[i]['group']for i in train})
        t=encode_targets([r if r['fold']!=fold else None for r in answers])
        assert not t[test].any()
        model=learn(K,P,V,t,folds,train)
        a,b,c,h,u,top=predict(K,P,V,test,model)
        log.append(dict(fold=fold,train=len(train),test=len(test),selected=model[0],majority=[ids[j]for j in model[2]]))
        for i,j in enumerate(test):
            assert rows[j]is None
            rows[j]=dict(id=observations[j]['id'],fold=fold,top1=ids[a[i]],scene=codes[b[i]],freq=ids[c[i]],optional=ids[a[i]]if h[i]else'',link_score=round(float(u[i]),6),rank_score=round(float(top[i]),6))
        print('test fold',fold,len(test),flush=True)
    assert all(rows)
    write_rows(out/'predictions.csv',rows)
    with (out/'splits.json').open('x',encoding='utf8')as f:json.dump(log,f,indent=2)
    # Fit only after writing out-of-fold predictions. Do not score these coefficients on training photos.
    prod=learn(K,P,V,encode_targets(answers),folds,np.arange(len(rows)))
    with (out/'new_only.npz').open('xb')as h:np.savez_compressed(h,spec=json.dumps(prod[0]),fit=prod[1],majority=prod[2])
    print('completed',len(rows))
if __name__=='__main__':
    main(Path(sys.argv[1])if len(sys.argv)>1 else ROOT/'results/phase6',Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results/verified_chroma.npz')
