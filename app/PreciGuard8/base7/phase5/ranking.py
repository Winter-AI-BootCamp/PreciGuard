"""고정된 5개 외부 폴드, 각 학습 부분에서만 후보 조합과 선택적 반환 기준을 정한다."""
from rerank import *
from features import CODES
def image_vectors(obs_vectors,views,concepts):
    a=norm(obs_vectors['kelip']);b=norm(views[:,0]);c=norm(views[:,1])
    v=norm(.45*a+.35*b+.20*c)
    x=np.hstack([a@concepts.T,b@concepts.T,c@concepts.T]).reshape(len(a),3,-1)
    x=x-x.mean(2,keepdims=True)
    lo=x.mean(1);hi=x.max(1)
    return dict(multi=v,whole=b,road=c,visual_text=norm(np.column_stack([lo,hi])),concept=norm(softmax(36*lo)),prominent=norm(softmax(38*hi)))
def families(aux=False):
    # relative weights only. No lookup table from observed keywords to case IDs
    raw={'exa':2,'gem':2,'body':1,'fusion':2,'exa_char':.8,'gem_char':.8}
    pic={'vision':2,'whole':1,'road':1,'visual_text':1,'concept':1,'prominent':1}
    m={'mixed':{**raw,**pic},
       'image':{'multi':5,'vision':2,'whole':1,'road':1,'concept':1,'body':.8,'exa':1,'gem':1},
       'clip':{'vision':5,'exa':.7,'gem':.7,'body':.3,'fusion':.7},
       'cues':{'body':1.0,'fusion':2,'exa_char':1,'gem_char':1,'multi':1,'vision':1,'exa':1,'gem':1},
       'prompt':{'concept':2,'prominent':1,'visual_text':1,'multi':2,'vision':1,'exa':.9,'gem':.9,'fusion':1}}
    if aux:
        return {n:{**w,'site':1,'review':3,'caption':3,'source':3,'caption_char':1,'source_char':1,'terrain':2} for n,w in m.items()}
    return m
def kern(sims,coef):
    x=sum(sims[k]*v for k,v in coef.items())/sum(coef.values())
    return .55*x+.45*x*x
def all_inputs():
    obs,aux,refs,keys,y,vec,prior=load_data()
    with np.load(D/'input/views.npz',allow_pickle=False)as z:
        B,H=encode_observations(obs,vec,aux)
        B.update(image_vectors(vec,z['views'],z['concepts']))
    return (B,H),obs,refs,keys,y,prior
def selectmix(sims,mode):
    if mode=='exa':
        return {'text':make_kernel('exa',sims)}
    if mode=='site':
        return {n:.86*kern(sims,c)+.14*sims['site'] for n,c in families().items()}
    return {n:kern(sims,c) for n,c in families(mode=='review').items()}
def priors(prior,mode):
    return baseline(prior,'auto' if mode in ('auto','site') else mode)
def train(K,y,idx,lam):
    # rows 0..58 are case scores. Last column estimates availability of a historical match
    a=idx[y[idx]>0]
    z=np.eye(60)[y[a],1:]
    labels=np.zeros((len(y),60),dtype=np.float64)
    labels[a,:59]=np.linalg.solve(K[np.ix_(a,a)]+.18+lam*np.eye(len(a)),z)
    labels[idx,59]=np.linalg.solve(K[np.ix_(idx,idx)]+.18+lam*np.eye(len(idx)),(y[idx]>0).astype(float))
    return labels
def apply(scores,P):
    z=.96*scores[:,:59]+.04*P
    ab=np.partition(z,-2,axis=1)[:,-2:]
    # ranking confidence, not a probability
    confid=.45*ab[:,1]+.20*(ab[:,1]-ab[:,0])+.35*scores[:,59]
    return np.column_stack([z.argmax(1)+1,confid,scores[:,59],ab[:,1]-ab[:,0]])
def pick(Ks,P,y,folds,idx,haz):
    # no external fold target, outcome, facility or source enters selection
    trainfolds=np.unique(folds[idx]);opts=[]
    for name,K in Ks.items():
        for l in [.08,.5]:
            oof=np.zeros((len(y),4))
            for g in trainfolds:
                sub=idx[folds[idx]!=g];query=idx[folds[idx]==g]
                co=train(K,y,sub,l)
                oof[query]=apply((K[query]+.18)@co,P[query])
            vals=[]
            for w in ['rain','snow']:
                js=idx[(y[idx]>0)&(haz[y[idx]]==w)]
                vals.append(np.mean((oof[js,0]==y[js])))
            opts.append((np.mean(vals),name,l,oof))
    # average the three highest-scoring combinations (or all when fewer)
    sol=sorted(opts,key=lambda a:-a[0])[:3]
    tv=np.zeros((len(y),4))
    for g in trainfolds:
        sub=idx[folds[idx]!=g];query=idx[folds[idx]==g]
        z=np.zeros((len(query),60))
        for _,n,l,_ in sol:z+=(Ks[n][query]+.18)@train(Ks[n],y,sub,l)/len(sol)
        tv[query]=apply(z,P[query])
    limits={}
    for w in ['rain','snow']:
        tests=idx[haz[tv[idx,0].astype(int)]==w]
        # training-only selective recommendation. Unlinked rows count as wrong if shown.
        valid=[]
        for threshold in np.arange(.30,.96,.025):
            ix=tests[tv[tests,1]>=threshold]
            if len(ix)>=12 and (tv[ix,0]==y[ix]).mean()>=.80:valid.append(float(threshold))
        limits[w]=round(min(valid),4)if valid else None
    return [(n,l)for _,n,l,_ in sol],limits
def learn(Ks,P,y,folds,idx,haz):
    chosen,limits=pick(Ks,P,y,folds,idx,haz)
    fit=[train(Ks[n],y,idx,l)for n,l in chosen]
    return chosen,limits,fit
def predict(Ks,P,ix,params,haz):
    chosen,limits,fit=params
    z=sum((Ks[k][ix]+.18)@w for (k,l),w in zip(chosen,fit))/len(fit)
    r=apply(z,P[ix])
    keep=np.array([limits[haz[int(j)]]is not None and score>=limits[haz[int(j)]]for j,score in r[:,:2]])
    return r,keep
def runall(out):
    parts,obs,refs,keys,y,prior=all_inputs();folds=validate(obs)
    sims=similarities(parts,parts);haz=np.array(['']+[r['precip_type']for r in read('data/cases.jsonl')])
    weather=np.array([x['weather']for x in refs])
    assert (weather[y>0]==haz[y[y>0]]).all()
    out.mkdir(parents=True,exist_ok=False); rows=[];log=[]
    for mode in ['exa','auto','site','review']:
        Ks=selectmix(sims,mode);P=priors(prior,mode)
        pred=np.zeros((len(y),4));ok=np.zeros(len(y),bool);seen=np.zeros(len(y))
        for fold in range(1,6):
            t=np.where(folds!=fold)[0];q=np.where(folds==fold)[0]
            # The scores of training examples never require knowing held-out labels
            labels=y.copy();labels[q]=-1
            params=learn(Ks,P,labels,folds,t,haz)
            pred[q],ok[q]=predict(Ks,P,q,params,haz)
            seen[q]+=1
            log.append(dict(mode=mode,fold=fold,n_train=len(t),n_test=len(q),chosen=params[0],limits=params[1]))
        assert all(seen==1)
        predicted=pred[:,0].astype(int)
        print(mode,'primary',[int(np.sum((weather==w)&(predicted==y)))for w in ('rain','snow')], 'eligible',[(int(np.sum((haz[predicted]==w)&ok&(predicted==y))),int(np.sum((haz[predicted]==w)&ok)))for w in ('rain','snow')], 'unlinked false accepts',sum(ok&(y==0)),flush=True)
        for i,r in enumerate(obs):
            ref=refs[i];j=predicted[i]
            rows.append(dict(mode=mode,id=r['id'],fold=r['fold'],group=r['group'],bundle=r['bundle'],weather=ref['weather'],status=ref['status'],cctv=ref['cctv'],key=ref['key'],previous=ref['previous'],neighbor=ref['neighbor'],top1=keys[j],predicted_weather=haz[j],match=int(y[i]==j)if y[i]else'',selective=keys[j]if ok[i]else'',score=round(pred[i,1],7),gap=round(pred[i,3],7)))
        # production fit is physically separate and never used to assign test results
        if mode in ('exa','auto'):
            chosen,limits,fit=learn(Ks,P,y,folds,np.arange(len(y)),haz)
            with (out/(mode+'.npz')).open('xb')as f:np.savez_compressed(f,fit=np.stack(fit),recipe=json.dumps([chosen,limits]))
    save_csv(out/'evaluation.csv',rows)
    with (out/'split_config.json').open('x',encoding='utf8')as f:json.dump(log,f,indent=2)
if __name__=='__main__':runall(Path(sys.argv[1])if len(sys.argv)>1 else D/'test')
