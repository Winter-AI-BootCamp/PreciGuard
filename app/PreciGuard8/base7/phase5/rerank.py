from features import *
from sklearn.ensemble import ExtraTreesClassifier
from pathlib import Path
import csv,json,sys
D=Path(__file__).resolve().parent
def read(name):
    return [json.loads(r)for r in (D/name).read_text(encoding='utf-8-sig').splitlines()]
def save_csv(fn,rows):
    with fn.open('x',encoding='utf-8-sig',newline='')as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    with fn.open(encoding='utf-8-sig')as h:assert len(list(csv.DictReader(h)))==len(rows)
def softmax(z):
    e=np.exp(z-z.max(1,keepdims=True))
    return e/e.sum(1,keepdims=True)
def baseline(scores,mode):
    parts=[]
    for v in {'exa':['exa'],'auto':['exa','gem'],'site':['exa','gem'],'review':['exa','gem','caption']}[mode]:
        for k in CODES:
            parts.append(softmax(12*scores[k+'_'+v]))
    return np.mean(parts,axis=0)
def spec(mode):
    fs={'exa':{'exa':3,'excue':3,'exa_char':1,'sensor':1},
        'auto':{'exa':2,'gem':2,'body':2,'fusion':4,'vision':4,'gem_char':1,'exa_char':1},
        'site':{'exa':1.5,'gem':1.5,'body':1.5,'fusion':4,'vision':3,'gem_char':.6,'exa_char':.6,'site':3},
        'review':{'exa':.45,'gem':.45,'body':1,'fusion':1,'vision':1.5,'caption':3,'caption_char':2,'review':5,'source':3,'source_char':1,'site':3,'terrain':1.7}}
    return fs[mode]
def make_kernel(mode,sims):
    kw=spec(mode)
    k=sum(sims[n]*w for n,w in kw.items())/sum(kw.values())
    return .58*k+.42*k*k
def structured(mode,parts):
    return np.hstack([parts[k] for k in spec(mode) if k in ('sensor','excue','body','fusion','site','terrain','review','source')])
def train_predict(xt,xq,kt,kq,train,query,y,prior):
    # train contains only earlier examples in the four training folds.
    # 0 means no reviewed match. Cases 1..59 have a direct retrieval prior even without supervised examples.
    y0=y[train]
    z=y0>0
    labels=y0[z]
    target=np.eye(60)[y0]
    k=kt[np.ix_(train,train)];q=kq[np.ix_(query,train)]
    # Ridge regression over a kernel of independent descriptive views
    def ridge(K,X,T,r=.26):
        return (X+.25)@np.linalg.solve(K+.25+r*np.eye(len(K)),T)
    r=ridge(k[z][:,z],q[:,z],target[z,1:])
    gate=ridge(k,q,target[:,0])
    clf=ExtraTreesClassifier(n_estimators=220,random_state=2701,n_jobs=1,max_features=.55,min_samples_leaf=1)
    clf.fit(xt[train][z],labels)
    forest=np.zeros_like(r);forest[:,clf.classes_-1]=clf.predict_proba(xq[query])
    binary=ExtraTreesClassifier(n_estimators=140,random_state=2702,n_jobs=1,max_features=.55,min_samples_leaf=2)
    binary.fit(xt[train],~z)
    hold=.50*gate+.50*binary.predict_proba(xq[query])[:,1]
    rank=.48*r+.47*forest+.05*prior[query]
    cand=rank.argmax(axis=1)+1
    return dict(id=cand,hold=hold,first=rank.max(1),gate=np.where(hold>=.5,0,cand),ridge=r.argmax(1)+1,forest=forest.argmax(1)+1,base=prior[query].argmax(1)+1)
def load_data():
    obs=read('input/observations.jsonl');aux=read('input/context.jsonl');refs=read('input/reference.jsonl')
    cases=read('data/cases.jsonl')
    keys=['']+[r['case_id'] for r in cases]
    assert len(obs)==len(aux)==len(refs)==803 and len(keys)==60
    assert all(a['id']==b['id']==c['id']for a,b,c in zip(obs,aux,refs))
    y=np.array([keys.index(r['key'])for r in refs],dtype=int)
    with np.load(D/'input/vectors.npz',allow_pickle=False)as z:vec=dict(z)
    with np.load(D/'input/chroma_scores.npz',allow_pickle=False)as z:prior=dict(z)
    return obs,aux,refs,keys,y,vec,prior
def validate(obs):
    folds=np.array([r['fold']for r in obs])
    assert set(folds)=={1,2,3,4,5}
    for key,n in [('sha',803),('bundle',368),('group',276)]:
        v={r[key]:r['fold']for r in obs}
        assert len(v)==n and all(v[r[key]]==r['fold'] for r in obs)
    return folds
def run(out):
    obs,aux,refs,keys,y,vec,prior=load_data();folds=validate(obs)
    weather=np.array([r['weather']for r in refs])
    parts=encode_observations(obs,vec,aux)
    sim=similarities(parts,parts)
    results=[]
    for mode in ['exa','auto','site','review']:
        k=make_kernel(mode,sim)
        x=structured(mode,parts[0])
        pr=baseline(prior,mode)
        output={};counts=np.zeros(len(y),dtype=int)
        for fold in range(1,6):
            t=np.where(folds!=fold)[0];q=np.where(folds==fold)[0]
            counts[q]+=1
            pred=train_predict(x,x,k,k,t,q,y,pr)
            for key,a in pred.items():
                if key not in output:output[key]=np.zeros(len(y),dtype=a.dtype)
                output[key][q]=a
        assert np.all(counts==1)
        print(mode,[(f,[int(np.sum((weather==w)&(y>0)&(a==y)))for w in ('rain','snow')]) for f,a in output.items()if f not in ('hold','first')], 'unlinked held',int(np.sum((y==0)&(output['gate']==0))),flush=True)
        for j,r in enumerate(obs):
            z=refs[j]
            results.append(dict(mode=mode,id=r['id'],group=r['group'],fold=r['fold'],bundle=r['bundle'],weather=z['weather'],status=z['status'],key=z['key'],previous=z['previous'],neighbor=z['neighbor'],top1=keys[output['id'][j]],gated=keys[output['gate'][j]],hold_score=round(float(output['hold'][j]),6),ridge=keys[output['ridge'][j]],forest=keys[output['forest'][j]],prior=keys[output['base'][j]]))
    save_csv(out,results)
if __name__=='__main__':run(Path(sys.argv[1])if len(sys.argv)>1 else D/'scores'/'folds.csv')
