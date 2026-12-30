"""4차 색인에서 동일 조건의 1순위와 59개 전 후보 점수 추출."""
from pathlib import Path
import os, sys,json
from db import client,collection,BASE,read
import numpy as np
def load(name):
    return [json.loads(s) for s in (BASE/'input'/(name+'.jsonl')).read_text(encoding='utf-8-sig').splitlines()]
def matrix(col,x,keys):
    index={v:i for i,v in enumerate(keys)}
    y=np.zeros((len(x),len(index)),dtype=np.float64)
    for j in range(0,len(x),48):
        r=col.query(query_embeddings=x[j:j+48].tolist(),n_results=len(keys),include=['distances'])
        for i,(idx,d) in enumerate(zip(r['ids'],r['distances'])):
            if set(idx)!=set(keys):raise ValueError('사례 누락')
            y[j+i,[index[q]for q in idx]]=1-np.asarray(d)
    return y
def run(out):
    obs=load('observations');truth=load('reference');cases=read('cases')
    keys=[c['case_id'] for c in cases];weather=np.array([c['precip_type']for c in cases])
    db=client(BASE/'chroma')
    assert db.count_collections()==10 and len(keys)==59
    outputs={};baseline=[]
    with np.load(BASE/'input/vectors.npz',allow_pickle=False)as vectors:
        for model in ('rom','cr','cb','kr','bem'):
            col=collection(db,'cases',model)
            rules=collection(db,'rules',model)
            assert col.count()==59 and rules.count()==92
            records=col.get(include=['documents'])
            assert {i:json.loads(d)for i,d in zip(records['ids'],records['documents'])}==dict(zip(keys,cases))
            for mode in ('exa','gem','caption'):
                name=model+'_'+mode
                x=vectors[name];scores=matrix(col,x,keys)
                assert np.max(abs(scores-x@vectors[model+'_cases'].T))<0.00003
                outputs[name]=scores.astype('float32')
                if name=='rom_exa':
                    for j,r in enumerate(obs):
                        w=r['exa_scene'];a=keys[int(np.argmax(np.where(weather==w,scores[j],-np.inf)))]if w in ('rain','snow')else ''
                        baseline.append(a)
            print(model,'OK')
    assert len(baseline)==803 and baseline==[q['previous']for q in truth]
    print('baseline 803/803 reproduced')
    with out.open('xb')as h:np.savez_compressed(h,**outputs)
    with np.load(out,allow_pickle=False)as z:assert all(np.array_equal(z[k],v)for k,v in outputs.items())
if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else BASE/'input/chroma_scores.npz')
