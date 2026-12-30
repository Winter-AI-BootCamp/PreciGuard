"""Recheck and query all 10 Chroma collections; no manual captions used."""
from pathlib import Path
import json,sys,os
here=Path(__file__).resolve().parent
os.chdir(here/'phase5');sys.path.insert(0,str(here/'phase5'))
from candidate_scores import matrix,client,collection,read,np
def run(dest):
    db=client(here/'phase5/chroma')
    assert db.count_collections()==10
    result={}
    with np.load(here/'phase5/input/vectors.npz',allow_pickle=False)as z:
        for k in ('rom','bem','cb','cr','kr'):
            for group,field in [('cases','case_id'),('rules','rule_id')]:
                rows=read(group);ids=[r[field] for r in rows]
                c=collection(db,group,k)
                docs=c.get(include=['documents'])
                assert {i:json.loads(d)for i,d in zip(docs['ids'],docs['documents'])}==dict(zip(ids,rows))
                for tag in ('exa','gem'):
                    name=k+'_'+tag
                    assert z[name].shape==(803,768)
                    x=matrix(c,z[name],ids)
                    assert x.shape==(803,len(ids)) and np.isfinite(x).all()
                    result[('rules_' if group=='rules'else'')+name]=x.astype('float32')
            print(k,'cases 59 rules 92 OK',flush=True)
    with dest.open('xb')as f:np.savez_compressed(f,**result)
    with np.load(dest)as z:assert all(np.array_equal(z[n],v)for n,v in result.items())
    print('complete',len(result),sum(a.size for a in result.values()))
if __name__=='__main__':run(here/(sys.argv[1]if len(sys.argv)>1 else 'results/search_scores.npz'))
