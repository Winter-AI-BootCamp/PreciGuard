"""로컬 Chroma 조회. 상위 폴더가 한글일 때도 상대경로를 사용한다."""
from candidate_scores import matrix,BASE,read,client,collection
from db import where_for
import numpy as np,json,sys
if __name__=='__main__':
    request=json.load(sys.stdin)
    db=client(BASE/'chroma');keys=[x['case_id']for x in read('cases')]
    rules=[x['rule_id']for x in read('rules')]
    out={}
    for k in ('rom','cr','cb','kr','bem'):
        vectors=np.array([request[k+'_'+v]for v in ('exa','gem')],dtype=np.float32)
        assert vectors.shape==(2,768)and np.isfinite(vectors).all()
        scores=matrix(collection(db,'cases',k),vectors,keys)
        regs=matrix(collection(db,'rules',k),vectors,rules)
        for j,t in enumerate(('exa','gem')):out['rules_'+k+'_'+t]=regs[j].tolist()
        for j,t in enumerate(('exa','gem')):out[k+'_'+t]=scores[j].tolist()
    print(json.dumps(out))
