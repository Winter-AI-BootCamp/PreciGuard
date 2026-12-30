"""Chroma 검색 및 원문 보존. 색인 벡터는 상황에 대해서만 주입한다."""
from pathlib import Path
import json,os
os.environ['ANONYMIZED_TELEMETRY']='False'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['RAYON_NUM_THREADS']='2'
import chromadb
from chromadb.config import Settings
from encode import BASE,read
def client(path):
    location=os.path.relpath(Path(path).resolve(),Path.cwd())
    if os.name=='nt' and not location.isascii():
        raise ValueError('PreciGuard 폴더에서 실행하고 DB 하위 폴더에는 영문 이름을 사용하세요.')
    return chromadb.PersistentClient(path=location,settings=Settings(anonymized_telemetry=False,allow_reset=False))
def where_for(weather,group):
    if weather not in ('rain','snow','common','all'):raise ValueError(weather)
    if weather=='all' or weather=='common':return None
    return {'weather':{'$in':[weather,'common']}} if group=='rules' else {'weather':weather}
def collection(db,group,code):
    return db.get_collection(name=group+'_'+code,embedding_function=None)
def search_batch(col,vectors,weather,group,k=1):
    res=col.query(query_embeddings=vectors.tolist(),n_results=k,where=where_for(weather,group),include=['distances'])
    return [(row[0],float(1-d[0])) for row,d in zip(res['ids'],res['distances'])]
def add(db,code,vec):
    ix=read('index')
    payload={x.get('case_id')or x.get('rule_id'):x for x in read('cases')+read('rules')}
    for group,num in [('cases',59),('rules',92)]:
        loc=[i for i,x in enumerate(ix)if x['group']==group]
        ids=[ix[i]['key'] for i in loc]
        assert len(loc)==num==len(set(ids))
        col=db.create_collection(name=group+'_'+code,embedding_function=None,configuration={'hnsw':{'space':'cosine','ef_search':200,'ef_construction':200,'num_threads':2,'batch_size':10,'sync_threshold':10}})
        col.add(ids=ids,embeddings=vec[loc].tolist(),documents=[json.dumps(payload[i],ensure_ascii=False) for i in ids],metadatas=[{'weather':ix[j]['weather']}for j in loc])
        assert col.count()==num
        chk=col.get(include=['documents'])
        assert {i:json.loads(d) for i,d in zip(chk['ids'],chk['documents'])}=={k:payload[k] for k in ids}
