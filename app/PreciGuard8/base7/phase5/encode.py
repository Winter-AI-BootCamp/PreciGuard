from pathlib import Path
import sys,os,json,time,gc,hashlib
BASE=Path(__file__).resolve().parent
def weights_for(code):
    own=BASE/'weights'/code
    if not own.exists() and os.environ.get('PRECIGUARD_WEIGHTS'):
        return Path(os.environ['PRECIGUARD_WEIGHTS'])/code
    if not own.exists() and BASE.parent.parent.name=='PreciGuard_RAG_7차':
        return BASE.parent.parent.parent/'PreciGuard_RAG_4차'/'weights'/code
    return own
def setup():
    old=BASE.parent.parent.parent/'01a2ba78-293e-7152-9043-eaac62f7b78d'/'PreciGuard_실행환경'/'tfm'
    if old.exists():sys.path.insert(0,str(old))
    for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='4'
def read(name):
    return [json.loads(r) for r in (BASE/'data'/f'{name}.jsonl').read_text(encoding='utf-8-sig').splitlines()]
def batch(code,out):
    import numpy as np,torch,transformers
    from engine.embed_core import Encoder
    start=time.perf_counter()
    model=Encoder(code,weights_for(code),threads=4)
    records=dict(index=[x['text'] for x in read('index')],queries=[x['text'] for x in read('queries')])
    for name in ['exa','gem','caption']:records[name]=[x[name] for x in read('photos')]
    plain=list(dict.fromkeys(t for v in records.values() for t in v))
    assert len(records['index'])==len(records['queries'])==151 and all(t.strip()for t in plain)
    lengths=list(map(len,model.tok(plain,add_special_tokens=True,truncation=False)['input_ids']))
    order=sorted(range(len(plain)),key=lambda i:lengths[i])
    print(code,'unique',len(plain),'max tokens',max(lengths),'start',flush=True)
    cache={}
    for i in range(0,len(order),24):
        texts=[plain[j] for j in order[i:i+24]]
        vs=model.encode(texts)
        cache.update(zip(texts,vs))
        if i%480==0:print(code,i,round(time.perf_counter()-start,1),flush=True)
    vs={k:np.stack([cache[t] for t in lines]) for k,lines in records.items()}
    meta=dict(params=model.params,torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__,max_tokens=max(lengths),unique_texts=len(plain),seconds=round(time.perf_counter()-start,2),inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((BASE/'data').glob('*.jsonl'))})
    with (out/(code+'.npz')).open('xb') as f:np.savez_compressed(f,**vs)
    with np.load(out/(code+'.npz'),allow_pickle=False) as f:
        for name,x in vs.items():assert np.array_equal(x,f[name])
    with (out/(code+'.json')).open('x',encoding='utf8')as h:json.dump(meta,h,indent=2)
    print(code,'done',meta['seconds'],flush=True)
if __name__=='__main__':
    setup()
    from engine.embed_core import MANIFEST
    out=Path(sys.argv[1]) if len(sys.argv)>1 else BASE/'vectors'
    out.mkdir(exist_ok=True)
    for code in sys.argv[2:] or ['kr','cb','rom','cr','bem']:
        assert code in MANIFEST
        batch(code,out)
        gc.collect()
