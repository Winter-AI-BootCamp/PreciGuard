"""팀 연동용. 퓨리오사에서 얻은 두 관측문과 원본 한 장을 받는다. API 호출 없음."""
from ranking import *
import os,hashlib,importlib.util,subprocess
from encode import setup,weights_for
def reference_bank():
    # Cached observations and numeric vectors only. No reference keys or outcome CSV.
    records=read('input/observations.jsonl')
    with np.load(D/'input/vectors.npz',allow_pickle=False)as f:
        vec={k:f[k]for k in f if not k.endswith('_caption') and not k.endswith('_cases')}
    with np.load(D/'input/views.npz',allow_pickle=False)as f:
        bank=encode_observations(records,vec)
        bank[0].update(image_vectors(vec,f['views'],f['concepts']))
    return bank
def get_prior(vectors):
    v={name:arr[0].tolist()for name,arr in vectors.items() if name!='kelip'}
    old=D.parent.parent.parent.parent/'온디바이스 수업 실습/local_llm_rngd/.venv/Scripts/python.exe'
    py=sys.executable if importlib.util.find_spec('chromadb')else os.environ.get('PRECIGUARD_DB_PYTHON',str(old))
    response=subprocess.run([py,'-B','bridge.py'],cwd=D,input=json.dumps(v),encoding='utf-8',env={**os.environ,'PYTHONUTF8':'1'},capture_output=True)
    if response.returncode:raise RuntimeError(response.stderr[-1000:])
    return {k:np.array([a],dtype=np.float32)for k,a in json.loads(response.stdout).items()}
def infer(obs,vec,views,concepts,prior,params,bank):
    cases=read('data/cases.jsonl')
    haz=np.array(['']+[x['precip_type'] for x in cases])
    fields_q=encode_observations([obs],vec)
    fields_q[0].update(image_vectors(vec,views,concepts))
    Ks=selectmix(similarities(fields_q,bank),'auto')
    p=priors(prior,'auto')
    out,accept=predict(Ks,p,np.array([0]),params,haz)
    first=int(out[0,0])
    return cases[first-1],bool(accept[0]),out[0,1:].tolist()
def prepare(obs,photo,root):
    from photo_encode import load_KELIP,views
    from PIL import Image,ImageOps
    import torch,gc
    setup()
    from engine.embed_core import Encoder
    vectors={}
    for tag in ['exa','gem']:
        if not obs[tag].strip() or obs[tag+'_scene'] not in ('unknown','rain','snow'):raise ValueError('관측문과 날씨 판독을 확인하세요.')
        if obs[tag+'_space']not in ('tunnel','bank','bridge','road','walk','slope','building','other'):raise ValueError('장소 판독값 확인 필요')
        assert all(obs[tag+'_'+k]in (0,1) for k in ('car','lane'))
    for code in CODES:
        encoder=Encoder(code,weights_for(code),threads=3)
        mat=encoder.encode([obs['exa'],obs['gem']])
        vectors[code+'_exa']=mat[0:1];vectors[code+'_gem']=mat[1:2]
        del encoder
        gc.collect()
    v,concept_vec=load_KELIP(root)
    with Image.open(photo)as image:
        im=ImageOps.exif_transpose(image).convert('RGB')
        # Reproduce the original centre + letterboxed KELIP descriptor exactly.
        a,b=im.size
        c,h=[int(224*p/min(a,b))for p in (a,b)]
        l,t=round((c-224)/2),round((h-224)/2)
        middle=im.resize((c,h),Image.Resampling.BICUBIC).crop((l,t,l+224,t+224))
        c,h=[max(1,round(224*p/max(a,b)))for p in (a,b)]
        full=Image.new('RGB',(224,224),(123,117,104))
        full.paste(im.resize((c,h),Image.Resampling.BICUBIC),((224-c)//2,(224-h)//2))
        data=v.image_vec([middle,full,*views(im)])
    vectors['kelip']=norm(data[:1]+data[1:2])
    return vectors,data[None,2:,:],concept_vec,get_prior(vectors)
def photo_retrieve(observation,photo,weights=None):
    """신규 장면 전용. 평가 시에는 폴드별 검증 결과를 사용한다."""
    root=Path(weights) if weights else D.parent/'kelip'
    args=prepare(observation,photo,root)
    with np.load(D/'test/auto.npz',allow_pickle=False)as m:
        chosen,limits=json.loads(str(m['recipe']))
        params=(chosen,limits,m['fit'])
    row,ok,scores=infer(observation,*args,params,reference_bank())
    # Review suggestion only. No unverified operational directive is generated.
    return dict(cases=[row] if ok else [],review_candidate=row,needs_review=True,withheld=not ok)
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser()
    a.add_argument('observation',type=Path)
    a.add_argument('photo',type=Path)
    a.add_argument('--weights',type=Path)
    x=a.parse_args()
    print(json.dumps(photo_retrieve(json.loads(x.observation.read_bytes()),x.photo,x.weights),ensure_ascii=False,indent=2))
