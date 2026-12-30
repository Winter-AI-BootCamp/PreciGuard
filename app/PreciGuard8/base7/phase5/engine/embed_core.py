"""오프라인 한국어 전용 인코더. 고정된 다섯 체크포인트의 식별자와 파일 지문을 검증한다."""
from pathlib import Path
import hashlib,json,os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_TELEMETRY'):
    os.environ[k]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
ROOT=Path(__file__).resolve().parent
MANIFEST=json.loads((ROOT/'manifest.json').read_bytes())
ALLOW={'rom':'jhgan/ko-sroberta-multitask','cb':'BM-K/KoSimCSE-bert-multitask',
       'bem':'jhgan/ko-sbert-multitask','kr':'snunlp/KR-SBERT-V40K-klueNLI-augSTS',
       'cr':'BM-K/KoSimCSE-roberta-multitask'}
if {k:m['name'] for k,m in MANIFEST.items()}!=ALLOW:
    raise ValueError('허용 목록이 다릅니다')
def digest(p):
    with Path(p).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
class Encoder:
    def __init__(self,code,folder,threads=2):
        from transformers import AutoModel,AutoTokenizer
        import torch
        torch.set_num_threads(threads)
        self.t=torch
        self.cf=c=MANIFEST[code]
        d=Path(folder).resolve(strict=True)
        files=[(c['filename'],'sha256'),('config.json','config_sha256'),('tokenizer.json','tokenizer_sha256')]
        for n,f in files:
            if digest(d/n)!=c[f]:raise ValueError('체크포인트 파일을 확인하세요 '+n)
        self.tok=AutoTokenizer.from_pretrained(d,local_files_only=True,use_fast=True,trust_remote_code=False)
        net,diag=AutoModel.from_pretrained(d,local_files_only=True,trust_remote_code=False,weights_only=True,
                       use_safetensors=c['filename'].endswith('.safetensors'),dtype=torch.float32,output_loading_info=True)
        for k in ('unexpected_keys','missing_keys'):
            diag[k]=[v for v in diag.get(k,[])if not v.endswith(('position_ids','token_type_ids'))]
        if any(diag.values()) or net.config.hidden_size!=768:raise RuntimeError('모델 검사 실패')
        self.model=net.eval().to('cpu')
        self.params=sum(v.numel()for v in self.model.parameters())
    def encode(self,seq):
        if not seq or not all(isinstance(a,str)and a.strip()for a in seq):
            raise ValueError('질문에 빈 값이 있습니다.')
        t=self.t
        if any(len(x)>self.cf['max_tokens']for x in self.tok(seq,add_special_tokens=True,truncation=False)['input_ids']):
            raise ValueError('문장을 128 토큰 이내로 줄여 주세요. 자동 잘림을 허용하지 않습니다.')
        with t.inference_mode():
            inp=self.tok(seq,padding=True,truncation=False,return_tensors='pt')
            last=self.model(**inp).last_hidden_state
            if self.cf['pooling']=='cls':v=last[:,0,:]
            elif self.cf['pooling']=='mean':
                mask=inp['attention_mask'].unsqueeze(-1).to(dtype=last.dtype)
                v=(last*mask).sum(1)/mask.sum(1).clamp(min=1)
            else:raise ValueError('미승인 풀링')
            a=t.nn.functional.normalize(v,dim=-1).cpu().numpy()
            if a.shape!=(len(seq),768)or not np.isfinite(a).all()or not np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-5):
                raise ValueError('벡터 검증 실패')
            return a

