"""선택한 공개 KELIP 파일을 확인한다. 기존 파일은 교체하지 않는다."""
from pathlib import Path
import hashlib,requests,sys
dest=Path(sys.argv[1])
dest.mkdir(exist_ok=True)
for fn,sha in [('tokenizer.json','154265afc6c1e212d5e26572b0edfbc1c30ca656480352a0d8145e515d8bec13'),('pytorch_model.bin','c6bd3a3144c846cc8b6de68fff164d3762a21d6cc7e554d2d90c9bfc8e9689c1')]:
    f=dest/fn
    if not f.exists():
        r=requests.get('https://huggingface.co/navervision/KELIP/resolve/main/'+fn,timeout=(15,180));r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest()!=sha:raise ValueError('공개 파일의 해시가 달라졌습니다.')
        with f.open('xb')as h:h.write(r.content)
    with f.open('rb')as h:
        if hashlib.file_digest(h,'sha256').hexdigest()!=sha:raise ValueError(fn)
    print(fn,'OK')
