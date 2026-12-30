"""공개 모델의 지정한 버전만 내려받고 파일을 검증한다. 기존 파일은 변경하지 않는다."""
import json,hashlib,sys
from pathlib import Path
import requests
BASE=Path(__file__).resolve().parent
manifest=json.loads((BASE/'engine'/'manifest.json').read_bytes())
for key in sys.argv[1:]or [json.loads((BASE/'routing.json').read_bytes())['default']]:
    assert key in ['rom','bem','cr','cb','kr']
    m=manifest[key]
    d=BASE/'weights'/key
    d.mkdir(parents=True,exist_ok=True)
    assert d.resolve().parent==(BASE/'weights').resolve()
    sums=json.loads((BASE/'engine'/'file_hashes.json').read_bytes())[key]
    for fn,sha in sums.items():
        assert fn==Path(fn).name and not fn.startswith('.')
        to=d/fn
        if to.exists():
            with to.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha
            continue
        url='https://huggingface.co/'+m['name']+'/resolve/'+m['revision']+'/'+fn
        res=requests.get(url,timeout=(20,180))
        res.raise_for_status()
        assert hashlib.sha256(res.content).hexdigest()==sha,fn
        with to.open('xb')as f:f.write(res.content)
        with to.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha
        print(key,fn,'OK')
