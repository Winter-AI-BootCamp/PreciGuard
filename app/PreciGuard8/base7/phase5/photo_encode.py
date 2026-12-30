import sys,json,hashlib,io
from pathlib import Path
D=Path(__file__).resolve().parent
import numpy as np
from PIL import Image,ImageOps
def load_KELIP(weights):
    old=D.parent.parent.parent/'01a2ba78-293e-7152-9043-eaac62f7b78d'/'PreciGuard_실행환경'/'tfm'
    if old.exists() and 'tokenizers' not in sys.modules:sys.path.append(str(old))
    import image_features as v
    v.torch.set_num_threads(4)
    pv=v.prompts(Path(weights))
    return v,pv
def views(im):
    im=ImageOps.exif_transpose(im).convert('RGB')
    # Keep aspect ratio. Include original edges and a closer view of the road surface.
    a,b=im.size
    whole=ImageOps.pad(im,(224,224),color=(123,117,104),method=Image.Resampling.BICUBIC)
    bottom=im.crop((int(a*.12),int(b*.31),int(a*.88),int(b*.98)))
    return [whole,bottom]
def run(root,weights,out):
    v,pv=load_KELIP(weights)
    print('KELIP concepts',len(pv),flush=True)
    files=[json.loads(l)for l in (D/'input/image_paths.jsonl').read_text('utf8').splitlines()]
    rows=[]
    for j in range(0,len(files),12):
        buf=[]
        for t in files[j:j+12]:
            f=(root/t['path']).resolve(strict=True)
            assert f.is_relative_to(root.resolve())
            b=f.read_bytes()
            assert hashlib.sha256(b).hexdigest()==t['sha']
            with Image.open(io.BytesIO(b))as im:buf.extend(views(im))
        rows.append(v.image_vec(buf).reshape(-1,2,512))
        if j%120==0:print('images',j,flush=True)
    mat=np.concatenate(rows)
    assert mat.shape==(803,2,512) and np.allclose(np.linalg.norm(mat,axis=-1),1,atol=1e-4)
    with out.open('xb')as h:np.savez_compressed(h,views=mat,concepts=pv,labels=list(v.QUESTIONS))
    with np.load(out,allow_pickle=False)as f:assert np.array_equal(f['views'],mat)
    print('OK',len(mat),flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
