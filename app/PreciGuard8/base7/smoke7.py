"""End-to-end smoke checks for interface parity, never included in cross-validation scores."""
from service7 import *
def run():
    p=argparse.ArgumentParser()
    p.add_argument('--photos',type=Path,required=True);p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--env',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    obs=jl('phase5/input/observations.jsonl')
    listing=jl('data/images.jsonl');outputs=[]
    for w in ['rain','snow']:
        j=next(j for j,o in enumerate(obs) if o['exa_scene']==w==o['gem_scene'])
        photo=(args.photos/listing[j]['path']).resolve(strict=True)
        assert photo.is_relative_to(args.photos.resolve()) and hc(photo)==obs[j]['sha']
        r=from_camera(photo,args.weights,args.env)
        print(w,obs[j]['id'],r['status'],r['reason'],flush=True)
        if '실패' in r['reason']:raise ValueError('integration check failed')
        outputs.append(dict(id=obs[j]['id'],category=w,models=[MODEL,EXA],status=r['status'],reason=r['reason'],six_fields=(r['case']is None or tuple(r['case'])==FIELDS)))
    with args.out.open('x',encoding='utf8')as h:json.dump(outputs,h,ensure_ascii=False,indent=1)
    assert json.loads(args.out.read_bytes())==outputs
if __name__=='__main__':run()
