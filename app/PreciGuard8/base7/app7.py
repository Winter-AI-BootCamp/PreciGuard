"""Final integration. The snow specialist participates in validation, never directly replaces the retrieved case."""
from preciguard7 import *
def gate(x,g,e,z,b,C,R):
    # Fix the single comparison candidate before consulting the snow specialist.
    pre,_=rank7(x,g,e,b,C,R)
    base=j=b['index']
    if b['weather']=='snow':j=ids.index(pre['top1'])
    info,reply=decide7(x,g,e,z,b,C,R)
    info['top1']=ids[j];info['cos_case']=round(float(C[j]),6)
    if reply['status']!='HOLD':
        if C[j]<=0:reply=hold('검색 방향 불일치')
        else:reply=present(cases[j],reply['rule'],info['scene'],x)
    if reply['status']!='HOLD'and (reply['case']['case_id']!=info['top1'] or reply['rule']['rule_id']!=info['rule']):raise ValueError()
    return info,reply
def online(x,vect,model,bank,g,e,z):
    v,views,concepts,scores=vect
    fv=encode_observations([x],v);fv[0].update(orig.image_vectors(v,views,concepts))
    K=orig.selectmix(similarities(fv,bank),'auto')
    P=orig.priors(scores,'auto');C,R=average(scores)
    b=rank_parts(K,P,vote([x]),np.array([0]),model)[0]
    return gate(x,g,e,z,b,C[0],R[0])
def camera(photo,weights,env=None,observation=None):
    try:
        startup7()
        key=credentials(env);raw=Path(photo).read_bytes();frame=photo_payload(raw)
        if observation is None:x=observe(key,frame)
        else:
            if observation.get('source_models')!={'exa':EXA,'gem':MODEL} or observation.get('sha')!=hashlib.sha256(raw).hexdigest():return hold('관측 출처 모델 또는 이미지 불일치')
            x=clean_obs(observation)
        a=first_tag(key,frame);b=secondary(key,frame)
        z=special(key,frame) if use(x,a,b)else'-'
        vec=prepare(x,Path(photo),Path(weights))
        if hashlib.sha256(raw).hexdigest()!=hc(Path(photo)):return hold('관측 중 입력 변경')
        return online(x,vec,load_recipe(),feats()[1],a,b,z)[1]
    except Exception as err:return hold('입력·체크포인트·서버·검색 검증 실패 ('+type(err).__name__+')')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('photo',type=Path);p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--env',type=Path);p.add_argument('--observed',type=Path)
    args=p.parse_args()
    try:r=camera(args.photo,args.weights,args.env,json.loads(args.observed.read_bytes())if args.observed else None)
    except Exception:r=hold('관측 입력 오류')
    print(json.dumps(r,ensure_ascii=False,indent=2))
