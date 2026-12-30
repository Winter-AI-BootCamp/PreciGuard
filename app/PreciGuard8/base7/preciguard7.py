"""팀용 진입점. 후보 검색과 공개할 근거는 분리하고, 보류 시엔 내용도 비운다."""
from service7 import *
from snow7 import use,special,SPECIAL
def startup7():
    validate()
    lock=json.loads((ROOT/'audit/production_lock.json').read_bytes())
    if any(hc(ROOT/p)!=s for p,s in lock['files'].items()):raise ValueError('자료 지문 확인 필요')
    if vision7.MODEL!=MODEL or vision7.EXA!=EXA:raise ValueError('model')
def decide7(x,g,e,z,b,C,R):
    if any(not isinstance(a,str)or len(a)!=1 or a not in TAGS for a in (g,e))or (use(x,g,e)and (not isinstance(z,str)or len(z)!=1 or z not in 'XTEMQPNKD'))or(not use(x,g,e)and z!='-'):
        raise ValueError('판독값 무결성')
    # A broad mixed-hazard tag can be refined by the specialist only if prior weather evidence agrees.
    gm,ex=g,e
    both=x['exa_scene']==x['gem_scene']=='snow'
    snowpath=both and b['weather']=='snow' and g in 'EMQPNKD' and z in 'EMQPNKD' and e not in 'RTH'
    if snowpath:
        if e in 'YXD' or e==z:ex=z
        if g=='D' and z==e:gm=z
    info,reply=rank7(x,gm,ex,b,C,R)
    info.update(gem_tag=g,exa_tag=e,snow_tag=z)
    # Preserve a primary visual alarm even when the proposed case seems to fit.
    text=x['exa']+' '+x['gem']
    if any(t in 'RHT' for t in (g,e,z)):
        reply=hold('고립·사고·대피 정황 직접 확인')
    elif b['weather']=='rain' and re.search(r'경계.{0,6}사라|전체.{0,10}(덮|물|잠|침수)|전체.{0,5}흙탕|전면.{0,8}(침수|잠|덮)|지붕만|천장|침수.{0,6}차량',text):
        reply=hold('차량·생활권 또는 전면 침수 확인 필요')
    elif z!='-' and (z=='X' or b['weather']!='snow' or not matched(info['scene'],scene_of(z,b['scene'],x))):
        reply=hold('폭설 전용 판독 불일치')
    elif info['scene']=='V' and not re.search('차량|승용|트럭|자동차|차체',text):
        reply=hold('차량 존재 불명')
    # A risk tag does not establish a documented rescue or evacuation. For all rain photos
    # use the historical ranker as the single candidate; the new checks may suppress, never swap it.
    if b['weather']=='rain':
        j=b['index']
        info['top1']=ids[j];info['cos_case']=round(float(C[j]),6)
        if reply['status']!='HOLD':
            if C[j]<=0:reply=hold('검색 방향 불일치')
            else:reply=present(cases[j],reply['rule'],info['scene'],x)
    if reply['status']!='HOLD':
        if reply['case']['case_id']!=info['top1']or reply['rule']['rule_id']!=info['rule']:raise ValueError()
    return info,reply
def online(x,vect,model,bank,g,e,z):
    v,views,concepts,scores=vect
    fv=encode_observations([x],v);fv[0].update(orig.image_vectors(v,views,concepts))
    K=orig.selectmix(similarities(fv,bank),'auto')
    P=orig.priors(scores,'auto');C,R=average(scores)
    b=rank_parts(K,P,vote([x]),np.array([0]),model)[0]
    return decide7(x,g,e,z,b,C[0],R[0])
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
