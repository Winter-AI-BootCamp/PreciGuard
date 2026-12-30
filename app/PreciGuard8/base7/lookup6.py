"""사진에서 기존 퓨리오사 관측문을 받은 뒤 실행하는 6차 검색. 사건 한 건을 원래 6개 필드로 반환한다."""
from rank6 import *
from new_scene import prepare
def retrieve(obs,live,model,bank):
    vec,views,concepts,prior=live
    x={k:obs[k]for k in ('exa','gem','exa_scene','gem_scene','exa_space','gem_space','exa_car','gem_car','exa_lane','gem_lane')}
    x['facility']=''
    z=encode_observations([x],vec)
    z[0].update(orig.image_vectors(vec,views,concepts))
    K=orig.selectmix(similarities(z,bank),'auto')
    P=orig.priors(prior,'auto')
    picked,_,_,_,_,_=predict(K,P,vote([x]),np.array([0]),model)
    return cases[int(picked[0])].copy()
def load_recipe():
    with np.load(ROOT/'results/phase6/new_only.npz',allow_pickle=False)as m:
        return json.loads(str(m['spec'])),m['fit'],m['majority']
def lookup(observation,photo,weights):
    """검토용 후보만 반환한다. 현장 지시로 자동 전달하지 않는다."""
    check()
    return retrieve(observation,prepare(observation,photo,weights),load_recipe(),feats()[1])
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('observation',type=Path)
    ap.add_argument('photo',type=Path)
    ap.add_argument('--weights',type=Path,required=True)
    args=ap.parse_args()
    print(json.dumps(lookup(json.loads(args.observation.read_bytes()),args.photo,args.weights),ensure_ascii=False,indent=2))
