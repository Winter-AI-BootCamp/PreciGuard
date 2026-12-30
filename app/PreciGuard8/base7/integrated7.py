"""7차 이중 판독. 관측과 출처가 일치하는 근거 쌍만 반환한다."""
from engine7 import *
from safety_view import SECOND,secondary
import vision7
from vision7 import tag as first_tag
policies=jl('data/policy_check.jsonl')
index_policy={u['rule_id']:u for u in policies}
def validate():
    startup()
    x=json.loads((ROOT/'audit/release_lock.json').read_bytes())
    if any(hc(ROOT/p)!=s for p,s in x['files'].items()):raise ValueError('잠긴 코드·근거표 변동')
    if (MODEL,EXA)!=('furiosa-ai/gemma-4-31B-it-FP8-block','furiosa-ai/EXAONE-4.5-33B-FP8'):raise ValueError('모델 차단')
    if len(index_policy)!=3 or not all(a['url'] in rules[rule_ids.index(a['rule_id'])]['source']for a in policies):raise ValueError('공식 자료 대조 실패')
def eligible(rule,kind,weather0,obs):
    if rule not in rules:return False
    rid=rule['rule_id'];p=rulemap[rule_ids.index(rid)]
    if weather[rid]not in (weather0,'common'):return False
    if p['role']=='primary' and kind in p['codes'] and source_ok(rule,True):return True
    if rid in index_policy:
        z=index_policy[rid]
        if kind not in z['codes'] or z['url'] not in rule['source'] or not source_ok(rule):return False
        if rid=='홍수_166' and not any('지하차도'in obs[v] and '굴다리'not in obs[v]for v in ('exa','gem')):return False
        return True
    return False
def present(c,r,k,obs):
    if not c or not r or c.get('case_id')not in ids or r.get('rule_id')not in rule_ids:return hold('원문·출처 누락')
    i=ids.index(c['case_id'])
    if c!=cases[i] or tuple(c)!=FIELDS or not source_ok(c) or not k or k not in review[i]['codes'] or c['precip_type']!=('snow' if k in SNOWC else 'rain'):return hold('사례 부적합')
    if not eligible(r,k,c['precip_type'],obs) or r!=rules[rule_ids.index(r['rule_id'])]:return hold('공식 자료 부적합')
    policy=index_policy.get(r['rule_id'])
    kind='과거 정부 대책 · 당시 상황관리 참고' if policy else '법령 조문 · 적용 요건 검토용'
    note=policy['scope'] if policy else '기관 권한·대상 시설·구간·시점 및 법적 요건은 별도 확인 필요'
    a={'장면 분류':rubric[codes.index(k)]['name'],'과거 기록 구분':profiles[i]['source_category'],
       '과거 상황':c['situation'],'과거 대응':c['response'],'비교 한계':review[i]['reason'],
       '자료 성격':kind,'공식 자료 요약':r['text'],'범위':r['scope'],'적용 전 확인':note,
       '근거':[{'id':c['case_id'],'source':c['source']},{'id':r['rule_id'],'source':r['source']}]}
    return dict(status='REFERENCE' if policy else 'REVIEW',reason='',case=c.copy(),rule=r.copy(),answer=a,requires_human=True,
                notice='과거 대응과 정부 대책 참고만 가능 · 현장 적용 판단 보류' if policy else '유사 기록과 조문 검토용 · 현장 적용 판단 보류')
def negotiate(oa,ob,b,x):
    # The base prediction breaks ties. A single conflicting frame cannot overrule both existing readers.
    a=scene_of(oa,b['scene'],x);d=scene_of(ob,b['scene'],x);s=b['scene']
    vs=[x['exa_scene'],x['gem_scene']]
    if a==d and a!='Z' and (('snow'if a in SNOWC else 'rain')==b['weather'] or ('snow'if a in SNOWC else 'rain')in vs):
        # Checking for an underpass also accounts for details omitted by a road-level label.
        if a=='D' and s in ('U','V','T') and 'tunnel' in (x['exa_space'],x['gem_space']):return s
        if a=='S' and s in ('C','I','L','A','F'):return s
        return a
    if b['weather']=='rain':
        if 'R'in (a,d) and (x['exa_car'] or x['gem_car']):return 'R'
        return s
    specifics=[v for v in (a,d) if v in 'CILFAJW']
    if len(specifics)==1 and (a in 'SZ' or d in 'SZ'):return specifics[0]
    if s in specifics:return s
    return s
def rank7(x,t,u,b,cvec,rvec):
    k=negotiate(t,u,b,x)
    we=('snow'if k in SNOWC else 'rain')if k!='Z'else b['weather']
    base=b['index']
    pool=[j for j,a in enumerate(review)if k in a['codes']and cases[j]['precip_type']==we]
    order=lambda j:float(b['all'][j])+.1*float(cvec[j])
    j=max(pool,key=order)if pool else base
    if k=='S' and base in pool:j=base
    rp=[l for l,r in enumerate(rules) if weather[rule_ids[l]]in (we,'common')]
    raw=max(rp,key=lambda l:rvec[l])
    valid=[l for l in rp if eligible(rules[l],k,we,x)]
    # National legislation is preferred to a historic ministry plan where both could be shown.
    l=max(valid,key=lambda a:(rulemap[a]['role']=='primary',float(rvec[a])))if valid else None
    meta=dict(base=ids[base],top1=ids[j],gem_tag=t,exa_tag=u,base_scene=b['scene'],scene=k,predicted=we,
       link=round(b['link'],6),rank=round(b['rank'],6),cos_case=round(float(cvec[j]),6),
       rule_unfiltered=rule_ids[raw],rule=rule_ids[l]if l is not None else '',cos_rule=round(float(rvec[l]),6)if l is not None else None)
    def no(reason):return meta,hold(reason)
    if not np.isfinite([b['rank'],b['link'],*b['all'],*cvec,*rvec]).all():return no('점수 오류')
    rich=x['exa']+' '+x['gem'];spaces={x['exa_space'],x['gem_space']}
    if any(v in 'RHJ' for v in (k,b['scene']))or any(v in 'RHT'for v in (t,u))or re.search('구조대|인명구조|고립|수색|대피 중|충돌|추돌|구급|갇혀|갇힌|지붕 위|차량 지붕',rich):
        return no('고립·사고·대피 정황 직접 확인')
    if we=='rain' and (x['exa_car'] or x['gem_car'] or re.search('차량.{0,10}(잠겨|잠긴|침수|떠 있)|차체|완전히 잠|전체가.{0,8}잠|차선과 경계가 사라|통행로 전체|상가|주택',rich)):
        return no('차량·생활권 또는 전면 침수 확인 필요')
    if not all(len(v)==1 and v in TAGS for v in (t,u))or t in 'XY' or u in 'XY' or k=='Z':return no('피해 또는 통행 공간 불명')
    prev=[x['exa_scene'],x['gem_scene']]
    if we!=b['weather']or we not in prev or ('rain'in prev and 'snow'in prev):return no('재난 판독 충돌')
    if not all(matched(k,c)for c in (scene_of(t,b['scene'],x),scene_of(u,b['scene'],x),b['scene'])):return no('시설·위험 장면 불일치')
    if k in 'UVT' and 'tunnel' not in spaces:return no('시설 확인 필요')
    if k in 'BP' and not spaces&{'bank','bridge','walk'}:return no('시설 확인 필요')
    if k in 'DSWCL' and not spaces&{'bridge','road','slope'}:return no('시설 확인 필요')
    if not pool or j not in pool:return no('검증된 대응 없음')
    if l is None:return no('직접 검토 가능한 공통 근거 없음')
    if b['link']<.50 or b['rank']<.35:return no('연결 또는 순위 근거 약함')
    if cvec[j]<=0 or rvec[l]<=0:return no('검색 방향 불일치')
    return meta,present(cases[j],rules[l],k,x)
def checked(x,t,u,b,cs,rs):
    try:
        if any(not isinstance(v,str)or len(v)!=1 or v not in TAGS for v in (t,u)):return hold('추가 판독 형식 오류')
        return rank7(x,t,u,b,cs,rs)[1]
    except (KeyError,ValueError,TypeError,IndexError,AttributeError,RuntimeError):return hold('입력 또는 근거 검증 오류')
