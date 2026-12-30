"""Single production and out-of-fold decision path. No photo answers loaded by the ranker."""
from rank6 import *
from vision7 import MODEL,EXA,TAGS
from urllib.parse import urlsplit
import re,math
SNOWC='SWCILFAJ'
SNOWT='TEMQPNKD'
tagmap={'T':'J','E':'I','M':'L','Q':'C','P':'F','N':'A','K':'W','D':'S','R':'R','H':'H','U':'U','B':'B','W':'D','Y':'Z','X':'Z'}
rules=jl('data/rules.jsonl')
rule_ids=[r['rule_id']for r in rules]
rulemap=jl('data/rule_profiles.jsonl')
review=jl('data/case_review.jsonl')
weather={r['key']:r['weather']for r in jl('data/index.jsonl')}
FIELDS=('case_id','situation','precip_type','depth_cm','response','source')
validmodel={'rom':'klue/roberta-base','bem':'klue/bert-base','cb':'klue/bert-base','cr':'klue/roberta-base','kr':'KR-BERT-V40K'}
def startup():
    check()
    if not __debug__:raise RuntimeError('Python 최적화 모드 사용 금지')
    for file,sha in json.loads((ROOT/'audit/input_lock.json').read_bytes())['files'].items():
        if hc(ROOT/file)!=sha:raise ValueError('자료 버전 확인 필요')
    catalog=json.loads((LEGACY/'engine/manifest.json').read_bytes())
    if {k:x['base_model']for k,x in catalog.items()}!=validmodel:raise ValueError('허용 기반 불일치')
    assert len(rules)==len(rulemap)==len(set(rule_ids))==92 and rule_ids==[r['rule_id']for r in rulemap]
    assert len(review)==59 and ids==[a['case_id']for a in review]
    assert all(set(a['codes'])<=set(b['related_scenes'])for a,b in zip(review,profiles))
    assert len(set(ids))==59 and all(tuple(c)==FIELDS for c in cases)
def source_ok(row,is_rule=False):
    s=row.get('source','')
    if not isinstance(s,str) or '|' not in s:return False
    m=re.findall(r'https?://[^\s|<>]+',s)
    if len(m)!=1:return False
    try:u=urlsplit(m[0])
    except ValueError:return False
    if not u.hostname or not u.path or u.username or u.password:return False
    if is_rule and (u.scheme!='https' or u.hostname not in ('law.go.kr','www.law.go.kr')):return False
    return True
def safe_case(row,official,scene):
    if not isinstance(row,dict)or not isinstance(official,dict):return False
    id1=row.get('case_id');id2=official.get('rule_id')
    if id1 not in ids or id2 not in rule_ids:return False
    i=ids.index(id1);j=rule_ids.index(id2)
    return (tuple(row)==FIELDS and row==cases[i] and official==rules[j] and
        source_ok(row) and source_ok(official,True) and scene in review[i]['codes']and scene in rulemap[j]['codes']and
        rulemap[j]['role']=='primary' and weather[id2] in ('common',row['precip_type'])and
        row['precip_type']==('snow'if scene in SNOWC else 'rain'))
def hold(reason):
    return dict(status='HOLD',reason=reason,case=None,rule=None,answer=None,requires_human=True,notice='답변 보류 · 담당자 직접 확인 필요')
def display(row,official,scene):
    if not safe_case(row,official,scene):return hold('원문·출처·유형 불일치')
    i=ids.index(row['case_id'])
    return dict(status='REVIEW',reason='',case=row.copy(),rule=official.copy(),answer={
       '검토 장면':rubric[codes.index(scene)]['name'],
       '과거 기록 구분':profiles[i]['source_category'],
       '과거 상황':row['situation'],'과거 대응':row['response'],
       '검토할 규정':official['text'],'적용 범위와 한계':official['scope'],
       '근거':[{'id':row['case_id'],'source':row['source']},{'id':official['rule_id'],'source':official['source']}]
       },requires_human=True,notice='유사 기록과 조문 검토용 · 현재 현장 적용 여부 미확정')
def rank_parts(K,P,V,idx,model):
    spec,fits,base=model
    z=sum((K[op[2]][idx]+.18)@m for op,m in zip(spec,fits))/len(spec)
    weight=float(np.mean([op[-1]for op in spec]))
    choice,wh,kind,top=rank(z,P[idx],V[idx],weight)
    full=.96*((1-weight)*(.78*z[:,59:118]+.22*(z[:,118:-2]@A))+weight*z[:,:59])+.04*P[idx]
    return [dict(index=int(j),scene=codes[int(k)],weather='snow' if w else 'rain',link=float(z[h,-2]),rank=float(t),all=full[h])for h,(j,k,w,t)in enumerate(zip(choice,kind,wh,top))]
def average(scores):
    out=[]
    for kind,n in [('',59),('rules_',92)]:
        parts=[scores[kind+code+'_'+tag]for code in validmodel for tag in ('exa','gem')]
        q=np.mean(np.stack(parts),axis=0)
        if q.shape[1]!=n or not np.isfinite(q).all():raise ValueError('invalid vector result')
        out.append(q)
    return tuple(out)
def scene_of(tag,base,obs):
    k=tagmap.get(tag,'Z')
    if k=='U':
        if base=='T':return 'T'
        if base=='V' or obs['exa_car'] or obs['gem_car']:return 'V'
    if k=='B' and base=='P':return 'P'
    return k
def matched(a,b):
    return a==b or any(a in p and b in p for p in ('UV','BP','SW'))
def predict7(obs,tag,b,sim,reg):
    # Rank once, then validate. Neither gate nor evaluation changes the selected case.
    if not isinstance(tag,str)or len(tag)!=1 or tag not in TAGS:raise ValueError('tag')
    initial=b['index'];k=scene_of(tag,b['scene'],obs);known=k!='Z'
    w=('snow' if k in SNOWC else 'rain')if known else b['weather']
    views=[obs[v+'_scene']for v in ('exa','gem')]
    cue_accepted=known and (w==b['weather'] or w in views)
    active=k if cue_accepted else b['scene']
    if not cue_accepted:w=b['weather']
    subset=[i for i,u in enumerate(review)if active in u['codes'] and cases[i]['precip_type']==w]
    # Base and added view do not both support an alternative if the added tag is unknown.
    if cue_accepted and subset:
        alt={'C':'S','L':'S','W':'L','D':'P','F':'A','I':'L','S':'C'}.get(active)
        def preference(i):
            overlap=int(bool(alt and alt in profiles[i]['related_scenes']))
            return float(b['all'][i])+.1*float(sim[i])+.12*overlap
        chosen=max(subset,key=preference)
    else:chosen=initial
    row=cases[chosen]
    pool=[i for i,r in enumerate(rules)if weather[rule_ids[i]]in (w,'common')]
    rawrule=max(pool,key=lambda i:float(reg[i]))
    eligible=[i for i in pool if rulemap[i]['role']=='primary' and active in rulemap[i]['codes'] and source_ok(rules[i],True)]
    j=max(eligible,key=lambda i:float(reg[i])) if eligible else None
    info=dict(base=ids[initial],top1=ids[chosen],view=tag,base_scene=b['scene'],scene=active,
              predicted=w,link=round(b['link'],6),rank=round(b['rank'],6),cos_case=round(float(sim[chosen]),6),
              rule_unfiltered=rule_ids[rawrule],rule=rule_ids[j] if j is not None else '',
              cos_rule=round(float(reg[j]),6) if j is not None else None)
    def reject(r):return info,hold(r)
    if not np.isfinite([b['rank'],b['link'],*b['all'],*sim,*reg]).all():return reject('점수 형식 오류')
    if k in ('R','J','H')or b['scene'] in ('R','J','H') or re.search('구조대|인명구조|고립|수색|대피 중|충돌|추돌|구급|갇혀|갇힌|지붕 위|차량 지붕',obs['exa']+' '+obs['gem']):
        return reject('고립·사고·대피 정황 직접 확인')
    if not known:return reject('피해 또는 통행 공간 불명')
    if not cue_accepted or w!=b['weather'] or w not in views or ('rain'in views and 'snow'in views):return reject('재난 판독 충돌')
    if not matched(k,b['scene']):return reject('시설·위험 장면 불일치')
    if active in 'UVT' and 'tunnel' not in (obs['exa_space'],obs['gem_space']):return reject('시설 확인 필요')
    if active in 'BP' and not set([obs['exa_space'],obs['gem_space']])&{'bank','bridge','walk'}:return reject('시설 확인 필요')
    if active=='D' and not set([obs['exa_space'],obs['gem_space']])&{'bridge','road'}:return reject('시설 확인 필요')
    if active in 'UV'and (obs['exa_car'] or obs['gem_car']):return reject('차량 침수·탑승자 확인 필요')
    if not subset or chosen not in subset:return reject('검증된 대응 없음')
    if j is None:return reject('직접 검토 가능한 공통 지침 없음')
    if b['link']<.50 or b['rank']<.35:return reject('연결 또는 순위 근거 약함')
    if sim[chosen]<=0 or reg[j]<=0:return reject('검색 방향 불일치')
    return info,display(row,rules[j],active)
