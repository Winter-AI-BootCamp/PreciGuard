"""관제사 근거 검토. 추론은 사진 정답·지점·파일명·기존 연결 라벨을 읽지 않는다."""
from pathlib import Path
import sys,math,re,json
ROOT8=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT8/'base7'))
import app7 as pg
NAMES={r['code']:r['name']for r in pg.jl('data/rubric.jsonl')}
CHANGE={'A':'덮인 범위 확대 추정','B':'덮인 범위 비슷함','C':'덮인 범위 감소 추정 · 일부 남음','N':'현재 통행면 덮임 미확인','X':'시야·구도 등으로 비교 불확실','-':'비교할 이전 사진 없음'}
def hold(reason):
    return dict(stage=4,case=None,rule=None,reason=reason,scene='판정 보류',code='Z',note='현장 확인 필요. 안전 또는 통행 가능 판정이 아님.',requires_human=True,conditional=False,urgent=False)
def analyze(x,p,s,t,d):
    w=p['predicted'];g=p['gem_tag'];e=p['exa_tag'];z=p['snow_tag'];base=p['base_scene']
    votes=sum(x[k+'_scene']==w for k in ('gem','exa'))
    if t=='N':return 'Z',False,'이전과 비교한 현재 통행면에 덮임 단서 부족'
    if w=='rain':
        wet=t in 'ABC'
        other=(g in 'RUBHW' or e in 'RUBHW')
        if s in 'NX':
            # No case in a conflicting view. Conditional legal reference needs at least two corroborating observations.
            if not ((wet and votes>=1) or (votes==2 and other)):
                return 'Z',False,'일반 수면·물기와 통행면 침수 구별 불충분'
        elif not (votes or other or wet):
            return 'Z',False,'현재 침수 단서 교차 확인 불가'
        weak=s in 'NX' or votes==0
        if s=='R' or g=='R' or (e=='R' and re.search('구조대|구명|고립된|구조 중',x['exa']+' '+x['gem'])):
            return 'R',weak or s!='R' or not (g=='R' or e=='R'),'인명 위험 단서 · 우선 확인'
        if s=='H':return 'H',weak or 'H' not in (g,e),'생활권 피해 여부 확인'
        if s=='P':return 'P',weak,'통행 공간과 범람 범위 확인'
        if s in 'NX':k=base
        elif s=='U' or (base in ('U','V') and s=='D' and 'U' in (g,e)):
            k='V' if base=='V' or (x['gem_car'] and x['exa_car'])else 'U'
        else:k=s
        if k not in ('U','V','T','D','B','P'):return 'Z',False,'시설 불분명'
        if k=='B' and 'B' not in (base,g,e):weak=True
        return k,weak,'판독 차이 · 위험 조건 충족 여부 확인' if weak else '통행 공간 및 침수 단서 대조'
    if w!='snow' or t!='-':return 'Z',False,'날씨 경로 확인 필요'
    a=[pg.tagmap.get(j,'Z')for j in (g,e,z) if j in 'TEMQPNKD']
    if s=='J' or 'J' in a:return 'J',s!='J' or 'J' not in a,'사고 단서 · 우선 확인'
    if s=='X' and not (votes==2 and len(a)>=2):return 'Z',False,'적설·결빙 단서 부족'
    if not votes and len(a)<1 and d=='XX':return 'Z',False,'두 번째 눈길 근거 없음'
    weak=s=='X' or (votes==0 and d=='XX')
    k=s if s!='X' else base
    if k in ('S','W'):
        if d[1]=='I' or a.count('I')>=2:k='I'
        elif d[0]=='F' or a.count('F')>=2:k='F'
        elif d[0]=='A' or a.count('A')>=2:k='A'
        elif d[1]=='Q' or a.count('C')>=2:k='C'
        elif d[0]=='L' or a.count('L')>=2:k='L'
        elif d[1]=='K' or a.count('W')>=2:k='W'
    if k not in pg.SNOWC:return 'Z',False,'적설 위치 불명'
    return k,weak,'눈길 상세 판독 및 통행 공간 대조'
def verified_case(top,c,k,w,weak):
    if weak or top not in pg.ids:return None
    j=pg.ids.index(top);v=pg.cases[j]
    if not (math.isfinite(c[j]) and c[j]>0 and tuple(v)==pg.FIELDS and v['precip_type']==w and
            pg.source_ok(v) and v['situation'].strip() and v['response'].strip() and k in pg.review[j]['codes']
            and k in pg.profiles[j]['related_scenes']):return None
    return dict(v)
def verified_rule(r,k,w,x):
    choices=[]
    for j,v in enumerate(pg.rules):
        rid=v['rule_id']
        if not(math.isfinite(r[j]) and r[j]>0 and v['text'] and v['scope'] and pg.source_ok(v)):continue
        eligible=pg.eligible(v,k,w,x)
        if rid=='홍수_071' and k=='R' and w=='rain':
            eligible=(pg.rulemap[j]['role']=='context' and k in pg.rulemap[j]['codes'] and pg.source_ok(v,True))
        if eligible:choices.append((float(r[j]),j))
    return dict(pg.rules[max(choices)[1]]) if choices else None
def decide(x,prior,top,C,R,single_tag,pair_tag='-',detail_tag='XX'):
    w=prior['predicted']
    if len(single_tag)!=1 or single_tag not in ('RHUBPDNX' if w=='rain' else 'XJCILAFWS') or pair_tag not in CHANGE or len(detail_tag)!=2:
        return hold('판독 형식 확인 필요')
    k,weak,why=analyze(x,prior,single_tag,pair_tag,detail_tag)
    if k=='Z':return hold(why)
    c=verified_case(top,C,k,w,weak)
    r=verified_rule(R,k,w,x)
    stage=(1 if r else 2) if c else (3 if r else 4)
    urgent=k in ('R','J') or (w=='rain' and (prior['exa_tag']=='R' or single_tag=='R')) or pair_tag=='A'
    note=[]
    if urgent:note.append('위험 단서 우선 확인. 구조·고립 및 피해 규모 미확정.')
    if weak:note.append('단서가 엇갈려 상황은 미확정. 적용 조건만 참고.')
    if c:note.append(pg.profiles[pg.ids.index(top)]['source_category']+' 기록. 현재 사건과 동일하다고 볼 수 없음.')
    if r:
        if r['rule_id'] in pg.index_policy:note.append(pg.index_policy[r['rule_id']]['scope'])
        elif k=='R':note.append('응급조치 주체를 확인하기 위한 참고 조문. 구조 절차는 제공하지 않음.')
        else:note.append('권한·시설별 요건은 담당 기관이 확인.')
    if stage==4:note.append('제공할 근거가 충분하지 않음. 안전 판정 아님.')
    note.append('자동 발령 없음.')
    return dict(stage=stage,case=c,rule=r,reason=why+' · '+['','두 근거 확인','사례만 적합','공식 자료만 적합','근거 보류'][stage],
                scene=NAMES[k]+(' 가능성' if weak else ' 추정'),code=k,conditional=bool(weak),urgent=urgent,
                note=' '.join(note),requires_human=True)
