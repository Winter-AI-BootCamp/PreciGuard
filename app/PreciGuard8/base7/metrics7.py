"""Post-hoc scoring only. All answers are evaluated after ranking and gating."""
from app7 import *
from collections import Counter
from pathlib import Path
startup7()
def table(name):
    with (ROOT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
gold=jl('audit/answers.jsonl')
labels={r['code']:r['ids']for r in jl('audit/independent_rules.jsonl')}
names={r['code']:r['name']for r in rubric}
records=jl('results/release/search.jsonl')
shown=jl('results/release/responses.jsonl')
ref=jl('phase5/input/reference.jsonl')
old=table('results/phase6/predictions.csv')
older=[q for q in table('results/phase5/evaluation.csv')if q['mode']=='auto']
aux=table('results/third.csv')
trial=jl('results/phase7/search.jsonl');both=jl('results/final/search.jsonl');snow_exp=jl('results/production/search.jsonl')
idx=[a['id']for a in gold];assert len(idx)==len(set(idx))==803
for rows in (records,shown,ref,old,older,aux,trial,both,snow_exp):assert idx==[r['id']for r in rows]
assert all(a['base']==b['top1']for a,b in zip(records,old))
status={'HOLD':'보류','REFERENCE':'과거 정부 대책 참고','REVIEW':'법령 검토 참고'}
wx={'rain':'침수','snow':'폭설'}
methods={'5차':[a['top1']for a in older],'6차 기본':[a['top1']for a in old],'6차 별도 AI 보조 실험':[a['third']for a in aux],'7차 A · Gemma 추가':[a['top1']for a in trial],'7차 B · 이중 판독':[a['top1']for a in both],'7차 C · 눈길 판독으로 순위 변경':[a['top1']for a in snow_exp],'7차 배포본':[a['top1']for a in records]}
def multiple(i):return records[i]['top1']in gold[i]['allowed']
def rule(i):return records[i]['rule']in labels[gold[i]['code']]
def pair(i):return multiple(i)and rule(i)
def open7(i):return records[i]['status']!='HOLD'
def pct(a,n):return f'{100*a/n:.1f}%' if n else '해당 없음'
def score(v,allowed=True):return ('적중' if v else '불일치')if allowed else'미채점'
def count(g,fn):return sum(int(fn(i))for i in g)
def report(out):
    out.mkdir(exist_ok=True,parents=True)
    allrows=[];scores=[];groups=[];detail=[];expanded=[];npu=[]
    for w,label in wx.items():
        span=[i for i,a in enumerate(gold)if a['weather']==w]
        linked=[i for i in span if gold[i]['single']];n=len(linked)
        for title,arr in methods.items():
            hit=count(linked,lambda i:arr[i]in gold[i]['allowed'])
            exact=count(linked,lambda i:arr[i]==gold[i]['single'])
            m=count(linked,lambda i:methods['6차 기본'][i]in gold[i]['allowed'])
            scores.append({'방식':title,'재난':label,'검색':len(span),'채점':n,'기존 대표 일치':exact,'단일 비율':pct(exact,n),'복수 적중':hit,'복수 1순위':pct(hit,n),'기본 6차와 차이(%p)':f'{(hit-m)*100/n:+.1f}','80%까지 부족(장)':max(0,(4*n+4)//5-hit)})
        for scope,sub in [('전체',span),('CCTV 표기분',[i for i in span if ref[i]['cctv']]),('기타·미상',[i for i in span if not ref[i]['cctv']])]:
            m=[i for i in sub if gold[i]['single']];ev=[i for i in m if open7(i)]
            displayed=count(sub,open7);bothok=count(ev,pair);caseok=count(ev,multiple);ruleok=count(ev,rule)
            groups.append({'범위':scope,'재난':label,'검색 장수':len(sub),'사례 정답 있음':len(m),'6차 첫 후보 적중':count(m,lambda i:old[i]['top1']in gold[i]['allowed']),'7차 첫 후보 적중':count(m,multiple),'1순위 적중률':pct(count(m,multiple),len(m)),'근거 표시':displayed,'표시 비율':pct(displayed,len(sub)),'보류':len(sub)-displayed,'보류 비율':pct(len(sub)-displayed,len(sub)),'표시 중 미연결':displayed-len(ev),'표시 중 채점':len(ev),'사례 적중':caseok,'표시 중 사례 적중률':pct(caseok,len(ev)),'지침 적중':ruleok,'둘 다 적중':bothok,'표시 중 둘 다 적중률':pct(bothok,len(ev)),'채점 전체 중 둘 다 적중률':pct(bothok,len(m))})
        for k,name in names.items():
            g=[i for i in linked if gold[i]['code']==k]
            if not g:continue
            d=[i for i in g if open7(i)]
            detail.append({'재난':label,'상황':name,'장수':len(g),'6차 적중':count(g,lambda i:old[i]['top1'] in gold[i]['allowed']),'7차 적중':count(g,multiple),'근거 표시':len(d),'보류':len(g)-len(d),'두 근거 일치':count(d,pair),'표시 중 두 근거 일치율':pct(count(d,pair),len(d))})
    for i,(a,p,r)in enumerate(zip(gold,records,shown)):
        q=r['result'];d=open7(i);ev=bool(a['single'])
        assert q['status']==p['status'] and q['requires_human'] is True
        if d:
            c=q['case'];z=q['rule']
            assert list(c)==list(FIELDS) and c==cases[ids.index(p['top1'])] and z==rules[rule_ids.index(p['rule'])]
            assert c['source']==q['answer']['근거'][0]['source'] and z['source']==q['answer']['근거'][1]['source']
            assert q['answer']['과거 대응']==c['response'] and q['answer']['공식 자료 요약']==z['text']
            npu.append(c)
            expanded.append({'사진':a['id'],'재난':wx[a['weather']],'채점':score(pair(i),ev),'구분':status[q['status']],'사례':c['case_id'],'과거 상황':c['situation'],'과거 대응':c['response'],'사례 출처':c['source'],'공식 근거':z['rule_id'],'공식 자료':z['text'],'참고 범위':z['scope'],'공식 출처':z['source']})
        else:assert q['case']is q['rule']is q['answer']is None and q['reason']
        allrows.append({'사진':a['id'],'묶음':a['bundle'],'그룹':a['group'],'분할':a['fold'],'재난':wx[a['weather']],'기존 관계':a['link'],'종류':'CCTV'if ref[i]['cctv']else'기타·미상','평가 장면':names[a['code']],'대표 정답':a['single'],'복수 허용':' / '.join(a['allowed']),'6차 첫 후보':p['base'],'7차 내부 첫 후보':p['top1'],'7차 후보 적중':score(multiple(i),ev),'Gemma':p['gem_tag'],'EXAONE':p['exa_tag'],'눈길 전용':p['snow_tag'],'판독 장면':names[p['scene']],'표시 상태':status[p['status']],'사유':p['reason'],'공개 사례':p['top1']if d else'','공개 지침':p['rule']if d else'','지침 적중':score(rule(i),ev and d),'두 근거 적중':score(pair(i),ev and d),'원사진 출처':ref[i]['source']})
    holdcounts=Counter(t['reason']for t in records if t['status']=='HOLD')
    reasons=[{'보류 사유':k,'침수':sum(q['reason']==k and a['weather']=='rain'for q,a in zip(records,gold)),'폭설':sum(q['reason']==k and a['weather']=='snow'for q,a in zip(records,gold)),'계':n}for k,n in holdcounts.most_common()]
    check=[r for r in expanded if r['채점']!='적중']
    for f,arr in [('01_단계별_1순위.csv',scores),('02_보류와_근거적중.csv',groups),('03_사진별_803장.csv',allrows),('04_표시근거_86장.csv',expanded),('05_유형별_결과.csv',detail),('06_보류_사유.csv',reasons),('07_우선검토_23장.csv',check)]:
        write_rows(out/f,arr)
    assert len(check)==23 and len(expanded)==86 and len(allrows)==803 and sum(holdcounts.values())==717
    print([(r['재난'],r['근거 표시'],r['보류'],r['표시 중 미연결'],r['둘 다 적중'],r['표시 중 둘 다 적중률'])for r in groups if r['범위']=='전체'])
    print('all records verified')
if __name__=='__main__':report(Path(sys.argv[1])if len(sys.argv)>1 else ROOT/'reports')
