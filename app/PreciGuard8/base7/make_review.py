from metrics7 import *
import base64
oldpage=Path(sys.argv[1]).read_text(encoding='utf8')
pos=oldpage.index('"T":{"AC4465-01"')+4
thumbs=json.JSONDecoder().raw_decode(oldpage,pos)[0]
assert set(thumbs)==set(idx)
review=table('reports/03_사진별_803장.csv')
notes=table('03_사진별_정답기준_803.csv')
obs=jl('phase5/input/observations.jsonl')
blob=dict(T=thumbs,rows=[])
for i,p in enumerate(review):
    assert p['사진']==notes[i]['사진 ID']==idx[i]
    blob['rows'].append(dict(id=idx[i],w=p['재난'],cam=p['종류'],link=p['기존 관계'],photo=p['원사진 출처'],caption=notes[i]['관측문'],ref=p['평가 장면'],scene=p['판독 장면'],x=obs[i]['exa'],g=obs[i]['gem'],match=p['두 근거 적중'],label=p['표시 상태'],old=p['6차 첫 후보'],next=p['7차 내부 첫 후보'],caseScore=p['7차 후보 적중'],allow=p['복수 허용'],result=shown[i]['result']))
s=(ROOT/'tools/review_template.html').read_text('utf8')
for k,f in enumerate(('00_6차와7차_검색비교.png','00_7차_보류와근거.png'),1):
    s=s.replace(f'__CH{k}__',base64.b64encode((ROOT/f).read_bytes()).decode())
s=s.replace('__JSON__',json.dumps(blob,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c'))
f=ROOT/'00_사진별_검토.html'
with f.open('x',encoding='utf8',newline='')as h:h.write(s)
assert f.read_text('utf8')==s
print('review',len(blob['rows']),f.stat().st_size)
