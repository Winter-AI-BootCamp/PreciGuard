from metrics7 import *
from html import escape
ink='#142e47';hint='#485f76';accent='#007568';base='#667e9e';aux='#7352b2';light='#edf3f7';white='#ffffff';rust='#ab491c';blue='#126491'
def box(x,y,w,h,c,r=0):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
def text(x,y,s,sz=21,c=ink,wt=500,anc='start'):
    out.append(f'<text x="{x}" y="{y}" fill="{c}" font-family="Malgun Gothic, Apple SD Gothic Neo, sans-serif" font-size="{sz}" font-weight="{wt}" text-anchor="{anc}">{escape(str(s))}</text>')
def begin(title,note,num):
    out[:]=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1000" viewBox="0 0 1600 1000" role="img"><title>{title}</title><desc>{note}</desc>']
    box(0,0,1600,1000,light);box(0,0,1600,160,ink)
    text(54,40,'PRECIGUARD    /    RAG    +    TOP 1',20,'#8adbd0',700)
    text(1546,40,num+'   /   02',21,'#c0d9eb',700,'end')
    text(52,94,title,40,white,700)
    text(55,135,note,21,'#c8d9e9',500)
def save(outdir,filename):
    s=''.join(out)+'</svg>'
    with (outdir/filename).open('x',encoding='utf8')as h:h.write(s)
    import xml.etree.ElementTree as et
    assert et.parse(outdir/filename).getroot().tag.endswith('svg')
def main(outdir):
    outdir.mkdir(exist_ok=True,parents=True)
    begin('관리자 대응 검색  |  6차와 7차의 첫 번째 후보 비교','사진 803장 검색   ·   기존 연결 461장 채점   ·   동일한 복수 정답표와 5개 그룹 분할 적용   ·   보류해도 분모 유지','01')
    for x,w in [(45,'rain'),(810,'snow')]:
        g=[i for i,a in enumerate(gold)if a['weather']==w and a['single']]
        n=len(g);box(x,186,745,545,white,18);text(x+28,243,wx[w],35,ink,700);text(x+125,242,str(n)+'장',24,hint)
        box(x+422,206,298,48,'#e3f5ef' if w=='rain'else'#fff0e1',11)
        text(x+571,238,'목표 80% 달성' if w=='rain'else'목표까지 8장 부족',21,accent if w=='rain'else rust,700,'middle')
        text(x+28,298,'비교 방식',18,hint,700);text(x+503,298,'80%',18,rust,700,'middle');text(x+706,298,'적중률',18,hint,700,'end')
        for h,(m,label,col) in enumerate(zip(methods,['5차','6차 기본','6차 별도 판독','7차 A','7차 B','7차 C','7차 최종'],[base,blue,aux,base,base,base,accent])):
            y=326+h*56
            hit=sum(methods[m][i]in gold[i]['allowed']for i in g)
            text(x+28,y+20,label,20,col if h in (2,6)else ink,700 if h!=4 else 500)
            box(x+180,y,404,24,light,5);box(x+180,y,404*hit/n,24,col,5)
            text(x+705,y+22,pct(hit,n),25,col if h in (2,6) else ink,700,'end')
            if h in (2,5):box(x+25,y+39,694,1,'#d9e3ee')
        out.append(f'<path d="M {x+503} 309 v 396" stroke="#b05e33" stroke-width="2.5" stroke-dasharray="6 5"/>')
    box(45,752,1510,215,white,16)
    for j,(title,summary)in enumerate([('6차 기본 → 7차 최종','침수 301/327장, 폭설 100/134장으로 동일합니다. 폭설 6장이 새로 맞고 6장이 틀렸습니다.'),
        ('6차 별도 판독','81.3%는 당시 별도 AI를 동원한 보조 실험입니다. 퓨리오사 자동 경로에서는 이 수치가 재현되지 않았습니다.'),
        ('7차 비교 방식','A는 Gemma 4, B는 EXAONE 4.5도 함께 썼습니다. C는 눈길 재판독이 순위까지 바꾸게 했습니다.'),
        ('최종 선택','침수는 6차 후보를 유지했습니다. 폭설은 이중 판독으로 순위를 정하고 눈길 재판독은 근거 검증에 썼습니다.')]):
        text(75,797+46*j,title,20,ink,700);text(348,797+46*j,summary,19,hint)
    save(outdir,'00_6차와7차_검색비교.svg')
    begin('7차 근거 검증  |  어떤 사진에 근거를 표시했나','담당자 검토용 자료만 표시   ·   실제 통제 필요성은 미평가   ·   출처가 약한 경우와 고위험 단서는 직접 확인 대상으로 분류','02')
    for x,n,title,col in [(45,803,'전체 사진',ink),(430,86,'근거 표시  ·  10.7%',accent),(815,717,'답변 보류  ·  89.3%',rust),(1200,23,'표시 후 우선 검토',aux)]:
        box(x,183,355,125,white,16);text(x+24,226,title,21,hint,600);text(x+24,282,str(n)+'장',40,col,700)
    for x,w in [(45,'rain'),(810,'snow')]:
        allw=[i for i,a in enumerate(gold) if a['weather']==w];n=len(allw)
        marked=[i for i in allw if open7(i)]
        g=[i for i in marked if gold[i]['single']];k=len(g);m=len(marked)
        box(x,329,745,461,white,16)
        text(x+26,380,wx[w]+'  ·  '+str(n)+'장',28,ink,700)
        text(x+715,378,('법령 검토 자료'if w=='rain'else'과거 정부 대책 참고'),19,hint,700,'end')
        box(x+28,406,688,30,'#f6dac9',6);box(x+28,406,688*m/n,30,accent,5)
        text(x+28,474,f'표시 {m}장  ·  '+pct(m,n),21,accent,700)
        text(x+715,474,f'보류 {n-m}장  ·  '+pct(n-m,n),21,rust,700,'end')
        box(x+26,500,688,2,light)
        text(x+28,542,f'표시한 {m}장 중 {k}장 채점  ·  미연결 {m-k}장 제외',22,ink,700)
        for j,(label,func,c)in enumerate([('사례 일치',multiple,blue),('사례와 지침 일치',pair,accent)]):
            h=count(g,func);y=576+65*j
            text(x+26,y+22,label,19,ink,700);box(x+204,y,301,26,light,6);box(x+204,y,301*h/k,26,c,5)
            text(x+615,y+23,pct(h,k),23,c,700,'end');text(x+716,y+23,f'{h}/{k}',19,hint,600,'end')
        box(x+26,707,692,57,light,10)
        allscore=[i for i in allw if gold[i]['single']]
        text(x+45,743,f'채점 가능 전체 중 두 근거를 맞혀 표시한 비율     {h}/{len(allscore)}장  ·  {pct(h,len(allscore))}',19,ink,700)
    box(45,812,1510,150,ink,17)
    text(75,857,'우선 검토 23장',21,'#87dbd0',700)
    text(304,857,'사례·지침 중 하나 이상이 맞지 않은 폭설 14장과 기존에 연결된 정답이 없는 9장입니다.',21,white)
    text(75,911,'해석 주의',21,'#87dbd0',700)
    text(304,911,'침수 100%는 표시하고 채점한 26장만의 결과입니다. 현장 판단은 보류했고 실제 지시를 자동 생성하지 않았습니다.',20,white)
    save(outdir,'00_7차_보류와근거.svg')
out=[]
if __name__=='__main__':main(Path(sys.argv[1])if len(sys.argv)>1 else ROOT)
