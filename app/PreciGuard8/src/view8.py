"""PreciGuard 8차 · 한 파일로 여는 사진별 근거 검토 화면 (표준 라이브러리)."""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUTPUT = BASE / "00_사진별_근거검토.html"
ARCHIVE = Path("PreciGuard_RAG_사진연결_3차/00_사진과대응.html")


def thumbnails():
    # 작업 폴더 또는 8차 프로젝트 옆에 보관된 3차 원본을 읽는다.
    for path in (BASE.parent.parent / ARCHIVE, Path("outputs") / ARCHIVE, OUTPUT):
        if path.is_file():
            s = path.read_text(encoding="utf-8-sig")
            return json.JSONDecoder().raw_decode(s, s.index('"T":{"AC4465-01"') + 4)[0]
    raise FileNotFoundError(ARCHIVE)


def build(rows, thumbs):
    ids = {r["id"] for r in rows}
    if len(ids) != len(rows) or not rows:
        raise ValueError("사진 ID가 비었거나 중복됨")
    for r in rows:
        missing = [i for i in (r["id"], (r.get("time") or {}).get("prev_id")) if i and i not in thumbs]
        if missing:
            raise ValueError(f"사진 누락 {missing}")
        if r["stage"] not in (1, 2, 3, 4):
            raise ValueError(r["id"])
    embedded = json.dumps({"rows": rows, "T": thumbs}, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).replace("<", "\\u003c")
    return TEMPLATE.replace("__DATA__", embedded)


def main():
    with (BASE / "results/final.jsonl").open(encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    html = build(rows, thumbnails())
    if not OUTPUT.exists():
        with OUTPUT.open("x", encoding="utf-8", newline="\n") as f:
            f.write(html)
    if OUTPUT.read_text(encoding="utf-8") != html:
        raise FileExistsError(f"기존 HTML과 생성 내용이 다릅니다. {OUTPUT}")
    print(OUTPUT.name, len(rows))


TEMPLATE = r'''<!doctype html>
<html lang="ko"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>사진별 근거 검토 · PreciGuard 8차</title>
<style>
*{box-sizing:border-box}
:root{--ink:#132e41;--muted:#52687b;--edge:#d9e3ea;--sea:#096b69;--paper:#f2f6f8}
body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.62 "Pretendard","Malgun Gothic",sans-serif;overflow-wrap:anywhere;word-break:keep-all}
h1,h2,h3,p,figure,dl,dd{margin:0}
h1,h2,h3{line-height:1.35;letter-spacing:-.045em}
h1{font-size:21px}h2{font-size:24px}h3{font-size:17px}
button,input,select{font:inherit;color:inherit;min-width:0;background:white;border:1px solid #cbd8e1;border-radius:8px;padding:8px 11px}
button,select,summary{cursor:pointer}
button:hover:not(:disabled),select:hover{border-color:var(--sea);background:#edf8f7}
button:disabled{opacity:.38;cursor:default}
:focus-visible{outline:3px solid #de9414;outline-offset:2px}
a{color:#056566;text-underline-offset:3px}
small,.sub,dt{font-size:13px;color:var(--muted)}
code,.num{font:600 13px/1.45 Consolas,monospace;letter-spacing:0}
header{background:#102c40;color:white}
.wrap{width:min(1500px,95%);margin:auto}
.row{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header .wrap{padding:16px 0;gap:12px 20px}
.logo{display:flex;gap:10px;align-items:center;font-size:18px;letter-spacing:-.5px}
.logo span{font-size:13px;color:#76e5d6;border:1px solid #467783;padding:2px 7px;border-radius:5px}
header p{font-size:13px;color:#d8e8ed}
.filters{display:grid;grid-template-columns:minmax(200px,1.8fr) repeat(4,minmax(135px,1fr)) auto;align-items:end;gap:12px;padding:16px 0}
label{font-size:13px;color:var(--muted);display:grid;gap:4px;min-width:0}
label>*{width:100%;font-size:14px;color:var(--ink)}
.filters :is(select,input,button){height:42px}
.grid{display:grid;grid-template-columns:clamp(246px,22vw,308px) minmax(0,1fr);gap:18px;align-items:start;padding-bottom:36px}
aside,.sheet{border:1px solid var(--edge);background:white;border-radius:14px;min-width:0}
aside{position:sticky;top:12px;overflow:hidden}
aside>.row{padding:13px 15px;border-bottom:1px solid var(--edge)}
#count{font-variant-numeric:tabular-nums;color:var(--sea);font-weight:700;font-size:14px}
#list{overflow:auto;height:calc(100vh - 250px);min-height:360px;scrollbar-width:thin;overscroll-behavior:contain}
.item{width:100%;padding:12px;display:grid;grid-template-columns:72px minmax(0,1fr);text-align:left;gap:10px;align-items:center;border:0;border-bottom:1px solid #e1eaef;border-radius:0}
.item:focus-visible{outline-offset:-3px}
.item img{width:72px;height:59px;border-radius:6px;object-fit:cover;background:#dce5e9}
.item[aria-current=true]{box-shadow:inset 4px 0 var(--sea);background:#e2f4f0}
.item span{display:block;min-width:0}
.item b{font-size:14px;display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.item small{font-size:12px}
.sheet{padding:20px;display:grid;gap:14px}
.meta{display:flex;align-items:center;flex-wrap:wrap;gap:6px 12px;margin-bottom:5px}
.badge{font-size:13px;font-weight:700;padding:3px 9px;border-radius:5px;color:var(--tc);background:var(--bg)}
.s1{--tc:#04655e;--bg:#d7f5ec}.s2{--tc:#275694;--bg:#e1edff}.s3{--tc:#624490;--bg:#efe8fd}.s4{--tc:#80510c;--bg:#fbefcf}
.item small{color:var(--tc)}
nav{display:flex;align-items:center;gap:6px}
nav button{font-size:14px;padding:7px 11px}
#position{font-size:13px;font-variant-numeric:tabular-nums;color:var(--muted);margin-right:4px}
.pair,.primary,.evidence{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.primary{grid-template-columns:minmax(0,1.05fr) minmax(0,1fr)}
.shot{padding:0;width:100%;display:block;overflow:hidden;border:none;position:relative;cursor:zoom-in;background:#102536}
.shot img{display:block;width:100%;height:clamp(200px,27vh,310px);object-fit:contain}
.shot:hover:not(:disabled){background:#102536}
.shot span{position:absolute;top:10px;left:10px;background:#0d253ee6;font-size:13px;font-weight:700;padding:4px 9px;border-radius:5px;color:white}
#current span{background:#00766de8}
figcaption{margin-top:6px;font-size:13px;color:var(--muted)}
figcaption.row{gap:3px 10px}
.info{padding:15px 17px;background:var(--paper);border-radius:10px;display:grid;gap:9px;align-content:start}
.info dl{display:grid;grid-template-columns:auto minmax(0,1fr);gap:6px 15px;font-size:14px}
dt{font-weight:600;line-height:1.8}
.verification{border-top:1px solid var(--edge);padding-top:9px;font-size:14px}
#note{margin-top:3px}
.ok{color:#056952}.miss{color:#ac431f}.none{color:var(--muted)}
article{border:1px solid var(--edge);border-radius:11px;padding:16px 18px;display:grid;align-content:start;gap:10px}
article .sub{font-weight:700;margin-bottom:2px}
.blank{color:var(--muted);background:#f8fafb}
.source{border-top:1px solid var(--edge);padding-top:10px;font-size:13px;color:var(--muted)}
.source a{font-weight:700}
details{font-size:14px;color:var(--muted)}
summary{font-weight:600}
details p{margin-top:6px}
.empty{text-align:center;padding:52px 12px;color:var(--muted)}
dialog{background:#102536;color:white;border:0;padding:14px;border-radius:14px;width:min(92vw,1100px)}
dialog button{color:var(--ink)}
dialog::backdrop{background:#00101ec9}
#full{display:block;width:100%;height:72vh;object-fit:contain}
@media(max-width:1050px){
.filters{grid-template-columns:repeat(3,minmax(0,1fr))}
.primary,.evidence{grid-template-columns:minmax(0,1fr)}
.sheet{padding:14px}
}
@media(max-width:780px){
.wrap{width:94%}
header .wrap{gap:7px 14px;padding:12px 0}
h1{font-size:18px}h2{font-size:21px}
.filters{grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;padding:10px 0}
.grid{display:block}
aside{position:static;margin-bottom:10px}
aside>.row{padding:7px 12px}
#list{height:auto;min-height:0;display:flex}
.item{min-width:196px;width:196px;padding:8px;grid-template-columns:54px minmax(0,1fr)}
.item img{width:54px;height:52px}
.sheet{padding:12px}
.pair,.primary,.evidence{gap:10px}
.pair .shot img{height:clamp(115px,26vw,210px)}
.pair .shot span{top:4px;left:4px;padding:1px 5px;font-size:12px}
.info,article{padding:12px}
}
</style></head><body>
<header><div class="row wrap">
<div class="logo"><svg viewBox="0 0 32 32" width="30" height="30" fill="none" stroke="#76e5d6" stroke-width="2.4" aria-hidden="true"><path d="M16 2 28 7v9q0 7-12 14Q4 23 4 16V7Z"/><path d="m9 16 4 4 10-10"/></svg><b>PreciGuard</b><span>8차</span></div>
<h1>사진별 근거 검토</h1><p>표시 단계는 제공된 자료의 종류를 뜻합니다. 현장 위험도나 조치 기준과는 별개입니다.</p>
</div></header>
<div class="wrap">
<div class="filters">
<label>검색<input id="q" type="search" placeholder="사진 ID, 장면, 장소, 근거"></label>
<label>표시 단계<select id="stage"><option value="">전체 단계</option><option value="1">1 · 둘 다</option><option value="2">2 · 과거 대응만</option><option value="3">3 · 공식 자료만</option><option value="4">4 · 보류</option></select></label>
<label>자료 분류<select id="weather"><option value="">전체 분류</option><option value="rain">강우·침수</option><option value="snow">강설·적설</option></select></label>
<label>사진 유형<select id="kind"><option value="">모든 사진</option><option value="cctv">CCTV</option><option value="photo">일반 사진</option><option value="prev">이전 사진 있음</option><option value="timestamp">시각 확인</option><option value="sequence">순서만 확인</option></select></label>
<label>표시 근거 검증<select id="grade"><option value="">전체 결과</option><option value="ok">모두 일치</option><option value="miss">불일치 포함</option><option value="none">판정 없음</option></select></label>
<button id="reset">초기화</button>
</div>
<div class="grid">
<aside><div class="row"><b>사진 목록</b><span id="count" role="status"></span></div><div id="list"></div></aside>
<main class="sheet">
<div class="row"><div id="title"></div><nav aria-label="사진 이동"><span id="position"></span><button id="prev">← 이전</button><button id="next">다음 →</button></nav></div>
<div id="content"></div>
<div id="evidence" class="evidence"></div>
<details id="compare"><summary>7차와 8차의 검색 결과 비교</summary><p id="history"></p><p>검색 1위는 후보입니다. 실제 표시된 자료는 위의 근거 카드에서 구분됩니다.</p></details>
<small>사진은 축소본입니다. 원문 링크는 인터넷에 연결된 환경에서 새 창으로 열립니다.</small>
</main></div></div>
<dialog id="zoom"><div class="row"><strong id="zoomTitle"></strong><button id="close">닫기</button></div><img id="full" alt=""></dialog>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const $=id=>document.getElementById(id);
const {rows,T}=JSON.parse($('data').textContent);
const lookup=new Map(rows.map(r=>[r.id,r]));
const names=['','둘 다','과거 대응만','공식 자료만','보류'];
const weather={rain:'강우·침수',snow:'강설·적설'};
const filters=['q','stage','weather','kind','grade'];
const esc=v=>String(v??'').replace(/[&<>"']/g,x=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[x]));
const src=id=>'data:image/jpeg;base64,'+T[id];
const grade=v=>v===true?'ok':v===false?'miss':'none';
const text=(v,all=false)=>'<b class="'+grade(v)+'">'+(v===true?(all?'모두 일치':'일치'):v===false?(all?'불일치 포함':'불일치'):'판정 없음')+'</b>';
function source(s,photo=false){
  if(!s)return '';
  const urls=String(s).match(/https?:\/\/[^\s|<>"']+/gi)||[];
  const anchors=urls.map((u,i)=>'<a href="'+esc(u)+'" rel="noopener noreferrer" target="_blank" title="'+esc(u)+'">'+(photo?'사진 출처':i?'보조 링크':'원문')+' ↗</a>');
  const desc=String(s).split('|').map(t=>urls.reduce((w,u)=>w.replace(u,''),t).trim()).filter(t=>t&&!t.endsWith('보조 링크'));
  return [esc(desc.join(' · ')),...anchors].filter(Boolean).join('　');
}
function frame(id,time,previous=false){
  const label=previous?'이전 사진':'현재 사진';
  const caption=esc(id)+(time?' · '+esc(time):'');
  return '<figure><button class="shot" id="'+(previous?'previous':'current')+'" data-zoom="'+esc(id)+'" aria-label="'+label+' 확대 '+esc(id)+'"><img alt="'+label+' '+esc(id)+'" src="'+src(id)+'"><span>'+label+' ＋</span></button><figcaption class="row"><span>'+caption+'</span>'+source(lookup.get(id)?.photo_source,true)+'</figcaption></figure>';
}
function field(label,value){
  return value?'<div><div class="sub">'+label+'</div><p>'+esc(value)+'</p></div>':'';
}
function card(r,isCase){
  const key=isCase?'case':'rule', title=isCase?'과거 대응':'공식 자료';
  const d=r[key],shown=isCase?[1,2].includes(r.stage):[1,3].includes(r.stage);
  if(!d||!shown)return '<article id="'+key+'" class="blank"><h3>'+title+'</h3><p>'+(r.stage===4?'근거 표시 보류':'이 단계에서 표시되지 않음')+'</p></article>';
  const body=isCase?field('당시 상황',d.situation)+field('기록된 대응',d.response)+
    (d.depth_cm!=null?field('과거 기록의 수심',d.depth_cm+' cm'):''):
    field('자료 요약',d.text)+field('적용 범위와 한계',d.scope);
  return '<article id="'+key+'"><div class="row"><h3>'+title+'</h3><code>'+esc(isCase?d.case_id:d.rule_id)+'</code>'+text(r[key+'_hit'])+'</div>'+body+'<div class="source">'+source(d.source)+'</div></article>';
}
function info(r,t){
  const line=(a,b)=>b==null||b===''?'':'<dt>'+a+'</dt><dd>'+esc(b)+'</dd>';
  const gap=t.mode==='sequence'?'순서만 확인됨 · 정확한 시간 차이 미상':
    t.prev_id&&t.delta_s!=null?String(t.delta_s)+'초':'';
  return '<section class="info"><h3>표시 사유와 사진 정보</h3><dl>'+
    line('표시 사유',r.reason)+line('지점',t.site)+line('사진 간격',gap)+
    line('시점 근거',t.basis)+line('변화',t.change)+'</dl>'+
    '<div class="verification"><div class="row"><b>표시 근거 검증</b><span id="verdict">'+text(r.pair_ok,true)+'</span></div>'+
    '<p id="note">'+esc(r.note||'검증 메모 없음')+'</p></div></section>';
}
function searchable(r){
  const t=r.time||{};
  return [r.id,r.scene,r.reason,r.note,t.site,t.time,t.change,r.case?.case_id,r.case?.situation,
    r.case?.response,r.case?.source,r.rule?.rule_id,r.rule?.text,r.rule?.scope,r.rule?.source].join(' ').toLowerCase();
}
const labels=new Map(rows.map(r=>[r.id,searchable(r)]));
const lazy='IntersectionObserver' in window?new IntersectionObserver(entries=>{
  for(const e of entries)if(e.isIntersecting){
    e.target.src=src(e.target.dataset.thumb);
    lazy.unobserve(e.target);
  }
},{root:$('list'),rootMargin:'300px'}):null;
let active=[],cursor=-1;
function select(index){
  if(index<0||index>=active.length) return;
  const list=$('list'), r=active[index], t=r.time||{};
  if(list.children[cursor])list.children[cursor].removeAttribute('aria-current');
  cursor=index;
  const item=list.children[index];
  item.setAttribute('aria-current','true');
  const a=list.getBoundingClientRect(), b=item.getBoundingClientRect();
  if(b.top<a.top||b.bottom>a.bottom)list.scrollTop+=b.top-a.top-(a.height-b.height)/2;
  if(b.left<a.left||b.right>a.right)list.scrollLeft+=b.left-a.left-(a.width-b.width)/2;
  $('position').textContent=(index+1)+' / '+active.length;
  $('prev').disabled=index===0;
  $('next').disabled=index===active.length-1;
  $('title').innerHTML='<div class="meta"><span class="badge s'+r.stage+'">'+r.stage+' · '+names[r.stage]+'</span>'+
    '<code id="photoId">'+esc(r.id)+'</code><span class="sub">'+esc(weather[r.weather])+' · '+(r.cctv?'CCTV':'일반 사진')+'</span></div><h2>'+esc(r.scene||'장면 미분류')+'</h2>';
  const current=frame(r.id,t.time);
  $('content').innerHTML=t.prev_id?'<div class="pair">'+frame(t.prev_id,t.prev_time,true)+current+'</div><div style="margin-top:12px">'+info(r,t)+'</div>':'<div class="primary">'+current+info(r,t)+'</div>';
  $('evidence').innerHTML=card(r,true)+card(r,false);
  $('history').textContent='7차 검색 1위 '+(r.old_top1||'없음')+' ('+(r.old_hold?'보류':'표시')+') · 8차 검색 1위 '+(r.top1||'없음')+' ('+names[r.stage]+')';
  $('compare').hidden=false;
}
function refresh(prefer){
  const [q,stage,w,k,g]=filters.map(id=>$(id).value.trim().toLowerCase());
  const matchesKind=r=>!k||(k==='prev'?Boolean(r.time?.prev_id):k==='cctv'?r.cctv:k==='photo'?!r.cctv:r.time?.mode===k);
  active=rows.filter(r=>(!q||labels.get(r.id).includes(q))&&(!stage||String(r.stage)===stage)&&
    (!w||w===r.weather)&&matchesKind(r)&&(!g||grade(r.pair_ok)===g));
  $('count').textContent=active.length+' / '+rows.length+'장';
  lazy?.disconnect();
  cursor=-1;
  if(!active.length){
    $('list').innerHTML='';
    $('title').innerHTML='<h2>일치하는 사진이 없습니다</h2>';
    $('content').innerHTML='<p class="empty">검색어와 필터를 초기화하면 전체 사진이 다시 보입니다.</p>';
    $('evidence').innerHTML=$('history').innerHTML=$('position').textContent='';
    $('prev').disabled=$('next').disabled=$('compare').hidden=true;
    return;
  }
  $('list').innerHTML=active.map((r,i)=>'<button type="button" class="item s'+r.stage+'" data-index="'+i+'">'+
    '<img decoding="async" data-thumb="'+esc(r.id)+'" alt=""><span><code>'+esc(r.id)+'</code><b>'+esc(r.scene||'장면 미분류')+
    '</b><small>'+r.stage+' · '+names[r.stage]+(r.time?.prev_id?' · 시점 비교':'')+'</small></span></button>').join('');
  const target=active.findIndex(r=>r.id===prefer||r.id.toLowerCase()===q);
  select(Math.max(target,0));
  for(const img of $('list').querySelectorAll('img')){
    if(lazy)lazy.observe(img); else img.src=src(img.dataset.thumb);
  }
}
function reset(id){
  filters.forEach(f=>$(f).value='');
  $('list').scrollTop=$('list').scrollLeft=0;
  refresh(id);
}
filters.forEach(f=>$(f).addEventListener(f==='q'?'input':'change',()=>refresh()));
$('reset').onclick=()=>reset();
$('list').onclick=e=>{const el=e.target.closest('[data-index]');if(el) select(Number(el.dataset.index))};
$('prev').onclick=()=>select(cursor-1);
$('next').onclick=()=>select(cursor+1);
document.addEventListener('keydown',e=>{
  if($('zoom').open||e.altKey||e.metaKey||e.ctrlKey||e.target.matches('input,select,textarea'))return;
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
    e.preventDefault();
    select(cursor+(e.key==='ArrowLeft'?-1:1));
  }
});
$('content').onclick=e=>{
  const btn=e.target.closest('[data-zoom]');
  if(!btn)return;
  const id=btn.dataset.zoom;
  $('zoomTitle').textContent=id+' · 축소본 확대';
  $('full').src=src(id);$('full').alt=id;
  $('zoom').showModal();
};
$('close').onclick=()=>$('zoom').close();
window.addEventListener('hashchange',()=>reset(location.hash.slice(1)));
refresh(location.hash.slice(1));
</script></body></html>'''


if __name__ == "__main__":
    main()
