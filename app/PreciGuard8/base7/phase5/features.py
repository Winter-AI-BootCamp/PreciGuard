"""관측문·설비 유형·비전 특징. 정답 및 식별자는 이 모듈에서 받지 않는다."""
import os,re,unicodedata
for k in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

TOKENS=[
 r'지하차도|지하도로|지하통로|터널|굴다리|고가.{0,3}아래|교량.{0,3}(?:밑|아래)|교각.{0,3}(?:아래|밑)|다리.{0,3}(?:밑|아래)',
 r'입구|진입|초입|입출구|출입구|출구',r'경사|오르막|내리막|언덕|비탈|고갯|고개|산길|산간|산악|구불|급커브|고지대',
 r'쌍굴|양쪽|양방향|양측|두\s*(?:곳|개|입구|통로|지하)|나란|반대편|중앙\s*분리|여러\s*차로',
 r'지하|낮은|통로|터널|아치|구조물\s*아래|고가',r'산책|보행|보도|인도|자전거|둘레길|탐방|둑길|산책길|보행로|횡단보도',
 r'주차|주정차|주차면|주차선|주차칸|주차구획',r'하천|강변|강물|하상|둔치|고수부지|수변|강둑|제방|물가|수위|하류|상류|수면',
 r'교량|다리|난간|교각|교대|하상|잠수교|세월교|교량진입',r'상가|가게|주택|건물|아파트|주거|마을|민가|시가지|상점|시장',
 r'전광판|표지|신호등|표시판|알림판|안내판|현수막',r'바리케이드|차단|라바콘|안전띠|통제|펜스|봉쇄|금지|통행제한|가로막|막혀',
 r'배수|양수|펌프|호스|맨홀|집수|물빼|빗물받이',r'범람|흘러|흐르|유입|차오르|넘쳐|넘치|쏟아|밀려|퍼져|불어|물살|번지|물길',
 r'고립|갇히|갇힌|고장|멈춰|정지|정차|탈출|구조|위태|추락',r'흙탕물|갈색|황토|토사|탁한',
 r'부분|가장자리|일부|얕|조금|드러|표시가 보|남아|한쪽|편도',r'잠겨|잠기|잠겼|잠김|물에|침수|가라앉|덮|가려',
 r'차량|승용|버스|택시|SUV|트럭|경차|화물차|자동차|소형차|대형차|승합|이륜차|오토바이|차체|차가|차의|차들이|차\s*한|차를|차만',
 r'차체|창문|바퀴|타이어|지붕|와이퍼|보닛|차창|유리창|하단|헤드라이트|후미등|전조등',
 r'차량.{0,9}(?:잠|물|갇|고립)|(?:물|잠).{0,12}(?:승용|차량|차체|버스|차가)|침수차',
 r'진행|주행|지나|달리|운행|움직|통과|이동|주행|통행',r'긴\s*줄|서행|밀집|행렬|혼잡|밀려|정체|꼬리|늘어선|대기|줄지|차들',
 r'충돌|추돌|미끄러|넘어|사고|충격|부딪|부서|체인|빠진|빠져|끼인|비상등|옆으로|견인|후진|가드레일',
 r'사람|인력|주민|대원|행인|보행자|시민|작업자|남성|여성|경찰|소방|운전자|구조대|일행|대피|걷|걸어|우산',
 r'제설|제빙|눈을\s*(?:치|밀|쓸|제거)|눈\s*치|염화|삽|빗자루|살포|장비|굴삭|모래|트랙터|작업|중장비',
 r'제설차|제설\s*차|제설\s*장비|제설\s*트럭|살포차|중장비|장비',r'통행로|보행|보도|인도|산책|횡단|걸어|걷는|인도|걸음',
 r'골목|이면도로|주택가|좁은|소로|골목길|좁아',r'눈길|적설|설원|눈덮|눈이|눈에|눈과|눈발|폭설|눈보라|눈을|눈\s|설경|백색|하얗|흰색 노면',
 r'강설|눈발|눈보라|내리|내려|날리|휘날|쏟아|눈이 오|떨어지|내린|눈송이',r'짙은|흐리|흐릿|앞이|희미|시야|안개|식별|먼\s*쪽|뿌옇|흐려',
 r'빙판|결빙|미끄|얼어|얼음|살얼|블랙아이스',r'자국|잔설|슬러시|녹은|눌린|녹아|진흙|젖은|젖어',
 r'한밤|야간|밤|어두|조명|전조등|불빛|새벽|가로등|헤드라이트|빛을|야경|불이 켜|점등',
 r'대낮|밝은|낮에|하늘|오후|햇빛|아침',r'차선|중앙선|경계선|노면|차로|도로|차도',r'도로\s*전체|전체|사라|구분이|구분하|보이지|않는|가득|완전|깊|광범위|보이질',
 r'보이지 않|않음|미확인|불분명|불확실|어렵|판별|판단|확인되지|없음|없는',r'사면|절개지|낙석|붕괴|유실|파손|토사|쓰러|잔해|복구|흔적|공사|무너|파열|파손']
REGS=[re.compile(r,re.I)for r in TOKENS]
SITES=['하천|산책|강변|강둑|둔치|하상','교량|대교|교각|다리','주차','터널|지하차도|굴다리|지하도','고개|오르막|산간|산악|경사|고갯길|언덕|산지|산길|산로','주택|골목|보도|인도|보행|이면도로','배수구|빗물받이']
def col(rows,spec):
    return np.array([[float(bool(r.search(t)))for r in spec]for t in rows],np.float64)
def cues(ss):
    a=col(ss,REGS)
    # 지하 통로와 차, 눈길의 작업·보행 등 동시 출현
    pairs=[(0,18),(0,3),(0,1),(0,19),(8,5),(8,0),(6,7),(18,19),(18,17),(19,17),(18,14),(24,25),(25,27),(25,26),(27,24),(27,29),(22,23),(34,29),(2,29),(7,13),(2,32),(2,22),(2,30),(34,30),(27,32),(28,6),(2,23),(20,0)]
    return np.column_stack([a]+[a[:,i]*a[:,j]for i,j in pairs])
def fields(obs):
    labels=[]
    for view in ['exa','gem']:
        for name,types in [('scene',['rain','snow','unknown']),('space',['tunnel','bank','bridge','road','walk','slope','building','other'])]:
            for val in types:labels.append([x[view+'_'+name]==val for x in obs])
        for name in ['car','lane']:labels.append([int(x[view+'_'+name])for x in obs])
    return np.asarray(labels,dtype=np.float64).T
def tags(obs):
    return np.array([[r['facility']==v for v in ('지하차도','굴다리','하천·교량','지하차도 인근 배수구')]for r in obs],np.float64)
def norm(x):
    return x/np.maximum(1e-8,np.linalg.norm(x,axis=1,keepdims=True))
def hash_text(strings):
    t=[re.sub(r'\W+','',unicodedata.normalize('NFC',s)) for s in strings]
    return HashingVectorizer(analyzer='char',ngram_range=(2,4),alternate_sign=False,n_features=65536,norm='l2',binary=True).transform(t)
CODES=['rom','bem','cr','cb','kr']
def encode_observations(obs,vectors,aux=None):
    blocks={};sparse={};raw={}
    for voice in ['exa','gem']+(['caption']if aux is not None else []):
        if voice=='caption':
            lines=[a['caption']for a in aux]
        else:
            lines=[x[voice].split('. ',1)[-1]for x in obs]
        blocks[voice]=np.hstack([norm(vectors[k+'_'+voice])for k in CODES])/np.sqrt(len(CODES))
        sparse[voice]=hash_text(lines)
        raw[voice]=lines
    blocks['vision']=norm(vectors['kelip'])
    a=fields(obs);t=tags(obs)
    blocks['sensor']=a[:,:13]
    blocks['body']=a
    blocks['site']=t
    blocks['excue']=cues(raw['exa'])
    blocks['fusion']=cues([a+' / '+b for a,b in zip(raw['exa'],raw['gem'])])
    if aux is not None:
        older=[a['original'] for a in aux]
        blocks['review']=cues(raw['caption'])
        blocks['source']=cues(older)
        blocks['terrain']=col([a['site']or ''for a in aux],[re.compile(s)for s in SITES])
        sparse['source']=hash_text(older)
    return blocks,sparse
def similarities(a,b):
    la,sa=a;lb,sb=b
    out={}
    for k in la:
        out[k]=norm(la[k])@norm(lb[k]).T
    for k in sa:out[k+'_char']=(sa[k]@sb[k].T).toarray()
    return out
