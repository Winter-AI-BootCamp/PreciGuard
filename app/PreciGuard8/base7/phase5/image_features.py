"""KELIP zero-shot visual evidence. No link labels go to this encoder."""
import sys,os,hashlib,json
from pathlib import Path
import numpy as np
import torch,torch.nn.functional as F
from tokenizers import Tokenizer

QUESTIONS={'flooded_tunnel': ['물이 가득 찬 지하차도 입구', 'entrance to a flooded road underpass'], 'tunnel': ['차량 통행 터널 내부와 양쪽 벽', 'inside a road tunnel'], 'dyke': ['하천변 둔치와 산책로가 갈색 물에 잠김', 'flooded riverside path and grass'], 'river': ['다리 아래 강 수면과 하천', 'wide river water flowing under a bridge'], 'ped_path': ['하천 산책로와 자전거 통행로', 'a riverside footpath and bike path'], 'parking': ['주차 구획선과 차량이 세워진 주차장', 'a parking lot with rows of parked vehicles'], 'overpass': ['고가도로 다리 바로 아래 통행로', 'a road below a concrete bridge'], 'bridge': ['하천 옆 난간이 있는 도로와 교량', 'bridge deck with railings by a river'], 'building': ['상가와 건물 사이 도심 도로가 물에 잠김', 'flooded urban street lined by storefronts'], 'gate': ['도로 입구에 설치된 차단봉과 통행금지 표시', 'a closed road with a barrier and signs'], 'cones': ['통제선과 주황색 라바콘이 설치된 길', 'barricade tape and traffic cones'], 'pump': ['배수 작업 중인 소방관과 양수기 호스', 'firefighters and drainage pump hoses'], 'one_arch': ['입구 한 곳만 있는 좁은 굴다리', 'small culvert with one single narrow opening'], 'double_arch': ['양방향 지하차도 입구가 두 곳 나란히 보임', 'two parallel entrances of an underpass'], 'median': ['여러 차선과 중앙분리대가 있는 넓은 진입로', 'wide divided road at a tunnel with median strip'], 'standing': ['도로에 물이 고이고 물에 조명이 비침', 'standing water on the road with reflections'], 'flow': ['도로를 가로질러 흙탕물이 빠르게 밀려옴', 'muddy flood water rushing over the street'], 'dry': ['차선이 보이는 깨끗한 마른 차도', 'dry road and clear lane markings'], 'wet': ['아스팔트가 비에 젖어 반짝임', 'wet asphalt after the rain'], 'submerged': ['차로 전체가 물에 잠겨 차선이 안 보임', 'entire roadway submerged by rising water'], 'floodcar': ['차체와 창문까지 물에 빠진 차', 'a car almost completely submerged in floodwater'], 'stranded': ['물에 잠겨 고립된 승용차 여러 대', 'cars stranded in deep flood water'], 'wheels': ['물에 잠긴 타이어와 자동차 바퀴', 'car tires partially in standing water'], 'driving': ['물을 가르며 달리는 자동차와 흰 물보라', 'a truck driving through water splashing'], 'empty': ['차와 사람이 없이 물에 잠긴 텅 빈 지하차도', 'empty flooded underpass with no vehicles'], 'cars': ['버스와 승용차가 여러 대 보이는 도로', 'multiple cars and buses'], 'traffic': ['차량이 길게 늘어선 도로 정체', 'cars stuck in long queues in a traffic jam'], 'empty_road': ['한적한 텅 빈 도로', 'empty road without traffic'], 'snowroad': ['차선이 눈에 가려진 눈길 도로', 'a snowy road with lanes covered by snow'], 'stripe': ['차선과 횡단보도 하얀 줄무늬', 'white zebra crossing and painted lane markings'], 'slush': ['제설 후 녹은 잔설과 드러난 검은 차로', 'black asphalt exposed after plowing snow'], 'snowing': ['폭설이 내리고 눈발로 멀리 앞이 흐려짐', 'dense snowfall in a blizzard with poor visibility'], 'drifts': ['높이 쌓인 눈더미 사이에 갇힌 주차 차량', 'parked cars buried beneath huge snowdrifts'], 'alley': ['눈 쌓인 좁은 주택가 골목길', 'narrow snowy residential alley'], 'ice': ['얼어붙은 도로와 빙판길', 'icy road and frozen pavement'], 'tracks': ['눈 덮인 도로와 차 바퀴 자국', 'fresh tire tracks on a snow covered street'], 'slope': ['눈 쌓인 오르막 도로와 언덕 경사', 'snowy road on a steep hill'], 'mountain': ['산길이 굽어지는 눈 덮인 고갯길', 'a winding snowy mountain pass covered with trees'], 'city': ['도심과 신호등이 있는 큰 교차로', 'downtown intersection traffic lights and busy street'], 'plow': ['눈을 밀어내는 대형 제설차와 삽날', 'a large snowplow truck clearing the road'], 'equipment': ['제설 장비와 중장비가 눈을 치우는 모습', 'construction machines removing snow'], 'workers': ['사람들이 삽과 빗자루로 눈을 치우고 있음', 'workers shoveling snow off the sidewalk'], 'walk': ['눈 쌓인 인도를 걸어가는 보행자', 'pedestrians walking on a snowy sidewalk'], 'people': ['도로 옆 여러 사람과 우산', 'people and umbrellas in the street'], 'sidewalk': ['보도와 인도 위 눈이 쌓인 보행로', 'sidewalk covered with snow'], 'police': ['경찰관이 운전자와 도로에서 차량 흐름 유도', 'police officer directing traffic'], 'accident': ['미끄러진 차량이 차로를 가로막은 사고 현장', 'a crash on the icy road with a skidding vehicle'], 'push': ['사람들이 미끄러진 차량을 밀고 있음', 'people pushing a car stuck on an icy hill'], 'night': ['어두운 야간 눈길과 가로등 불빛', 'dark snowy street at night lit by streetlights'], 'dusk': ['어두운 새벽과 자동차 전조등이 보임', 'early dawn traffic with headlights'], 'day': ['밝은 낮 하늘과 도로', 'open road in bright daylight'], 'rescue': ['구조대원과 소방차가 출동한 도로', 'emergency vehicles and rescue personnel'], 'panel': ['문자가 가득한 브리핑과 표지판', 'a presentation or a sign full of text'], 'channel': ['배수구와 맨홀의 근접 촬영', 'close up of a storm drain on the road']}
WEIGHT='c6bd3a3144c846cc8b6de68fff164d3762a21d6cc7e554d2d90c9bfc8e9689c1'
TOKEN='154265afc6c1e212d5e26572b0edfbc1c30ca656480352a0d8145e515d8bec13'
VECTORS='9d24a5aae2b9a573c1261060c121b40a9c511e8bf700d6ef3fa784cc0c84c4aa'
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ln(x,pre):return F.layer_norm(x,(x.size(-1),),w[pre+'.weight'],w[pre+'.bias'],1e-5)
def lin(x,pre):return F.linear(x,w[pre+'.weight'],w[pre+'.bias'])
def backbone(x,visual):
    n,l,c=x.shape
    heads=c//64
    for i in range(12):
        pre=('visual.' if visual else '')+'transformer.resblocks.'+str(i)+'.'
        z=ln(x,pre+'ln_1')
        qkv=F.linear(z,w[pre+'attn.in_proj_weight'],w[pre+'attn.in_proj_bias'])
        q,k,v=qkv.reshape(n,l,3,heads,64).permute(2,0,3,1,4).unbind(0)
        attn=F.scaled_dot_product_attention(q,k,v,is_causal=not visual)
        x=x+lin(attn.transpose(1,2).reshape(n,l,c),pre+'attn.out_proj')
        a=lin(ln(x,pre+'ln_2'),pre+'mlp.c_fc')
        x=x+lin(a*torch.sigmoid(1.702*a),pre+'mlp.c_proj')
    return x
def texts(tokens):
    x=F.embedding(tokens,w['token_embedding.weight'])+w['positional_embedding']
    h=ln(backbone(x,False),'ln_final')
    return F.normalize(h[torch.arange(h.size(0)),tokens.argmax(-1)]@w['text_projection'],dim=1)
def init(root):
    global w
    assert sha(root/'tokenizer.json')==TOKEN and sha(root/'pytorch_model.bin')==WEIGHT
    w={k.removeprefix('model.'):v.float()for k,v in torch.load(root/'pytorch_model.bin',map_location='cpu',weights_only=True).items()}
    return Tokenizer.from_file(str(root/'tokenizer.json'))
@torch.inference_mode()
def prompts(root):
    t=init(root);sot,eot,pad=[t.token_to_id(a) for a in ('[SOT]','[EOT]','[PAD]')]
    q=[k for v in QUESTIONS.values()for k in v];ids=[]
    for z in q:
        s=[sot]+t.encode(z.lower()).ids[:75]+[eot]
        assert max(s)==eot
        ids.append(s+[pad]*(77-len(s)))
    vec=torch.cat([texts(torch.tensor(ids[j:j+12],dtype=torch.long)) for j in range(0,len(ids),12)])
    mat=torch.stack([v.mean(0) for v in vec.split([len(x)for x in QUESTIONS.values()])])
    return F.normalize(mat,dim=1).numpy()
@torch.inference_mode()
def image_vec(pictures):
    from PIL import Image
    mean=torch.tensor([.48145466,.4578275,.40821073])[:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711])[:,None,None]
    buf=[]
    for p in pictures:
        a,b=p.size;scale=224/min(a,b);size=(int(a*scale),int(b*scale))
        left,up=(round((n-224)/2)for n in size)
        pic=p.convert('RGB').resize(size,Image.Resampling.BICUBIC).crop((left,up,left+224,up+224))
        buf.append((torch.from_numpy(np.asarray(pic).copy()).permute(2,0,1).float()/255.-mean)/std)
    z=F.conv2d(torch.stack(buf),w['visual.conv1.weight'],stride=32).flatten(2).transpose(1,2)
    h=torch.cat([w['visual.class_embedding'].expand(z.size(0),1,768),z],dim=1)+w['visual.positional_embedding']
    h=backbone(ln(h,'visual.ln_pre'),True)
    return F.normalize(ln(h[:,0],'visual.ln_post')@w['visual.proj'],dim=1).numpy()

