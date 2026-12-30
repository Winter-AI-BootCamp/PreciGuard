"""5개 임베딩의 관측문 두 개 평균 코사인 1순위. 8차 최종 순위와 구분한다."""
from test8 import F,jl,tab,np
def run():
    names={'rom':'jhgan/ko-sroberta-multitask','bem':'jhgan/ko-sbert-multitask','cb':'BM-K/KoSimCSE-bert-multitask','cr':'BM-K/KoSimCSE-roberta-multitask','kr':'snunlp/KR-SBERT-V40K-klueNLI-augSTS'}
    cases=jl('base7/data/cases.jsonl');syn=jl('base7/results/release/search.jsonl')
    records=[['임베딩 모델','예측 날씨 필터','평가 날씨','평가 사진','1순위 적중','복수 기준 적중률']]
    with np.load(F/'results/rescored8.npz')as score:
        for code,name in names.items():
            sims=(score[code+'_exa']+score[code+'_gem'])/2
            for filt in (False,True):
                test=sims.copy()
                if filt:
                    ok=np.array([[a['precip_type']==p['predicted']for a in cases] for p in syn])
                    test[~ok]=-np.inf
                picks=[cases[i]['case_id'] for i in test.argmax(axis=1)]
                assert len(picks)==803
                gold=jl('base7/audit/answers.jsonl')
                for w in ['rain','snow']:
                    hits=[top in g['allowed'] for g,top in zip(gold,picks,strict=True) if g['allowed']and g['weather']==w]
                    records.append([name,'사용' if filt else '미사용',w,len(hits),sum(hits),f'{sum(hits)/len(hits):.2%}'])
    tab(F/'reports/06_임베딩_단독비교.csv',records)
    for r in records[1:]:
        if r[1]=='사용':print(r)
if __name__=='__main__':run()
