from metrics7 import *
import tempfile
import subprocess
from unittest.mock import patch
import service7
def test():
    good=next(o['result']for o in shown if o['result']['status']=='REVIEW')
    r=good['rule'];c=good['case']
    k=next(v['code']for v in rubric if v['name']==good['answer']['장면 분류'])
    dummy={'exa':'','gem':''}
    attempts=[present(None,r,k,dummy),present(c,None,k,dummy),present(dict(c,source=''),r,k,dummy),present({**c,'depth_cm':10},r,k,dummy),present(dict(c,model='x'),r,k,dummy),present(c,dict(r,source='https://bad.invalid/'),k,dummy),present(c,dict(r,text='바뀐 본문'),k,dummy),present(c,r,'I',dummy),present(c,rules[rule_ids.index('홍수_041')],k,dummy)]
    for a in attempts:assert a['status']=='HOLD'and a['case'] is a['rule']is a['answer']is None
    with patch('vision7.build_opener',side_effect=AssertionError('endpoint must not be called')):
        try:vision7.api('','/chat/completions',dict(model='not-allowed'))
        except ValueError:pass
        else:raise AssertionError()
    with patch('vision7.api',return_value={'model':'not-allowed'}):
        try:vision7.ask('',b'0')
        except RuntimeError:pass
        else:raise AssertionError()
    for filename in ('vision_tags','safety_tags','snow_tags'):
        tags=jl('data/'+filename+'.jsonl')
        assert all(r['model'] in (MODEL,EXA) for r in tags if r['tag']!='-')
    assert all(q['case'] is None or list(q['case'])==list(FIELDS) for q in [s['result'] for s in shown])
    assert all(a['response'] and a['source'] and a['depth_cm']is None for a in cases)
    assert all(s['result']['status']=='HOLD'for g,s in zip(gold,shown) if g['single'] and g['code']in 'RHJ')
    assert sum(s['result']['status']=='HOLD'for s in shown)==717
    print('OK: failure handling, allowlist, 803 envelopes, 59 original cases')
    target=Path(sys.argv[1]).resolve()
    target.mkdir(exist_ok=False)
    subprocess.run([sys.executable,'-B',str(ROOT/'test_release.py'),str(target/'output')],cwd=ROOT,check=True)
    for name in ('search.jsonl','responses.jsonl'):assert (target/'output'/name).read_bytes()==(ROOT/'results/release'/name).read_bytes()
    report(target/'tables')
    for f in (target/'tables').glob('*.csv'):assert (ROOT/'reports'/f.name).read_bytes()==f.read_bytes()
    print('PASS: stored vectors reproduced output and tables')
if __name__=='__main__':test()
