from pathlib import Path
import json
def read(name):
    return [json.loads(s) for s in Path(__file__).with_name(name+'.jsonl').read_text('utf-8-sig').splitlines()]
cases={v['case_id']:v for v in read('cases')}
rules={v['rule_id']:v for v in read('rules')}
def pack(case_id=None,rule_id=None):
    # Pass only the ids approved by the retrieval layer. No new instructions.
    return {'case':cases[case_id] if case_id else None,'rule':rules[rule_id] if rule_id else None}
if __name__=='__main__':
    assert len(cases)==59 and len(rules)==92
    assert all(set(v)==set('case_id situation precip_type depth_cm response source'.split()) for v in cases.values())
    assert {v['key'] for v in read('index')}==set(cases)|set(rules)
    print('OK 59 cases / 92 rules / 151 index rows')
    print(json.dumps(pack('CASE-001'),ensure_ascii=False))
