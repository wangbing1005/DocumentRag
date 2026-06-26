# -*- coding: utf-8 -*-
"""四意图端到端回归:每个查询跑完整 /search/drift,汇总链路指标与异常。"""
import sys, io, json, time, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from fastapi.testclient import TestClient
from app import create_app
from app.config import load_config

app = create_app(load_config())
client = TestClient(app)
KEY = load_config().api.api_key

CASES = [
    ('simple  ', '帮我查一下扈万泰的信息'),
    ('serial  ', '先查扈万泰的任职文件,再查签发这些文件的单位'),
    ('parallel', '查询扈万泰和蔡刚的任免信息'),
    ('multi   ', '统计四川省各部门2026年的任免人数'),
]

results = []
for tag, q in CASES:
    t0 = time.time()
    trace = None; intent = None; batches = []; error = None
    try:
        with client.stream('POST', '/api/search/drift', json={'query': q},
                           headers={'Authorization': 'Bearer ' + KEY}) as r:
            status = r.status_code
            for line in r.iter_lines():
                if not line:
                    continue
                s = line[6:] if line.startswith('data: ') else line
                if s == '[DONE]':
                    break
                try:
                    d = json.loads(s)
                except Exception:
                    continue
                tp = d.get('type')
                if tp == 'trace':
                    trace = d['trace_id']
                elif tp == 'intent':
                    intent = d['intent']
                elif tp == 'drift_batch':
                    batches.append((d['dimension_name'], d['document_count'], len(d.get('citations', []))))
                elif tp == 'error':
                    error = d['error'][:150]
    except Exception as e:
        error = 'EXC: ' + str(e)[:150]
    dt = time.time() - t0
    results.append((tag, q, trace, intent, batches, error, dt))
    print('\n===== [%s] %s =====' % (tag.strip(), q))
    print('  trace_id=%s intent=%s 耗时=%.1fs' % (trace, intent, dt))
    print('  维度batch数=%d (%s)' % (len(batches), '多维度' if len(batches) > 1 else '单维度'))
    for i, (name, cnt, cit) in enumerate(batches, 1):
        print('    batch#%d 维度=%s 档案=%d citations=%d' % (i, name, cnt, cit))
    if error:
        print('  !!! ERROR:', error)

print('\n\n############ 汇总 ############')
for tag, q, trace, intent, batches, error, dt in results:
    flag = 'ERROR' if error else 'OK'
    print('[%s] %s intent=%s batch=%d %.0fs %s' % (
        flag, tag, intent, len(batches), dt, trace))
print('DONE_ALL')
