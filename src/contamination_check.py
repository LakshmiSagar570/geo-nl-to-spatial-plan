"""Benchmark-contamination check for geo v3: 5,019 train rows vs 360 test items.
Usage: python3 contamination_check.py train_v3_items.json hard_v3_items.json
Checks: exact NL / plan / SQL duplicates, near-duplicate NL (token Jaccard),
masked-template collisions (entity names + numbers -> placeholders),
schema-id overlap, column-vocabulary overlap, plan-skeleton (ops/columns/limits
identical, entity values and numeric literals masked) overlap.
"""
import json, re, sys
from collections import defaultdict

tr = json.load(open(sys.argv[1])); te = json.load(open(sys.argv[2]))

def norm(s):
    s = s.lower(); s = re.sub(r'[^a-z0-9 ]+', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()

def toks(s): return set(norm(s).split())

def usecols(p, acc=None):
    acc = set() if acc is None else acc
    for c in (p.get('where') or []):
        if 'geo' in c:
            for w in ((c['geo'].get('ref') or {}).get('where') or []): acc.add(w.get('col'))
        else: acc.add(c.get('col'))
    ob = p.get('order_by')
    if ob: acc.add(ob.get('col'))
    acc |= set(p.get('select') or [])
    acc.discard(None)
    return acc

def mask(o):
    if isinstance(o, dict): return {k: mask(v) for k, v in sorted(o.items())}
    if isinstance(o, list): return [mask(v) for v in o]
    if isinstance(o, (int, float)): return '<N>'
    if isinstance(o, str): return '<E>' if re.fullmatch(r'[A-Z]{2,4}-\d+', o) else o
    return o

pkey = lambda p: json.dumps(p, sort_keys=True)
skey = lambda p: json.dumps(mask(p), sort_keys=True)

ents = set()
for x in tr + te:
    for c in (x['plan'].get('where') or []):
        if 'geo' in c:
            for w in ((c['geo'].get('ref') or {}).get('where') or []):
                if isinstance(w.get('val'), str): ents.add(w['val'])
        elif isinstance(c.get('val'), str): ents.add(c['val'])

def tmpl(nl):
    s = nl
    for e in sorted(ents, key=len, reverse=True):
        s = re.sub(r'\b' + re.escape(e) + r'\b', '<E>', s, flags=re.I)
    s = re.sub(r'\d+(\.\d+)?', '<N>', s)
    s = re.sub(r'[^a-z<> ]+', ' ', s.lower())
    return re.sub(r'\s+', ' ', s).strip()

print('rows: train %d test %d' % (len(tr), len(te)))
print('exact NL dups:      ', len({norm(x['nl']) for x in tr} & {norm(x['nl']) for x in te}))
print('exact plan dups:    ', len({pkey(x['plan']) for x in tr} & {pkey(x['plan']) for x in te}))
print('exact SQL dups:     ', len({x['sql'] for x in tr} & {x['sql'] for x in te}))
print('masked-template dups:', len({tmpl(x['nl']) for x in tr} & {tmpl(x['nl']) for x in te}))
print('schema ids: train %d test %d shared %d' % (
    len({x['schema_id'] for x in tr}), len({x['schema_id'] for x in te}),
    len({x['schema_id'] for x in tr} & {x['schema_id'] for x in te})))

trt = [toks(x['nl']) for x in tr]
bests = []
for x in te:
    t = toks(x['nl'])
    bests.append(max((len(t & u) / len(t | u)) if (t | u) else 0 for u in trt))
bests.sort()
print('token Jaccard best-per-test: max %.3f median %.3f, >=0.6: %d' % (
    bests[-1], bests[len(bests) // 2], sum(1 for b in bests if b >= 0.6)))

trk = set(skey(x['plan']) for x in tr)
twin = [x['id'] for x in te if skey(x['plan']) in trk]
print('plan-skeleton twins: %d/%d %s' % (len(twin), len(te), twin[:10]))

trc, tec = set(), set()
for x in tr: trc |= usecols(x['plan'])
for x in te: tec |= usecols(x['plan'])
print('columns: train %d test %d shared %d test-only %s' % (
    len(trc), len(tec), len(trc & tec), sorted(tec - trc)))
