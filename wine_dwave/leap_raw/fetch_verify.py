import json, re, csv, dimod
from dwave.cloud.api.resources import Problems
p = Problems.from_config()
J = [json.loads(l) for l in open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'wine_pilot_runs.jsonl'))]
idx = lambda v: int(re.sub(r'\D', '', str(v)))
ok = bad = 0
for r in csv.DictReader(open('wine_problem_ids.tsv'), delimiter='\t'):
    form, f, rep = re.match(r'wine-(\w+)-f(\d)-r(\d)', r['label']).groups()
    a = p.get_problem_answer(r['id'])
    data = a.root.data if hasattr(a, 'root') else a.data
    json.dump(data, open(f"{r['label']}.json", 'w'))
    ss = dimod.SampleSet.from_serializable(data)
    if form == 'cqm' and 'is_feasible' in ss.record.dtype.names:
        ss = ss.filter(lambda row: row.is_feasible)
    sel = sorted(idx(k) for k, v in ss.first.sample.items() if v == 1)
    rec = [j for j in J if j['fold'] == int(f) and j['repeat'] == int(rep) and j['formulation'].startswith(form[:3])]
    m = bool(rec) and sorted(rec[0]['selected']) == sel
    ok += m; bad += (not m)
    if not m: print('MISMATCH', r['label'], sel, rec[0]['selected'] if rec else 'no jsonl rec')
print('match', ok, 'mismatch', bad, '| rows/sampleset plain,cqm:', len(dimod.SampleSet.from_serializable(json.load(open('wine-plain-f0-r0.json')))), len(dimod.SampleSet.from_serializable(json.load(open('wine-cqm-f0-r0.json')))))
