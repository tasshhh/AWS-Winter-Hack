"""Verify public aggregate tables only. Python 3.9+, standard library."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def check(ok, message):
    if not ok:
        raise ValueError(message)

def near(a, b, label):
    check(math.isclose(float(a), float(b), abs_tol=1e-9, rel_tol=1e-10), label)

def read(name):
    with (ROOT / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def reconcile(rows, total, fields):
    n = int(total['n_samples'])
    check(sum(int(r['n_samples']) for r in rows) == n, 'group size')
    for field in fields:
        near(sum(int(r['n_samples']) * float(r[field]) for r in rows) / n, total[field], field)

for line in (ROOT / 'SHA256SUMS').read_text().splitlines():
    digest, filename = line.split()
    check(hashlib.sha256((ROOT / filename).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest, filename)
p = read('point_metrics.csv')
a = read('uncertainty_intervals.csv')
e = read('uncertainty_exceedance.csv')
b = json.loads((ROOT / 'bootstrap_summary.json').read_text())
t = p[0]
check([int(float(t[k])) for k in ('n_samples','n_journeys','n_trains')] == [1679399,17020,1689], 'population')
for r in p:
    m = float(r['m0_mae_min'])
    gain = m - float(r['h4_mae_min'])
    near(gain, r['abs_gain_min'], 'absolute gain')
    near(100*gain/m, r['pct_gain'], 'relative gain')
for d in ('duration_bucket','prediction_day_ist'):
    reconcile([r for r in p if r['dimension']==d], t,
              [model+'_'+key for model in ('m0','h4') for key in ('mae_min','bias_min','within_15_min')])
for key in ('abs_gain','pct_gain'):
    suffix = '_min' if key=='abs_gain' else ''
    near(b[key+'_point'+suffix], t[key+suffix], key)
    check(0 < b[key+'_ci_low'+suffix] < b[key+'_point'+suffix] < b[key+'_ci_high'+suffix], key)
sizes = {r['slice_key']: r['n_samples'] for r in p if r['dimension']=='duration_bucket'}
sizes['-1'] = t['n_samples']
check(len(sizes)==7 and len(a)==14 and len(e)==84, 'shape')
for r in a+e:
    check(sizes[r['bucket_code']]==r['n_samples'], 'bucket sizes')
for r in a:
    near(sum(float(r[k]) for k in ('empirical_coverage','lower_miss_rate','upper_miss_rate')), 1, 'interval')
scores = {}
obs = {}
for model in ('U0','U1'):
    group = [r for r in a if r['model']==model]
    reconcile([r for r in group if r['scope']=='duration_bucket'], next(r for r in group if r['scope']=='overall'),
              ['empirical_coverage','lower_miss_rate','upper_miss_rate','mean_width_min'])
    for m in (0,15,30,45,60,90):
        rows = [r for r in e if r['model']==model and float(r['margin_min'])==m]
        check({r['bucket_code'] for r in rows}==set(sizes), 'missing bucket')
        top = next(r for r in rows if r['scope']=='overall')
        parts = [r for r in rows if r['scope']=='duration_bucket']
        reconcile(parts, top, ['mean_predicted_prob','observed_freq','brier_score'])
        scores[model,m] = float(top['brier_score'])
        for r in rows:
            q, y = float(r['mean_predicted_prob']), float(r['observed_freq'])
            near(100*(q-y),r['pred_minus_obs_pp'],'gap')
            near(y,obs.setdefault((m,r['bucket_code']),y),'common event rate')
            near(y*int(r['n_samples']), round(y*int(r['n_samples'])), 'event count')
            if model=='U0':
                near(q,0.5*math.erfc(m/(30*math.sqrt(2))),'normal survival')
            if r in parts:
                # Both methods issue one probability per duration bucket and margin.
                near(y*(1-q)**2+(1-y)*q**2,r['brier_score'],'bucket Brier')
check(all(scores['U1',m]<scores['U0',m] for m in (0,15,30,45,60,90)), 'Brier comparison')
print('PASS: hashes, point gains, day and duration totals, interval tails, deadline rates and Brier scores.')
print('Aggregate verification only. No raw predictions, model execution or bootstrap resampling.')
