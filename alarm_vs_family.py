"""alarm_vs_family.py: split the errors on attack flows into 'labelled benign' (no alarm) and 'wrong attack family'.

    python alarm_vs_family.py

E10 runs (results_e10_cpu/*.json) store recall and F1, so the counts are exact. The GPU runs
(results_revision/all_runs.csv) store F1 only, so an upper bound on 'labelled benign' is computed.
Writes detection_vs_attribution_cpu.csv, stats_detection_attribution.csv, gre_error_destination.csv
and detection_bound_gpu.csv into results_e10_cpu/.
"""
import ast
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

E10, GPU = 'results_e10_cpu', 'results_revision/all_runs.csv'
SUBS = ('Danmini', 'Ecobee', 'CICIoT2023')
N_ATTACK_CLASSES = {'Danmini': 10, 'Ecobee': 10, 'CICIoT2023': 3}       # 300 test rows per attack class
N_BENIGN = {'Danmini': 6060, 'Ecobee': 1967, 'CICIoT2023': 3000}         # original split
N_BENIGN_ORDERED = {'Danmini': 5657, 'Ecobee': 1836, 'CICIoT2023': 3000}


def attack_as_benign(recall, f1, n_benign):
    precision = f1 * recall / (2 * recall - f1)
    return recall * n_benign * (1 / precision - 1)


def holm(p):
    p = np.asarray(p)
    out, running = np.empty(len(p)), 0
    for i, k in enumerate(np.argsort(p)):
        running = max(running, (len(p) - i) * p[k])
        out[k] = min(1, running)
    return out


rows, gre = [], []
for f in sorted(glob.glob(os.path.join(E10, '*_s*.json'))):
    j = json.load(open(f))
    s = j['subset']
    nb, na = N_BENIGN[s], 300 * N_ATTACK_CLASSES[s]
    for ck in ('test_best', 'test_last'):
        r, f1 = np.array(j[ck]['per_class_recall']), np.array(j[ck]['per_class_f1'])   # class 0 is benign
        miss = attack_as_benign(r[0], f1[0], nb)
        assert abs(miss - round(miss)) < 1e-6
        wrong = 300 * (1 - r[1:]).sum()
        rows.append(dict(subset=s, arm=j['arm'], seed=j['seed'], checkpoint=ck, attack_as_benign=miss, attack_wrong=wrong,
                         n_attack=na, benign_alarm=(1 - r[0]) * nb, n_benign=nb, miss_rate=miss / na, wrong_rate=wrong / na, far=1 - r[0]))
        if s == 'CICIoT2023':
            err = 300 * (1 - r[1:3]).sum()
            udp = attack_as_benign(r[3], f1[3], 300)                       # rows wrongly labelled udpplain
            gre.append(dict(arm=j['arm'], ck=ck, seed=j['seed'], gre_err=err, to_benign_max=miss, to_udp_max=udp,
                            cross_lb=err - min(err, miss + udp), share=(err - min(err, miss + udp)) / err))
m = pd.DataFrame(rows)
m.to_csv(os.path.join(E10, 'detection_vs_attribution_cpu.csv'), index=False)
pd.DataFrame(gre).to_csv(os.path.join(E10, 'gre_error_destination.csv'), index=False)

out = []
for a, b in (('A', 'B'), ('GA', 'Acust'), ('GA', 'A')):
    for metric in ('miss_rate', 'wrong_rate'):
        fam = []
        for s in SUBS:
            for ck in ('test_best', 'test_last'):
                t = m[(m.subset == s) & (m.checkpoint == ck)].pivot(index='seed', columns='arm', values=metric)
                d = (t[a] - t[b]).values
                se = d.std(ddof=1) / np.sqrt(len(d))
                h = stats.t.ppf(.975, len(d) - 1) * se
                fam.append(dict(comp=f'{a}-{b}', metric=metric, subset=s, ck=ck, diff=d.mean(), lo=d.mean() - h, hi=d.mean() + h,
                                p=2 * stats.t.sf(abs(d.mean() / se), len(d) - 1)))
        for x, q in zip(fam, holm([x['p'] for x in fam])):
            x['p_holm'] = q
        out += fam
pd.DataFrame(out).to_csv(os.path.join(E10, 'stats_detection_attribution.csv'), index=False)

rows = []
for _, r in pd.read_csv(GPU).iterrows():
    s = r['subset']
    nb, na = (N_BENIGN_ORDERED if r['experiment'] == 'ord' else N_BENIGN)[s], 300 * N_ATTACK_CLASSES[s]
    for ck in ('best', 'last'):
        pf = r[f'per_class_f1_{ck}']
        if isinstance(pf, str):
            f1 = ast.literal_eval(pf)[0]
            rows.append(dict(name=r['name'], experiment=r['experiment'], subset=s, arm=r['arm'], eps=r['target_eps'], clip=r['clip'],
                             seed=r['seed'], checkpoint=f'test_{ck}', miss_ub=2 * nb * (1 / f1 - 1) / na,
                             wrong_ub=(1 - r[f'test_{ck}_accuracy']) * (nb + na) / na))
g = pd.DataFrame(rows)
g.to_csv(os.path.join(E10, 'detection_bound_gpu.csv'), index=False)
core = g[(g.arm == 'A') & g.experiment.isin(['wrap', 'sweep', 'mq', 'rsplit', 'ord'])]
print(100 * m[m.checkpoint == 'test_best'].groupby(['subset', 'arm'])[['miss_rate', 'wrong_rate', 'far']].mean())
print(f"{core['name'].nunique()} private GPU runs at C=1: bound at most {100 * core.miss_ub.max():.2f}%, errors at least {100 * core.wrong_ub.min():.2f} per 100")
