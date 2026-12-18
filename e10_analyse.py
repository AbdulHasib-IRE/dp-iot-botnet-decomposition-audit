"""analyse.py - statistics for the CPU revision runs (reproduction check, Global-Adapt vs DP clipping, attacker view)."""
import json, glob, os
import numpy as np, pandas as pd
from scipy import stats

R = os.environ.get('E10_OUT', 'results_e10_cpu')
OLD = 'results_revision'
SEEDS = [7, 42, 99, 123, 2026]
SUBS = ['Danmini', 'Ecobee', 'CICIoT2023']
CLS11 = ['benign', 'gafgyt_combo', 'gafgyt_junk', 'gafgyt_scan', 'gafgyt_tcp', 'gafgyt_udp',
         'mirai_ack', 'mirai_scan', 'mirai_syn', 'mirai_udp', 'mirai_udpplain']
CLS4 = ['benign', 'mirai_greeth', 'mirai_greip', 'mirai_udpplain']


def load(sub, arm, seed):
    p = f'{R}/{sub}_{arm}_s{seed}.json'
    return json.load(open(p)) if os.path.exists(p) else None


def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); order = np.argsort(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj


def paired(a, b):
    d = np.asarray(a) - np.asarray(b); n = len(d); m = d.mean(); sd = d.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    p = stats.ttest_rel(a, b).pvalue if sd > 0 else (1.0 if m == 0 else 0.0)
    return m, m - half, m + half, p, (m / sd if sd > 0 else np.nan), int((d > 0).sum())


rows = []
for sub in SUBS:
    for arm in ['B', 'A', 'Acust', 'GA']:
        for s in SEEDS:
            r = load(sub, arm, s)
            if r is None:
                continue
            for ck in ('test_best', 'test_last'):
                rows.append({'subset': sub, 'arm': arm, 'seed': s, 'checkpoint': ck, 'macro_f1': r[ck]['macro_f1'],
                             'sigma': r.get('noise_multiplier'), 'eps': r.get('eps_spent'),
                             'clip_fraction': r.get('clip_fraction'),
                             **{f'rec_{i}': v for i, v in enumerate(r[ck]['per_class_recall'])},
                             **{f'f1_{i}': v for i, v in enumerate(r[ck]['per_class_f1'])}})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(R, 'cpu_runs.csv'), index=False)
print('runs per subset/arm:\n', df[df.checkpoint == 'test_best'].groupby(['subset', 'arm']).size().unstack())

# 1. reproduction vs stored T4 runs
print('\n=== 1. Reproduction against stored T4 runs (same seed) ===')
rep = []
for sub in SUBS:
    for arm in ['B', 'A']:
        for s in SEEDS:
            new = load(sub, arm, s); op = f'{OLD}/wrap_{sub}_{arm}_s{s}.json'
            if new is None or not os.path.exists(op):
                continue
            old = json.load(open(op))
            for ck in ('test_best', 'test_last'):
                rep.append({'subset': sub, 'arm': arm, 'seed': s, 'ck': ck, 'old': old[ck]['macro_f1'],
                            'new': new[ck]['macro_f1'], 'sigma_old': old.get('noise_multiplier'),
                            'sigma_new': new.get('noise_multiplier')})
rep = pd.DataFrame(rep); rep['diff'] = rep.new - rep.old
print(rep.groupby(['subset', 'arm', 'ck'])[['old', 'new', 'diff']].mean().round(4))
print('max |diff|:', round(rep['diff'].abs().max(), 4), ' sigma identical:',
      bool((rep.dropna(subset=['sigma_old']).eval('abs(sigma_old-sigma_new)<1e-9')).all()))
rep.to_csv(os.path.join(R, 'reproduction_check.csv'), index=False)

# 2. main comparisons, Holm within family (3 subsets x 2 checkpoints)
print('\n=== 2. Paired comparisons over 5 seeds (macro-F1), Holm over 6 tests per family ===')
fam_out = []
for fam, (x, y) in {'GA_vs_Acust': ('GA', 'Acust'), 'GA_vs_A': ('GA', 'A'), 'Acust_vs_A': ('Acust', 'A'),
                    'B_vs_A': ('B', 'A'), 'B_vs_GA': ('B', 'GA')}.items():
    res = []
    for sub in SUBS:
        for ck in ('test_best', 'test_last'):
            a = df[(df.subset == sub) & (df.arm == x) & (df.checkpoint == ck)].set_index('seed').macro_f1
            b = df[(df.subset == sub) & (df.arm == y) & (df.checkpoint == ck)].set_index('seed').macro_f1
            common = sorted(set(a.index) & set(b.index))
            if len(common) < 2:
                continue
            m, lo, hi, p, dz, npos = paired(a[common].values, b[common].values)
            res.append({'family': fam, 'subset': sub, 'checkpoint': ck, 'n': len(common), 'mean_x': a[common].mean(),
                        'mean_y': b[common].mean(), 'diff': m, 'ci_lo': lo, 'ci_hi': hi, 'p': p, 'dz': dz,
                        'n_pos': npos})
    if res:
        adj = holm([r['p'] for r in res])
        for r, h in zip(res, adj):
            r['p_holm'] = h
        fam_out += res
out = pd.DataFrame(fam_out)
pd.set_option('display.width', 200)
print(out.round(4).to_string(index=False))
out.to_csv(os.path.join(R, 'stats_cpu.csv'), index=False)

# equivalence (TOST, margin 0.01) for Acust vs A, the own-loop check
print('\n=== TOST (margin 0.01) Acust vs A ===')
for sub in SUBS:
    for ck in ('test_best', 'test_last'):
        a = df[(df.subset == sub) & (df.arm == 'Acust') & (df.checkpoint == ck)].set_index('seed').macro_f1
        b = df[(df.subset == sub) & (df.arm == 'A') & (df.checkpoint == ck)].set_index('seed').macro_f1
        c = sorted(set(a.index) & set(b.index))
        if len(c) < 2:
            continue
        d = a[c].values - b[c].values; n = len(d); se = d.std(ddof=1) / np.sqrt(n)
        p1 = 1 - stats.t.cdf((d.mean() + 0.01) / se, n - 1); p2 = stats.t.cdf((d.mean() - 0.01) / se, n - 1)
        print(f'{sub:10s} {ck:10s} diff={d.mean():+.4f}  TOST p={max(p1, p2):.3f}')

# 3. attacker view: recall per attack class (best-val checkpoint), mean over seeds
print('\n=== 3. Per-class recall (best-validation checkpoint, mean over seeds) ===')
att = []
for sub in SUBS:
    names = CLS4 if sub == 'CICIoT2023' else CLS11
    for arm in ['B', 'A', 'Acust', 'GA']:
        d = df[(df.subset == sub) & (df.arm == arm) & (df.checkpoint == 'test_best')]
        if d.empty:
            continue
        for i, nm in enumerate(names):
            att.append({'subset': sub, 'class': nm, 'arm': arm, 'recall': d[f'rec_{i}'].mean(),
                        'recall_min': d[f'rec_{i}'].min(), 'f1': d[f'f1_{i}'].mean()})
att = pd.DataFrame(att)
piv = att.pivot_table(index=['subset', 'class'], columns='arm', values='recall').round(3)
print(piv.to_string())
att.to_csv(os.path.join(R, 'per_class_cpu.csv'), index=False)

# 4. files behind the remaining numbers of the E10 text: TOST, reproduction summary, collapse counts, GA diagnostics
rows = []
for sub in SUBS:
    for ck in ('test_best', 'test_last'):
        a = df[(df.subset == sub) & (df.arm == 'Acust') & (df.checkpoint == ck)].set_index('seed').macro_f1
        b = df[(df.subset == sub) & (df.arm == 'A') & (df.checkpoint == ck)].set_index('seed').macro_f1
        c = sorted(set(a.index) & set(b.index)); d = a[c].values - b[c].values; n = len(d); se = d.std(ddof=1) / np.sqrt(n)
        p1 = 1 - stats.t.cdf((d.mean() + 0.01) / se, n - 1); p2 = stats.t.cdf((d.mean() - 0.01) / se, n - 1)
        rows.append(dict(subset=sub, checkpoint=ck, diff=d.mean(), tost_p=max(p1, p2)))
pd.DataFrame(rows).to_csv(os.path.join(R, 'tost_cpu.csv'), index=False)
rs = rep.groupby(['subset', 'arm', 'ck'])['diff'].agg(mean_diff='mean', max_abs_diff=lambda x: x.abs().max()).reset_index()
rs.to_csv(os.path.join(R, 'reproduction_summary.csv'), index=False)
rows = []
for arm in ['B', 'A', 'Acust', 'GA']:
    for ck in ['test_best', 'test_last']:
        fs = glob.glob(os.path.join(R, f'CICIoT2023_{arm}_s*.json'))
        col = sum(int(min(json.load(open(f))[ck]['per_class_f1'][1:3]) < 0.05) for f in fs)   # greeth_flood, greip_flood
        rows.append(dict(arm=arm, checkpoint=ck, collapsed=col, runs=len(fs)))
pd.DataFrame(rows).to_csv(os.path.join(R, 'collapse_cpu.csv'), index=False)
g = []
for f in glob.glob(os.path.join(R, '*_s*.json')):
    j = json.load(open(f))
    g.append(dict(subset=j['subset'], arm=j['arm'], clip=j['clip_fraction'], Zend=(j.get('Z_per_epoch') or [None])[-1], t=j['train_time_sec']))
g = pd.DataFrame(g)
g.groupby(['subset', 'arm'])[['clip', 'Zend', 't']].mean().reset_index().to_csv(os.path.join(R, 'ga_diag_cpu.csv'), index=False)
print('recorded CPU training time (h):', round(g.t.sum() / 3600, 2))
