"""Recomputes the comparison of exact and private ranks from exact_ranks_results.json.gz (560 runs of script 17) and the main runs (dp_results.json.gz).
Per dataset: Welch t over the 10 seeds with Holm over the 14 datasets of a contrast. Across networks: the nine N-BaIoT devices count once (their mean);
mean difference, 95% t interval, paired t, exact sign test, and equivalence by two one-sided tests at 0.02 (90% interval inside the margin). Prints the results."""
import collections, gzip, json, numpy as np
from scipy import stats
NT = ['N-BaIoT', 'CICIoT2023', 'RT_IoT2022', 'UNSW_NB15', 'CICIDS2017', 'DIAD2024']
ARMS = ['exact_z', 'exact_rank', 'exact_grid', 'exact_grid_bal', 'grid_bal_budget', 'no_balance', 'ours']
def f1(M):
    M = np.array(M, float); s = M.sum(0) + M.sum(1); return float(np.mean(np.where(s > 0, 2 * np.diag(M) / np.where(s > 0, s, 1), 0)))
def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * np.array(p)[o])); return q
S = collections.defaultdict(list)
for r in json.load(gzip.open('dp_results.json.gz')):
    if r['eps'] == 1.0 and r['arm'] in ARMS and r['data'] != 'CICIDS2017_orig': S[r['data'], r['arm']].append(f1(r['test']))
for r in json.load(gzip.open('exact_ranks_results.json.gz')): S[r['data'], r['arm']].append(f1(r['test']))
D = sorted({k[0] for k in S}); net = lambda d: 'N-BaIoT' if d.startswith('NB_') else d; assert len(D) == 14 and all(len(S[d, a]) == 10 for d in D for a in ARMS)
netmean = lambda a: np.array([np.mean([np.mean(S[d, a]) for d in D if net(d) == n]) for n in NT])
print('arm               ' + ' '.join(f'{n[:10]:>10}' for n in NT) + '       mean')
for a in ARMS: print(f'{a:18}' + ' '.join(f'{v:10.3f}' for v in netmean(a)) + f'{netmean(a).mean():11.3f}')
def contrast(a, b, margin=.02):
    d = np.array([np.mean(S[x, a]) - np.mean(S[x, b]) for x in D]); q = holm([stats.ttest_ind(S[x, a], S[x, b], equal_var=False).pvalue for x in D])
    m = netmean(a) - netmean(b); se = stats.sem(m); ci = stats.t.interval(.95, 5, m.mean(), se); c9 = stats.t.interval(.90, 5, m.mean(), se); w = int((m > 0).sum())
    print(f"{a + ' - ' + b:36}{m.mean():+.4f}  {ci[0]:+.4f} to {ci[1]:+.4f}  {stats.ttest_1samp(m, 0).pvalue:.3f}  {w}/6  {stats.binomtest(w, 6).pvalue:.3f}  "
          f"{int(((q < .05) & (d > 0)).sum()):2d} / {int(((q < .05) & (d < 0)).sum()):2d}      {'yes' if c9[0] > -margin and c9[1] < margin else 'no ':3}  {c9[0]:+.4f} to {c9[1]:+.4f}")
    return m.mean()
print('\ncontrast                              mean    95% CI             p     won  sign  better/worse  equiv  90% CI')
tot = contrast('ours', 'exact_z')
steps = [contrast(a, b) for a, b in (('exact_rank', 'exact_z'), ('exact_grid', 'exact_rank'), ('exact_grid_bal', 'exact_grid'), ('grid_bal_budget', 'exact_grid_bal'), ('ours', 'grid_bal_budget'))]
for a, b in (('ours', 'exact_grid_bal'), ('ours', 'exact_rank'), ('no_balance', 'exact_grid'), ('exact_grid_bal', 'exact_z'), ('exact_grid_bal', 'exact_rank')): contrast(a, b)
print('\nshares of the gain of the private encoding over exact z-scoring:', [f'{100 * s / tot:+.1f}%' for s in steps], 'sum of the five steps', round(float(sum(steps)), 4))
