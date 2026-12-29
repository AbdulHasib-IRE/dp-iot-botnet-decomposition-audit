"""Recomputes the comparison on the second network from second_network_results.json.gz (140 runs of script 16) and the main runs (dp_results.json.gz).
Welch t over the seeds per dataset with Holm over the 14 datasets; paired t interval over the six networks (the nine N-BaIoT devices count once,
as their mean); equivalence of the two networks by the 90% interval of their paired difference against the margin 0.02. Prints the results."""
import collections, gzip, json, numpy as np
from scipy import stats
def f1(M):
    M = np.array(M, float); s = M.sum(0) + M.sum(1); return float(np.mean(np.where(s > 0, 2 * np.diag(M) / np.where(s > 0, s, 1), 0)))
def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * np.array(p)[o])); return q
S2, S1 = collections.defaultdict(list), collections.defaultdict(list); par = {}
for r in json.load(gzip.open('second_network_results.json.gz')): S2[r['data'], r['arm']].append(f1(r['test'])); par[r['data']] = r['params']
for r in sorted((r for r in json.load(gzip.open('dp_results.json.gz')) if r['eps'] == 1.0 and r['arm'] in ('ours', 'exact_z') and r['data'] != 'CICIDS2017_orig'), key=lambda r: r['seed']): S1[r['data'], r['arm']].append(f1(r['test']))
D = sorted({k[0] for k in S2}); net = lambda d: 'N-BaIoT' if d.startswith('NB_') else d; NETS = sorted({net(d) for d in D}); assert len(D) == 14 and all(len(v) == 5 for v in S2.values())
netmean = lambda T, a: np.array([np.mean([np.mean(T[x, a]) for x in D if net(x) == n]) for n in NETS])
def report(T, label):
    d = np.array([np.mean(T[x, 'ours']) - np.mean(T[x, 'exact_z']) for x in D]); q = holm([stats.ttest_ind(T[x, 'ours'], T[x, 'exact_z'], equal_var=False).pvalue for x in D])
    m = netmean(T, 'ours') - netmean(T, 'exact_z'); ci = stats.t.interval(.95, len(m) - 1, m.mean(), stats.sem(m))
    print(f"\n{label}: exact z {netmean(T, 'exact_z').mean():.3f}, encoding {netmean(T, 'ours').mean():.3f}, gain {m.mean():+.3f} (95% CI {ci[0]:+.3f} to {ci[1]:+.3f}, paired t p = {stats.ttest_1samp(m, 0).pvalue:.3f}, "
          f"sign p = {stats.binomtest(int((m > 0).sum()), len(m)).pvalue:.3f}); ahead on {int((d > 0).sum())} of {len(D)} datasets, after Holm on {int(((q < .05) & (d > 0)).sum())} (worse on {int(((q < .05) & (d < 0)).sum())}); {int((m > 0).sum())} of {len(m)} networks")
    for n, a, b, c in zip(NETS, netmean(T, 'exact_z'), netmean(T, 'ours'), m): print(f'   {n:12s} exact z {a:.3f}  encoding {b:.3f}  gain {c:+.3f}')
    print('   not significant after Holm:', {x: round(float(p), 4) for x, p in zip(D, q) if not p < .05})
report(S2, 'second network (128, 64, 32), seeds 1 to 5'); report(S1, 'main network (64, 32), ten seeds'); S5 = {k: v[:5] for k, v in S1.items()}; report(S5, 'main network (64, 32), seeds 1 to 5')
for a in ('exact_z', 'ours'):
    d = netmean(S2, a) - netmean(S5, a); c = stats.t.interval(.9, len(d) - 1, d.mean(), stats.sem(d)); print(f"\nsecond minus main network, {a}, seeds 1 to 5: {d.mean():+.4f} (90% CI {c[0]:+.4f} to {c[1]:+.4f}); equivalent within 0.02: {c[0] > -.02 and c[1] < .02}")
print('\nparameters of the second network:', min(par.values()), 'to', max(par.values()))
