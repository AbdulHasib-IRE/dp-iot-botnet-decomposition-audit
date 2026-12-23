"""Recomputes the test macro-F1 table and the comparisons from the network runs (dp_results.json.gz) and the tree runs (trees_final_all.jsonl).
Welch t over 10 seeds per dataset with Holm over the 14 datasets; paired t interval over the six networks
(the nine N-BaIoT devices count once, as their mean). TOST margin 0.02. Writes summary.csv and tests.csv."""
import csv, gzip, json, collections, numpy as np
from scipy import stats
def f1(M):
    M = np.array(M, float); s = M.sum(0) + M.sum(1); return float(np.mean(np.where(s > 0, 2 * np.diag(M) / np.where(s > 0, s, 1), 0)))
S = collections.defaultdict(list)
for r in json.load(gzip.open('dp_results.json.gz')) + [json.loads(l) for l in open('trees_final_all.jsonl')]: S[r['data'], r['arm'], str(r['eps'])].append(f1(r['test']))
D = sorted({k[0] for k in S if k[0] != 'CICIDS2017_orig'}); net = lambda d: 'N-BaIoT' if d.startswith('NB_') else d; NETS = sorted({net(d) for d in D})
mean = lambda a, e: np.array([np.mean([np.mean(S[d, a, e]) for d in D if net(d) == n]) for n in NETS])
with open('summary.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['dataset', 'arm', 'eps', 'seeds', 'macro_f1_mean', 'macro_f1_sd'])
    for k in sorted(S): w.writerow([*k, len(S[k]), f'{np.mean(S[k]):.4f}', f'{np.std(S[k], ddof=1):.4f}'])
def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * np.array(p)[o])); return q
rows = []
for e in ('0.5', '1.0', '2.0', '4.0', '8.0'):
    arms = sorted(a for a in {k[1] for k in S if k[2] == e} - {'ours'} if all((x, a, e) in S for x in D))
    for a in arms:
        d = np.array([np.mean(S[x, 'ours', e]) - np.mean(S[x, a, e]) for x in D]); q = holm([stats.ttest_ind(S[x, 'ours', e], S[x, a, e], equal_var=False).pvalue for x in D])
        m = mean('ours', e) - mean(a, e); ci, c90 = (stats.t.interval(c, len(m) - 1, m.mean(), stats.sem(m)) for c in (.95, .9)); p = stats.ttest_1samp(m, 0).pvalue; w = int((m > 0).sum())
        rows.append([e, a, int(((q < .05) & (d > 0)).sum()), int(((q < .05) & (d < 0)).sum()), len(D), w, len(m), f'{m.mean():.4f}', f'{ci[0]:.4f}', f'{ci[1]:.4f}', f'{p:.4f}', f'{stats.binomtest(w, len(m)).pvalue:.4f}', 'yes' if c90[0] > -.02 and c90[1] < .02 else 'no'])
H = ['eps', 'compared_with', 'datasets_better_holm', 'datasets_worse_holm', 'datasets', 'networks_better', 'networks', 'mean_difference', 'ci_low', 'ci_high', 'p_paired_t', 'p_sign', 'equivalent_tost_0.02']
with open('tests.csv', 'w', newline='') as f: csv.writer(f).writerows([H] + rows)
print(*H, sep=' | '); [print(*r, sep=' | ') for r in rows]
for a in sorted({k[1] for k in S}):
    for e in sorted({k[2] for k in S if k[1] == a}): print(f'{a:22s} eps {e:4s}', ' '.join(f'{v:.3f}' for v in mean(a, e)) if all((x, a, e) in S for x in D) else '-')
