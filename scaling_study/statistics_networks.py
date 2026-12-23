"""Recomputes the test macro-F1 table and the paired comparisons of the private networks from dp_results.json.gz.
Welch t over 10 seeds per dataset with Holm over the 14 datasets; paired t interval over the six networks
(the nine N-BaIoT devices count once, as their mean). Writes networks_summary.csv and networks_tests.csv."""
import csv, gzip, json, collections, numpy as np
from scipy import stats
def f1(M):
    M = np.array(M, float); s = M.sum(0) + M.sum(1); return float(np.mean(np.where(s > 0, 2 * np.diag(M) / np.where(s > 0, s, 1), 0)))
S = collections.defaultdict(list)
for r in json.load(gzip.open('dp_results.json.gz')): S[r['data'], r['arm'], str(r['eps'])].append(f1(r['test']))
D = sorted({k[0] for k in S if k[0] != 'CICIDS2017_orig'}); net = lambda d: 'N-BaIoT' if d.startswith('NB_') else d; NETS = sorted({net(d) for d in D})
mean = lambda a, e: np.array([np.mean([np.mean(S[d, a, e]) for d in D if net(d) == n]) for n in NETS])
with open('networks_summary.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['dataset', 'arm', 'eps', 'seeds', 'macro_f1_mean', 'macro_f1_sd'])
    for k in sorted(S): w.writerow([*k, len(S[k]), f'{np.mean(S[k]):.4f}', f'{np.std(S[k], ddof=1):.4f}'])
def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * np.array(p)[o])); return q
rows = []
for a in sorted({k[1] for k in S if k[2] == '1.0'} - {'ours'}):
    d = np.array([np.mean(S[x, 'ours', '1.0']) - np.mean(S[x, a, '1.0']) for x in D]); q = holm([stats.ttest_ind(S[x, 'ours', '1.0'], S[x, a, '1.0'], equal_var=False).pvalue for x in D])
    m = mean('ours', '1.0') - mean(a, '1.0'); ci = stats.t.interval(.95, len(m) - 1, m.mean(), stats.sem(m)); p = stats.ttest_1samp(m, 0).pvalue
    rows.append([a, int(((q < .05) & (d > 0)).sum()), int(((q < .05) & (d < 0)).sum()), len(D), int((m > 0).sum()), len(m), f'{m.mean():.4f}', f'{ci[0]:.4f}', f'{ci[1]:.4f}', f'{p:.4f}'])
H = ['compared_with', 'datasets_better_holm', 'datasets_worse_holm', 'datasets', 'networks_better', 'networks', 'mean_difference', 'ci_low', 'ci_high', 'p_paired_t']
with open('networks_tests.csv', 'w', newline='') as f: csv.writer(f).writerows([H] + rows)
print(*H, sep=' | '); [print(*r, sep=' | ') for r in rows]
for a in sorted({k[1] for k in S}):
    for e in sorted({k[2] for k in S if k[1] == a}): print(f'{a:22s} eps {e:4s}', ' '.join(f'{v:.3f}' for v in mean(a, e)) if all((x, a, e) in S for x in D) else '-')
