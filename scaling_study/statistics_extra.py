"""Recomputes the comparisons that use the added runs (extra_results.json.gz, trees_unsw10.jsonl). Writes extra_summary.csv and extra_tests.csv.
Same units and tests as statistics_all.py: Welch t with Holm over 14 datasets, paired t interval over six networks, TOST margin 0.02."""
import csv, gzip, json, collections, numpy as np
from scipy import stats
def f1(M):
    M = np.array(M, float); s = M.sum(0) + M.sum(1); return float(np.mean(np.where(s > 0, 2 * np.diag(M) / np.where(s > 0, s, 1), 0)))
E = json.load(gzip.open('extra_results.json.gz')); S = collections.defaultdict(list); V = collections.defaultdict(list); C = collections.defaultdict(list)
for r in json.load(gzip.open('dp_results.json.gz')) + E + [json.loads(l) for f in ('trees_final_all.jsonl', 'trees_unsw10.jsonl') for l in open(f)]: S[r['data'], r['arm'], str(r['eps'])].append(f1(r['test']))
for r in E:
    if r['seed'] <= 5: V[r['data'], r['arm']].append(f1(r['val']))
    if 'test_compact' in r: C[r['data']].append(f1(r['test_compact']) - f1(r['test']))
D = sorted({k[0] for k in S if k[1] == 'ours'} - {'CICIDS2017_orig', 'UNSW10'}); net = lambda d: 'N-BaIoT' if d.startswith('NB_') else d; NETS = sorted({net(d) for d in D})
mean = lambda a, e='1.0': np.array([np.mean([np.mean(S[d, a, e]) for d in D if net(d) == n]) for n in NETS])
def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * np.array(p)[o])); return q
def pair(name, m, w=('', '')):
    ci, c = (stats.t.interval(k, len(m) - 1, m.mean(), stats.sem(m)) for k in (.95, .9)); return [name, f'{m.mean():.4f}', f'{ci[0]:.4f}', f'{ci[1]:.4f}', f'{stats.ttest_1samp(m, 0).pvalue:.4f}', int((m > 0).sum()), len(m), 'yes' if c[0] > -.02 and c[1] < .02 else 'no', *w]
def comp(name, a, b, ea='1.0', eb='1.0'):
    d = np.array([np.mean(S[x, a, ea]) - np.mean(S[x, b, eb]) for x in D]); q = holm([stats.ttest_ind(S[x, a, ea], S[x, b, eb], equal_var=False).pvalue for x in D]); return pair(name, mean(a, ea) - mean(b, eb), (int(((q < .05) & (d > 0)).sum()), int(((q < .05) & (d < 0)).sum())))
o, oz, zs, us, z, u = (mean(a) for a in ('old_setup', 'ours_oldrecipe', 'exact_z_smallbatch', 'ours_smallbatch', 'exact_z', 'ours')); r = mean('nonprivate_z', 'inf')
R = [comp('scaling gain, default recipe', 'ours_oldrecipe', 'old_setup'), comp('scaling gain, new rate and old batch', 'ours_smallbatch', 'exact_z_smallbatch'), comp('scaling gain, tuned recipe', 'ours', 'exact_z'), pair('interaction (tuned minus default)', (u - z) - (oz - o)),
     comp('new rate at the old batch, exact z', 'exact_z_smallbatch', 'old_setup'), comp('new rate at the old batch, encoding', 'ours_smallbatch', 'ours_oldrecipe'), comp('larger batch, exact z', 'exact_z', 'exact_z_smallbatch'), comp('larger batch, encoding', 'ours', 'ours_smallbatch'),
     comp('loss of the default setup', 'nonprivate_z', 'old_setup', 'inf'), comp('loss against the tuned recipe without privacy', 'nonprivate_z_matched', 'old_setup', 'inf'), comp('tuned z against its twin without privacy', 'nonprivate_z_matched', 'exact_z', 'inf'), comp('encoding against its twin without privacy', 'nonprivate_quantile_matched', 'ours', 'inf'),
     pair('encoding stored with 64 levels (6 datasets)', np.array([np.mean(C[d]) for d in sorted(C)]))]
H = ['comparison', 'mean_difference', 'ci_low', 'ci_high', 'p_paired_t', 'better', 'units', 'equivalent_tost_0.02', 'datasets_better_holm', 'datasets_worse_holm']
with open('extra_tests.csv', 'w', newline='') as f: csv.writer(f).writerows([H] + [q + [''] * (len(H) - len(q)) for q in R])
with open('extra_summary.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['dataset', 'arm', 'eps', 'seeds', 'macro_f1_mean', 'macro_f1_sd']); X = {(q['data'], q['arm'], str(q['eps'])) for q in E} | {('UNSW10', 'trees', '1.0')}
    for k in sorted(X): w.writerow([*k, len(S[k]), f'{np.mean(S[k]):.4f}', f'{np.std(S[k], ddof=1):.4f}'])
print(*H, sep=' | '); [print(*q, sep=' | ') for q in R]
print('share of the default loss: recipe %.0f%%, scaling %.0f%%, left %.0f%%' % tuple(100 * q.mean() / (r - o).mean() for q in (z - o, u - z, r - u)))
six = sorted(C); b = np.array([np.mean(V[d, 'ours_compact']) for d in six])
for s in (4, 8, 32, 64): print(f'scaling noise {s}: change in validation macro-F1 against 16', f"{np.mean([np.mean(V[d, f'ours_sp{s}']) for d in six] - b):+.4f}")
