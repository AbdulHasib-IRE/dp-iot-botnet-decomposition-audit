"""Recomputes every statistic of the added runs from added_results.json.gz, forests.jsonl, membership.json, explanations.json and the main runs.
Writes added_summary.csv (one row per dataset and arm) and added_tests.csv (paired t interval over networks, Welch t with Holm over datasets, TOST margin 0.02)."""
import csv, gzip, json, collections, numpy as np
from scipy import stats
def f1(M):
    M = np.array(M, float); s = M.sum(0) + M.sum(1); return float(np.mean(np.where(s > 0, 2 * np.diag(M) / np.where(s > 0, s, 1), 0)))
S = collections.defaultdict(list); V = collections.defaultdict(list); J = lambda f: json.load(gzip.open(f))
for r in J('dp_results.json.gz') + J('extra_results.json.gz') + [json.loads(l) for l in open('trees_final_all.jsonl')]:
    S['main', r['arm'], str(r['eps']), r['data']].append(f1(r['test']))
    if r['seed'] <= 5 and r['arm'] in ('ours', 'old_setup') and str(r['eps']) == '1.0' and 'val' in r: V[r['arm'], 1., r['data']].append((f1(r['val']), f1(r['test'])))
for r in J('added_results.json.gz'):
    if r['stage'] == 'F': continue
    e = f"C={r['C']:g}" if r['stage'] == 'C' else str(r['eps']); S[{'A': 'new splits', 'E': 'later rows'}.get(r['stage'], 'main'), r['arm'], e, r['data']].append(f1(r['test']))
    if r['stage'] == 'C': V[r['arm'], r['C'], r['data']].append((f1(r['val']), f1(r['test'])))
for l in open('forests.jsonl'): r = json.loads(l); S[{'r': 'new splits', 'order': 'later rows', 'official': 'later rows'}.get(r['split'], 'main'), r['arm'], str(r['eps']), r['data']].append(f1(r['test']))
D = sorted({k[3] for k in S if k[0] == 'new splits'}); L = [d for d in D if d != 'CICIoT2023']; net = lambda d: 'N-BaIoT' if d.startswith('NB_') else d
def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * np.array(p)[o])); return q
def pair(name, m, w=('', '')):
    ci, c = (stats.t.interval(k, len(m) - 1, m.mean(), stats.sem(m)) for k in (.95, .9)); return [name, f'{m.mean():.4f}', f'{ci[0]:.4f}', f'{ci[1]:.4f}', f'{stats.ttest_1samp(m, 0).pvalue:.4f}', int((m > 0).sum()), len(m), 'yes' if c[0] > -.02 and c[1] < .02 else 'no', *w]
def comp(name, a, b, ds=D):
    d = np.array([np.mean(S[(*a, x)]) - np.mean(S[(*b, x)]) for x in ds]); q = holm([stats.ttest_ind(S[(*a, x)], S[(*b, x)], equal_var=False).pvalue for x in ds]); return pair(name, np.array([np.mean([v for v, x in zip(d, ds) if net(x) == n]) for n in sorted({net(x) for x in ds})]), (int(((q < .05) & (d > 0)).sum()), int(((q < .05) & (d < 0)).sum())))
R = []
for sp, ds in (('new splits', D), ('later rows', L)):
    for a, b in (('ours', 'exact_z'), ('exact_z', 'old_setup'), ('ours', 'trees')): R.append(comp(f'{sp}: {a} minus {b}', (sp, a, '1.0'), (sp, b, '1.0'), ds))
for n, a, b, c in (('default setup', ('nonprivate_oldrecipe', 'inf'), ('old_clip', '1.0'), ('old_setup', '1.0')), ('exact z, tuned', ('nonprivate_z_matched', 'inf'), ('z_clip', '1.0'), ('exact_z', '1.0')), ('ours', ('ours_noclip', '1.0'), ('ours_clip', '1.0'), ('ours', '1.0'))):
    R += [comp(f'{n}: effect of clipping', ('main', *b), ('main', *a)), comp(f'{n}: effect of noise', ('main', *c), ('main', *b))]
for a, b in (('ours', 'exact_z'), ('exact_z', 'old_setup'), ('ours', 'trees'), ('ours_share22', 'exact_z'), ('ours_share22', 'private_meanvar')): R.append(comp(f'epsilon 0.1: {a} minus {b}', ('main', a, '0.1'), ('main', b, '0.1')))
for a, b in (('ours', 'private_forest'), ('trees', 'private_forest')): R.append(comp(f'{a} minus {b}', ('main', a, '1.0'), ('main', b, '1.0')))
H = ['comparison', 'mean_difference', 'ci_low', 'ci_high', 'p_paired_t', 'better', 'networks', 'equivalent_tost_0.02', 'datasets_better_holm', 'datasets_worse_holm']
with open('added_tests.csv', 'w', newline='') as f: csv.writer(f).writerows([H] + R)
with open('added_summary.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['split', 'arm', 'eps_or_clipping_norm', 'dataset', 'runs', 'macro_f1_mean', 'macro_f1_sd']); A = {(r['arm']) for r in J('added_results.json.gz')}
    for k in sorted(S): w.writerow([*k, len(S[k]), f'{np.mean(S[k]):.4f}', f'{np.std(S[k], ddof=1):.4f}'])
print(*H, sep=' | '); [print(*q, sep=' | ') for q in R]
six = ['NB_Danmini', 'CICIoT2023', 'RT_IoT2022', 'UNSW_NB15', 'CICIDS2017', 'DIAD2024']
for a in ('old_setup', 'ours'):
    G = (.1, .3, 1., 3., 10., 30.); X = np.array([[np.mean(V[a, c, d], 0) for c in G] for d in six]); b = X[:, :, 0].mean(0).argmax(); print(f'clipping norm, {a}: chosen on validation {G[b]:g}, test {X[:, b, 1].mean():.3f} against {X[:, 2, 1].mean():.3f} at 1; chosen per dataset', f'{np.mean([X[i, X[i, :, 0].argmax(), 1] for i in range(6)]):.3f}')
M = json.load(open('membership.json'))
for a in M: print(f'membership, {a}: AUC of the likelihood ratio {np.mean([np.mean(M[a][d], 0)[1] for d in M[a]]):.3f}, TPR at 1% FPR {100 * np.mean([np.mean(M[a][d], 0)[2] for d in M[a]]):.2f}%')
X = json.load(open('explanations.json'))
for a in X['NB_Danmini'][0]['rho']: v = {n: np.mean([np.mean([q['rho'][a] for q in X[d]]) for d in D if net(d) == n]) for n in {net(d) for d in D}}; print(f'explanations, {a}: rank agreement with the non-private model {np.mean(list(v.values())):.2f}')
