"""17. Ranks without noise at epsilon = 1: python 17_exact_ranks.py 0 (and 1 for a second process); `python 17_exact_ranks.py check` runs three equality tests.
Question: how much of the gain of the private quantile encoding over exact z-scoring is the rank transform itself, and how much does the private
version lose to its budget share and to the noise in its counts?
Fixed before any run (31 December 2026). Arms, all trained with DP-Adam under the tuned recipe of dp_plan.json, main network, main split, seeds 1 to 10:
  exact_rank       exact empirical ranks of the training rows (the conventional rank transform), training noise of exact_z
  exact_grid       exact counts on the public grid, one tree, training noise of exact_z
  exact_grid_bal   exact counts on the public grid, separate trees for benign and attack records, training noise of exact_z
  grid_bal_budget  as exact_grid_bal under the training noise of the private encoding (budget share given up, no noise in the counts)
Like exact_z, none of the four is private end to end: the scaling reads the data without noise. Batch, steps, learning rate, schedule, clipping norm,
training noise and class-count noise are copied unchanged from dp_plan.json; nothing is tuned. Tests as in the main comparison (statistics_exact_ranks.py).
Reads dp_plan.json and bundle.npz (script 4) and uses the encoders and the training code of script 5 (with the three index changes of script 11,
which leave every parameter unchanged); writes exact_ranks/<group>.json. Finished groups are skipped."""
import json, os, sys, time, math, numpy as np, torch
torch.set_num_threads(1); os.environ['DP_TEST'] = '.'; os.makedirs('exact_ranks', exist_ok=True); O = 'exact_ranks/'
orig = open('5_private_networks_gpu.py').read(); orig = orig[:orig.index("_c = {}\ndef DATA")]; src = orig
def rep(a, b):
    global src; assert src.count(a) == 1, (src.count(a), a); src = src.replace(a, b)
rep("s2 = 5 * sig;", "XF_=XE.reshape(R*N,d); XN_=(XF_**2).sum(1); of_=ar*N; yF_=y.reshape(-1); s2 = 5 * sig;")
rep("x, yy = XE[ar, ix], y[ix]", "fl_=(of_+ix).reshape(-1); x, yy = XF_.index_select(0,fl_).view(R,-1,d), yF_.index_select(0,fl_).view(R,-1)")
rep("(d1 ** 2).sum(2) * ((x ** 2).sum(2) + 1)", "(d1 ** 2).sum(2) * (XN_.index_select(0,fl_).view(R,-1) + 1)")
exec(src)                                                                                    # PLAN, encoder, dyadic, train, confusion, dev, F64, K, A0
f1 = lambda M: float(np.mean([2 * M[i][i] / max(1, sum(M[i]) + sum(r[i] for r in M)) for i in range(len(M))]))
Z = np.load('bundle.npz'); _d = {}
def data(n):
    if n not in _d: _d.clear(); _d[n] = (torch.tensor(Z[n + '|X'], dtype=F64), torch.tensor(Z[n + '|y'].astype(np.int64)), torch.tensor(Z[n + '|s'].astype(np.int64)))
    return _d[n]
ARMS = dict(exact_rank=('quantNP', 'exact_z'), exact_grid=('ours_nobal', 'exact_z'), exact_grid_bal=('ours', 'exact_z'), grid_bal_budget=('ours', 'ours'))
def plan():
    ref = {(g['data'], g['arm']): g for g in PLAN['groups'] if g['eps'] == 1.0 and g['arm'] in ('exact_z', 'ours')}; G = []
    for n in PLAN['data']:
        if n == 'CICIDS2017_orig': continue
        for arm, (enc, noise_of) in ARMS.items():
            r = ref[n, noise_of]; assert r['rule'] == 'std' and r['B'] == 4096 and r['T'] == 4000 and r['cn'] == 50.0
            G.append(dict(id=f'D__{n}__{arm}', data=n, arm=arm, enc=enc, eps=1.0, B=r['B'], T=r['T'], lr=r['lr'], cos=r['cos'], C=r['C'], cn=r['cn'],
                          seeds=list(range(1, 11)), sigma=r['sigma'], noise_of=noise_of))
    assert len(G) == 56; return G
def run(g):
    n, R = g['data'], len(g['seeds']); X, y, s0 = data(n); k = int(y.max()) + 1; i = PLAN['data'][n]; tr, va, te = [torch.nonzero(s0 == j)[:, 0] for j in range(3)]
    enc = [encoder(g['enc'], X[tr], y[tr], i['n_benign'], i['wide'], 0.0, s) for s in g['seeds']]          # 0.0: no noise in the counts
    Y = torch.stack([y[tr] for _ in g['seeds']]); cnt = torch.stack([torch.bincount(q, minlength=k).float() for q in Y])
    cw = torch.stack([len(tr) / (k * (cnt[r] + g['cn'] * torch.randn(k, generator=torch.Generator(dev).manual_seed(9000 + s))).clamp(min=1)) for r, s in enumerate(g['seeds'])])
    P, cl, sn = train(torch.stack([e(X[tr]).float() for e in enc]), Y, cw, R, g['B'], g['T'], g['lr'], g['cos'], g['C'], [g['sigma']] * R, 'std', 77 + g['seeds'][0])
    return [dict(id=g['id'], stage='D', arm=g['arm'], data=n, eps=g['eps'], C=g['C'], split='main', seed=s, clip=round(cl[r], 4), snr=round(sn[r], 4),
                 val=confusion(P, r, enc[r](X[va]).float(), y[va], k), test=confusion(P, r, enc[r](X[te]).float(), y[te], k), noise_of=g['noise_of'], sigma=g['sigma'])
            for r, s in enumerate(g['seeds'])]
if __name__ == '__main__':
    G = plan()
    if sys.argv[1] == 'check':
        g = G[2]; X, y, s0 = data(g['data']); tr = torch.nonzero(s0 == 0)[:, 0]; k = int(y.max()) + 1; i = PLAN['data'][g['data']]
        enc = [encoder('ours', X[tr], y[tr], i['n_benign'], i['wide'], 0.0, s) for s in (1, 2)]; XE = torch.stack([e(X[tr]).float() for e in enc]); cw = torch.ones(2, k)
        Pa, _, _ = train(XE, torch.stack([y[tr], y[tr]]), cw, 2, 4096, 60, .01, True, 1., [g['sigma']] * 2, 'std', 78); ns = {}; exec(orig, ns)
        Pb, _, _ = ns['train'](XE, y[tr], cw, 2, 4096, 60, .01, True, 1., [g['sigma']] * 2, 'std', 78)
        print('largest parameter difference, this training code against script 5:', max(float((a - b).abs().max()) for a, b in zip(Pa, Pb)))
        d = X.shape[1]; Bn = ((torch.asinh(X[tr] / 1e-3) + A0) / (2 * A0) * K).clamp(0, K - 1).long(); F = dyadic(Bn, 0.0, torch.Generator(dev).manual_seed(1))
        h = torch.zeros(d, K, dtype=F64).scatter_add_(1, Bn.T, torch.ones_like(Bn.T, dtype=F64)); F0 = (h.cumsum(1) - h / 2) / h.sum(1, keepdim=True)
        print('largest difference, tree without noise against the exact distribution function on the grid:', float((F - F0).abs().max()))
        print('largest difference between two seeds of the encoding without noise:', float((XE[0] - XE[1]).abs().max())); sys.exit()
    me = int(sys.argv[1])
    while True:
        todo = [g for g in G if not os.path.exists(O + g['id'] + '.json') and not os.path.exists(O + g['id'] + f'.lock{1 - me}')]
        if not todo: break
        g = todo[0] if me == 0 else todo[-1]; open(O + g['id'] + f'.lock{me}', 'w').close(); t = time.time(); o = run(g)
        json.dump(o, open(O + g['id'] + '.tmp', 'w')); os.replace(O + g['id'] + '.tmp', O + g['id'] + '.json')
        print(g['id'], round(time.time() - t), 's', np.round([f1(q['test']) for q in o], 3).tolist(), f'left {len(todo) - 1}', flush=True)
