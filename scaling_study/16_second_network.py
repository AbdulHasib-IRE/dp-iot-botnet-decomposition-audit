"""16. The main comparison at epsilon = 1 on a second, larger network: python 16_second_network.py 0 (and 1 for a second process).
Fixed before any run: three hidden layers of 128, 64 and 32 units (the main network has 64 and 32); arms exact_z and ours; batch, steps,
learning rate, schedule, clipping norm, noise and class-count noise copied unchanged from dp_plan.json; the 14 datasets of the main
comparison on the main split; seeds 1 to 5. Nothing is tuned for this network. The noise multiplier depends on the sampling rate, the
number of steps and the budget share of the encoding, not on the network, so the multipliers of the main plan apply unchanged.
Reads dp_plan.json, dp_data_1..3.npz and bundle.npz (script 4) and uses the encoders of script 5; writes second/<group>.json. Finished groups are skipped.
`python 16_second_network.py check` trains (64, 32) with this code and with the code of script 5 and prints the largest difference."""
import json, math, os, sys, time, numpy as np, torch
torch.set_num_threads(1); os.environ['DP_TEST'] = '.'; os.makedirs('second', exist_ok=True); HID = (128, 64, 32)
src = open('5_private_networks_gpu.py').read(); src = src[:src.index("_c = {}\ndef DATA")]; exec(src)   # PLAN, encoder, train, dev, F64
Z = np.load('bundle.npz'); _d = {}
def data(n):
    if n not in _d: _d.clear(); _d[n] = (torch.tensor(Z[n + '|X'], dtype=F64), torch.tensor(Z[n + '|y'].astype(np.int64)), torch.tensor(Z[n + '|s'].astype(np.int64)))
    return _d[n]
def train_deep(XE, y, cw, R, B, T, lr, cos, C, sig, seed, H):
    """DP-Adam for R networks side by side with any number of hidden layers: Poisson batches, one clipping norm over all layers,
    per-record gradient norms from the layer inputs and the back-propagated errors, Gaussian noise on the summed clipped gradients."""
    N, d, nc = XE.shape[1], XE.shape[2], cw.shape[1]; q = min(1., B / N); g = torch.Generator(dev).manual_seed(seed); dims = [d, *H, nc]; L = len(dims) - 1; P = []
    for a, b in zip(dims[:-1], dims[1:]):
        for s in ((R, b, a), (R, b)): P.append((torch.rand(s, device=dev, generator=g) * 2 - 1) / math.sqrt(a))
    M, V2 = [torch.zeros_like(p) for p in P], [torch.zeros_like(p) for p in P]; sig = torch.tensor(sig, device=dev, dtype=torch.float32); priv = bool(sig[0] > 0)
    ar = torch.arange(R, device=dev)[:, None]; nr_clip = torch.zeros(R, device=dev); snr = torch.zeros(R, device=dev); np_ = sum(p[0].numel() for p in P); rs = np.random.default_rng(seed)
    XF = XE.reshape(R * N, d); XN = (XF ** 2).sum(1); of = ar * N; yF = y.reshape(-1)
    for t in range(T):
        m = torch.tensor(rs.binomial(N, q, R), device=dev); km = max(1, int(m.max()))
        ix = torch.rand(R, N, device=dev, generator=g).topk(km, 1, sorted=True)[1] if km < N else torch.arange(N, device=dev).expand(R, N)
        on = (torch.arange(km, device=dev)[None, :] < m[:, None]).float(); fl = (of + ix).reshape(-1); x = XF.index_select(0, fl).view(R, -1, d); yy = yF.index_select(0, fl).view(R, -1)
        acts, pre = [x], []
        for l in range(L - 1):
            h = torch.baddbmm(P[2 * l + 1][:, None], acts[-1], P[2 * l].mT); pre.append(h); acts.append(h.clamp(min=0))
        dl = torch.softmax(torch.baddbmm(P[2 * L - 1][:, None], acts[-1], P[2 * L - 2].mT), 2); dl.scatter_add_(2, yy[:, :, None], -torch.ones_like(dl[:, :, :1]))
        D = [None] * L; D[L - 1] = dl * (cw.gather(1, yy) * on)[:, :, None]
        for l in range(L - 2, -1, -1): D[l] = torch.bmm(D[l + 1], P[2 * l + 2]) * (pre[l] > 0)
        if priv:
            sq = (D[0] ** 2).sum(2) * (XN.index_select(0, fl).view(R, -1) + 1)
            for l in range(1, L): sq = sq + (D[l] ** 2).sum(2) * ((acts[l] ** 2).sum(2) + 1)
            f = (C / (torch.sqrt(sq) + 1e-12)).clamp(max=1); nr_clip += ((f < 1) * on).sum(1) / on.sum(1).clamp(min=1) / T; D = [dd * f[:, :, None] for dd in D]
        G = []
        for l in range(L): G += [torch.bmm(D[l].mT, acts[l]), D[l].sum(1)]
        e = lr * ((1 + math.cos(math.pi * t / T)) / 2 + .02) if cos else lr
        if priv: snr += torch.sqrt(sum(w.flatten(1).pow(2).sum(1) for w in G)) / (sig * C * math.sqrt(np_)) / T
        for i, w in enumerate(G):
            sh = (R,) + (1,) * (w.dim() - 1)
            if priv: w = w + sig.view(sh) * C * torch.randn(w.shape, device=dev, generator=g)
            w = w / B; M[i].mul_(.9).add_(w, alpha=.1); V2[i].mul_(.999).addcmul_(w, w, value=.001); P[i].sub_(e * (M[i] / (1 - .9 ** (t + 1))) / ((V2[i] / (1 - .999 ** (t + 1))).sqrt() + 1e-8))
    return P, nr_clip.tolist(), snr.tolist()
def conf_deep(P, r, V, y, nc):
    a = V
    for l in range(len(P) // 2 - 1): a = (a @ P[2 * l][r].T + P[2 * l + 1][r]).clamp(min=0)
    return torch.bincount(y * nc + (a @ P[-2][r].T + P[-1][r]).argmax(1), minlength=nc * nc).view(nc, nc).tolist()
def plan():
    out = [dict(id=f"N2__{g['data']}__{g['arm']}", data=g['data'], arm=g['arm'], enc=g['enc'], eps=g['eps'], B=g['B'], T=g['T'], lr=g['lr'], cos=g['cos'], C=g['C'], sp=g['sp'], cn=g['cn'],
                sigma=g['sigma'], seeds=[1, 2, 3, 4, 5], hidden=list(HID)) for g in PLAN['groups'] if g['arm'] in ('ours', 'exact_z') and g['eps'] == 1.0 and g['data'] != 'CICIDS2017_orig' and g['rule'] == 'std']
    assert len(out) == 28; return out
def run(g, T=None, H=None):
    n, R = g['data'], len(g['seeds']); X, y, s0 = data(n); k = int(y.max()) + 1; info = PLAN['data'][n]; tr, va, te = [torch.nonzero(s0 == i)[:, 0] for i in range(3)]
    enc = [encoder(g['enc'], X[tr], y[tr], info['n_benign'], info['wide'], g['sp'] or 1., s) for s in g['seeds']]; Y = torch.stack([y[tr] for _ in g['seeds']])
    cnt = torch.stack([torch.bincount(q, minlength=k).float() for q in Y])
    cw = torch.stack([len(tr) / (k * (cnt[r] + (g['cn'] * torch.randn(k, generator=torch.Generator(dev).manual_seed(9000 + s)) if g['cn'] else 0)).clamp(min=1)) for r, s in enumerate(g['seeds'])])
    XE = torch.stack([e(X[tr]).float() for e in enc]); P, cl, sn = train_deep(XE, Y, cw, R, g['B'], T or g['T'], g['lr'], g['cos'], g['C'], [g['sigma']] * R, 77 + g['seeds'][0], H or tuple(g['hidden']))
    return [dict(id=g['id'], arm=g['arm'], data=n, eps=g['eps'], seed=s, hidden=list(H or g['hidden']), n_train=len(tr), params=int(sum(p[0].numel() for p in P)), clip=round(cl[r], 4), snr=round(sn[r], 4),
                 val=conf_deep(P, r, enc[r](X[va]).float(), y[va], k), test=conf_deep(P, r, enc[r](X[te]).float(), y[te], k)) for r, s in enumerate(g['seeds'])], (XE, Y, cw, P)
f1 = lambda Mx: float(np.mean([2 * Mx[i][i] / max(1, sum(Mx[i]) + sum(r[i] for r in Mx)) for i in range(len(Mx))]))
if __name__ == '__main__':
    G = plan()
    if sys.argv[1] == 'check':
        g = dict(G[0]); g['seeds'] = [1, 2]; _, (XE, Y, cw, P) = run(g, T=60, H=(64, 32)); P0, _, _ = train(XE, Y[0], cw, 2, g['B'], 60, g['lr'], g['cos'], g['C'], [g['sigma']] * 2, 'std', 78)
        print('largest parameter difference to the training code of script 5:', max(float((a - b).abs().max()) for a, b in zip(P, P0))); sys.exit()
    me = int(sys.argv[1]); G = [g for g in G if g['id'] in sys.argv[2:]] if len(sys.argv) > 2 else G
    while True:
        todo = [g for g in G if not os.path.exists(f"second/{g['id']}.json") and not os.path.exists(f"second/{g['id']}.lock{1 - me}")]
        if not todo: break
        g = todo[0] if me == 0 else todo[-1]; open(f"second/{g['id']}.lock{me}", 'w').close(); t = time.time(); res, _ = run(g); json.dump(res, open(f"second/{g['id']}.tmp", 'w')); os.replace(f"second/{g['id']}.tmp", f"second/{g['id']}.json")
        print(g['id'], round(time.time() - t), 's', np.round([f1(q['test']) for q in res], 3).tolist(), f'left {len(todo) - 1}', flush=True)
