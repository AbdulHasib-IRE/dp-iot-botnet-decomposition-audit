# 5. Final private runs on the GPU. Reads dp_plan.json and dp_data_1..3.npz. Safe to run again: finished groups are skipped.
import os, json, math, time, glob, itertools
import numpy as np, torch
if not os.path.isdir('/content/drive/MyDrive') and 'DP_TEST' not in os.environ:
    from google.colab import drive
    drive.mount('/content/drive')
BASE = os.environ.get('DP_TEST') or '/content/drive/MyDrive/dp_iot_final'
assert os.path.exists(f'{BASE}/dp_plan.json'), 'dp_plan.json was not found in My Drive > dp_iot_final: check the folder name and the Google account'
PLAN = json.load(open(f'{BASE}/dp_plan.json')); OUT = f'{BASE}/results_gpu'; os.makedirs(OUT, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Folder:', BASE, '| device:', torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU (too slow: choose a GPU runtime)', flush=True)
assert dev == 'cuda' or 'DP_TEST' in os.environ, 'Runtime > Change runtime type > GPU, then run again'
parts = [np.load(f) for f in sorted(glob.glob(f'{BASE}/dp_data_*.npz'))]; assert len(parts) == 3, f'{len(parts)} of 3 data files found'
LV, K, A0, F64 = 16, 2 ** 16, 46.0, torch.float64

def load(n):
    p = next(q for q in parts if n + '|X' in q.files); X, y, s = p[n + '|X'], p[n + '|y'].astype(np.int64), p[n + '|s']
    assert list(X.shape) == PLAN['data'][n]['shape'] and np.bincount(s).tolist() == PLAN['data'][n]['split'], n
    return [(torch.tensor(X[s == i], dtype=F64, device=dev), torch.tensor(y[s == i], device=dev)) for i in range(3)]

def dyadic(B, sd, g):
    """noisy dyadic counts of one record group; returns the private CDF of every feature on the public grid"""
    d = B.shape[1]; h = torch.zeros(d, K, dtype=F64, device=dev).scatter_add_(1, B.T, torch.ones_like(B.T, dtype=F64)); node = None
    for l in range(1, LV + 1):
        c = h.view(d, 2 ** l, -1).sum(2); c = (c + sd * torch.randn(c.shape, dtype=F64, device=dev, generator=g)).view(d, -1, 2)
        if node is None: node = c.sum((1, 2)).clamp(min=1)[:, None]
        c2 = (c + ((node - c.sum(2)) / 2)[:, :, None]).clamp(min=0); s = c2.sum(2); z = (s == 0) | (node < 2 * sd)
        node = (torch.where(z[:, :, None], torch.full_like(c2, .5), c2 / torch.where(s == 0, torch.ones_like(s), s)[:, :, None]) * node[:, :, None]).reshape(d, -1)
    return (node.cumsum(1) - node / 2) / node.sum(1, keepdim=True)

def flat(B, bins, sd, g):
    d = B.shape[1]; h = torch.zeros(d, bins, dtype=F64, device=dev).scatter_add_(1, B.T, torch.ones_like(B.T, dtype=F64))
    h = (h + sd * torch.randn(h.shape, dtype=F64, device=dev, generator=g)).clamp(min=0) + 1e-9; return (h.cumsum(1) - h / 2) / h.sum(1, keepdim=True)

def bisect(B, mu, seed, levels=5):
    """private quantiles by recursive bisection with the exponential mechanism (Kaplan et al., 2022)"""
    d = B.shape[1]; e0 = math.sqrt(4 * mu ** 2 / (levels * d)); r = np.random.default_rng(seed); Bn = B.cpu().numpy(); F = np.zeros((d, K))
    for j in range(d):
        C = np.r_[0, np.cumsum(np.bincount(Bn[:, j], minlength=K))]; q = [0, K]
        for _ in range(levels):
            new = [0]
            for a, b in zip(q[:-1], q[1:]):
                if b - a > 1:
                    t = C[a + 1:b]; u = -np.abs((t - C[a]) - (C[b] - t)) / 2; new.append(a + 1 + int(np.argmax(e0 * u + r.gumbel(size=len(u)))))
                new.append(b)
            q = new
        F[j] = np.interp(np.arange(K) + .5, q, np.linspace(0, 1, len(q)))
    return torch.tensor(F, device=dev)

def encoder(kind, X, y, nb, wide, sp, seed):
    """fits the scaling on the training rows and returns it as a function; sp is the noise multiplier of the whole step"""
    g = torch.Generator(dev).manual_seed(1000 + seed); N, d = X.shape; A = 31.0 if wide else 21.5; J = torch.arange(d, device=dev)[None, :]
    asi = lambda Z: torch.asinh(Z / 1e-3); u = lambda Z: (asi(Z) / A).clamp(-1, 1); bn = lambda Z, k: ((asi(Z) + A0) / (2 * A0) * k).clamp(0, k - 1).long(); rn = lambda *s: torch.randn(*s, dtype=F64, device=dev, generator=g)
    if kind == 'z':
        m, s = X.mean(0), X.std(0, unbiased=False); s = torch.where(s == 0, torch.ones_like(s), s); return lambda Z: (Z - m) / s
    if kind == 'quantNP':
        S = X.T.contiguous().sort(1)[0]; return lambda Z: ((torch.searchsorted(S, Z.T.contiguous()) + torch.searchsorted(S, Z.T.contiguous(), right=True)).T / N - 1)
    if kind == 'zlogDP':
        a = u(X); sd = sp * math.sqrt(2 * d); m = (a.sum(0) + sd * rn(d)) / N; v = (((a ** 2).sum(0) + sd * rn(d)) / N - m ** 2).clamp(min=sd / N).sqrt(); return lambda Z: ((u(Z) - m) / v).clamp(-5, 5)
    if kind == 'meannorm':
        a = u(X); m = (a.sum(0) + sp * math.sqrt(2 * d) * rn(d)) / N; R0 = 2 * math.sqrt(d); r = (a - m).norm(dim=1); h = (torch.histc(r, 256, 0, R0) + sp * math.sqrt(2) * rn(256)).clamp(min=0); c = h.cumsum(0) / h.sum(); R = (int((c < .9).sum()) + 1) / 256 * R0
        return lambda Z: (u(Z) - m) * (R / (u(Z) - m).norm(dim=1, keepdim=True).clamp(min=1e-12)).clamp(max=1) / R * math.sqrt(d)
    sd = sp * math.sqrt(LV * d); ben = y < nb
    if kind == 'robust':
        F = dyadic(bn(X, K), sd, g); q = torch.stack([(F < t).sum(1) for t in (.05, .5, .95)], 1) / K * 2 * A0 - A0; q = (q / A).clamp(-1, 1); return lambda Z: (2 * (u(Z) - q[:, 1]) / (q[:, 2] - q[:, 0]).clamp(min=.02)).clamp(-3, 3)
    k = K
    if kind == 'ours': B = bn(X, K); F = .5 * dyadic(B[ben], sd, g) + .5 * dyadic(B[~ben], sd, g)
    elif kind == 'ours_nobal': F = dyadic(bn(X, K), sd, g)
    elif kind == 'bisect': F = bisect(bn(X, K), 1 / sp, 1000 + seed)
    elif kind == 'flat': k = 256; F = flat(bn(X, k), k, sp * math.sqrt(d), g)
    return lambda Z: 2 * F[J, bn(Z, k)] - 1

def train(XE, y, cw, R, B, T, lr, cos, C, sig, rule, seed, H=(64, 32)):
    """R independent networks trained side by side with DP-Adam (Poisson batches, one clipping norm over all layers)"""
    N, d, nc = XE.shape[1], XE.shape[2], cw.shape[1]; q = min(1., B / N); g = torch.Generator(dev).manual_seed(seed); dims = [d, *H, nc]; P = []
    for a, b in zip(dims[:-1], dims[1:]):
        for s in ((R, b, a), (R, b)): P.append((torch.rand(s, device=dev, generator=g) * 2 - 1) / math.sqrt(a))
    M, V2 = [torch.zeros_like(p) for p in P], [torch.zeros_like(p) for p in P]; sig = torch.tensor(sig, device=dev, dtype=torch.float32); priv = bool(sig[0] > 0); ar = torch.arange(R, device=dev)[:, None]
    s2 = 5 * sig; s1 = (sig ** -2 - s2 ** -2) ** -.5 if priv and rule in ('ga', 'adapt') else sig; Zc = torch.full((R, 1), 50., device=dev); Ct = torch.full((R, 1), float(C), device=dev); nr_clip = torch.zeros(R, device=dev); snr = torch.zeros(R, device=dev); np_ = sum(p[0].numel() for p in P); binom = torch.distributions.Binomial(N, torch.tensor(q)); rs = np.random.default_rng(seed)
    for t in range(T):
        m = torch.tensor(rs.binomial(N, q, R), device=dev); km = max(1, int(m.max())); ix = torch.rand(R, N, device=dev, generator=g).topk(km, 1, sorted=True)[1] if km < N else torch.arange(N, device=dev).expand(R, N)
        on = (torch.arange(km, device=dev)[None, :] < m[:, None]).float(); x, yy = XE[ar, ix], y[ix]
        h1 = torch.baddbmm(P[1][:, None], x, P[0].mT); a1 = h1.clamp(min=0); h2 = torch.baddbmm(P[3][:, None], a1, P[2].mT); a2 = h2.clamp(min=0); d3 = torch.softmax(torch.baddbmm(P[5][:, None], a2, P[4].mT), 2)
        d3.scatter_add_(2, yy[:, :, None], -torch.ones_like(d3[:, :, :1])); d3 = d3 * (cw.gather(1, yy) * on)[:, :, None]; d2 = torch.bmm(d3, P[4]) * (h2 > 0); d1 = torch.bmm(d2, P[2]) * (h1 > 0); c = C
        if priv:
            nr = torch.sqrt((d3 ** 2).sum(2) * ((a2 ** 2).sum(2) + 1) + (d2 ** 2).sum(2) * ((a1 ** 2).sum(2) + 1) + (d1 ** 2).sum(2) * ((x ** 2).sum(2) + 1))
            if rule == 'std': f = (C / (nr + 1e-12)).clamp(max=1)
            elif rule == 'ga':
                f = torch.where(nr <= Zc, C / Zc, C / (nr + 1e-12)); over = ((nr > Zc) * on).sum(1); Zc = Zc * torch.exp(-.1 + (over + s2 * torch.randn(R, device=dev, generator=g)) / B)[:, None]
            else:
                c = Ct.clone(); f = (Ct / (nr + 1e-12)).clamp(max=1); b = (((nr <= Ct) * on).sum(1) - on.sum(1) / 2 + s2 / 2 * torch.randn(R, device=dev, generator=g)) / B + .5; Ct = (Ct * torch.exp(-.2 * (b - .5))[:, None]).clamp(1e-3, 1e3)
            nr_clip += ((f < 1) * on).sum(1) / on.sum(1).clamp(min=1) / T; d3, d2, d1 = d3 * f[:, :, None], d2 * f[:, :, None], d1 * f[:, :, None]
        G = [torch.bmm(d1.mT, x), d1.sum(1), torch.bmm(d2.mT, a1), d2.sum(1), torch.bmm(d3.mT, a2), d3.sum(1)]; e = lr * ((1 + math.cos(math.pi * t / T)) / 2 + .02) if cos else lr
        if priv: snr += torch.sqrt(sum(w.flatten(1).pow(2).sum(1) for w in G)) / (s1 * (c if rule != 'adapt' else c[:, 0]) * math.sqrt(np_)) / T
        for i, w in enumerate(G):
            sh = (R,) + (1,) * (w.dim() - 1); cc = c.view(sh) if rule == 'adapt' else c
            if priv: w = (w + s1.view(sh) * cc * torch.randn(w.shape, device=dev, generator=g)) / (cc if rule == 'adapt' else 1)
            w = w / B; M[i].mul_(.9).add_(w, alpha=.1); V2[i].mul_(.999).addcmul_(w, w, value=.001); P[i].sub_(e * (M[i] / (1 - .9 ** (t + 1))) / ((V2[i] / (1 - .999 ** (t + 1))).sqrt() + 1e-8))
    return P, nr_clip.tolist(), snr.tolist()

def confusion(P, r, Z, y, nc):
    a = (Z @ P[0][r].T + P[1][r]).clamp(min=0); a = (a @ P[2][r].T + P[3][r]).clamp(min=0); p = (a @ P[4][r].T + P[5][r]).argmax(1); return torch.bincount(y * nc + p, minlength=nc * nc).view(nc, nc).tolist()

def group(gr):
    n, R = gr['data'], len(gr['seeds']); (X, y), (Xv, yv), (Xt, yt) = DATA(n); nc = int(y.max()) + 1; info = PLAN['data'][n]; enc = [encoder(gr['enc'], X, y, info['n_benign'], info['wide'], gr['sp'] or 1., s) for s in gr['seeds']]
    cnt = torch.bincount(y, minlength=nc).float(); cw = torch.stack([(len(y) / (nc * (cnt + (gr['cn'] * torch.randn(nc, device=dev, generator=torch.Generator(dev).manual_seed(9000 + s)) if gr['sigma'] else 0)).clamp(min=1))) for s in gr['seeds']])
    P, cl, sn = train(torch.stack([e(X).float() for e in enc]), y, cw, R, gr['B'], gr['T'], gr['lr'], gr['cos'], gr['C'], [gr['sigma']] * R, gr['rule'], 77 + gr['seeds'][0]); out = []
    for r, s in enumerate(gr['seeds']):
        o = dict(id=gr['id'], arm=gr['arm'], data=n, eps=gr['eps'], seed=s, clip=round(cl[r], 4), snr=round(sn[r], 4), val=confusion(P, r, enc[r](Xv).float(), yv, nc), test=confusion(P, r, enc[r](Xt).float(), yt, nc))
        if gr['cross']: o['cross'] = {q: confusion(P, r, enc[r](DATA(q)[2][0]).float(), DATA(q)[2][1], nc) for q in PLAN['cross'] if q != n}
        out.append(o)
    return out

_c = {}
def DATA(n):
    if n not in _c: _c[n] = load(n)
    return _c[n]
f1 = lambda M: float(np.mean([2 * M[i][i] / max(1, sum(M[i]) + sum(r[i] for r in M)) for i in range(len(M))]))
if __name__ == '__main__':
    todo = [g for g in PLAN['groups'] if not os.path.exists(f"{OUT}/{g['id']}.json")]; t0 = time.time(); work = sum(g['T'] * g['cost'] for g in todo); did = 0
    print(f"{len(PLAN['groups']) - len(todo)} of {len(PLAN['groups'])} groups already done, {len(todo)} to run", flush=True)
    for i, gr in enumerate(todo):
        if i and gr['data'] != todo[i - 1]['data']: _c.clear(); torch.cuda.empty_cache()
        o = group(gr); json.dump(o, open(f"{OUT}/{gr['id']}.tmp", 'w')); os.replace(f"{OUT}/{gr['id']}.tmp", f"{OUT}/{gr['id']}.json"); did += gr['T'] * gr['cost']; el = time.time() - t0
        print(f"[{i + 1}/{len(todo)}] {gr['data']:16}{gr['arm']:14}eps {str(gr['eps']):5} validation F1 {np.mean([f1(q['val']) for q in o]):.3f} | {el / 60:.0f} min, about {el / did * (work - did) / 60:.0f} min left", flush=True)
    A = [q for g in PLAN['groups'] if os.path.exists(f"{OUT}/{g['id']}.json") for q in json.load(open(f"{OUT}/{g['id']}.json"))]; import gzip
    b = gzip.compress(json.dumps(A).encode(), 9); [open(f'{BASE}/dp_results.json.gz.part{i}', 'wb').write(b[s:s + 7_000_000]) for i, s in enumerate(range(0, len(b), 7_000_000))]
    print(f"\nSaved {len(A)} runs, {len(b) / 1e6:.1f} MB\nCELL 4 {'FINISHED' if len(A) == PLAN['n_runs'] else 'NOT COMPLETE: run it again'} in {(time.time() - t0) / 60:.1f} min")
