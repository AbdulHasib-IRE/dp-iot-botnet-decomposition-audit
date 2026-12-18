"""engine.py - DP IoT botnet revision: reproduction + fairness-aware clipping (Global-Adapt) on CPU.

Same data, model, loss, optimiser, seeds, batch, epochs and checkpoint protocol as DP_IoT_Revision2027 Cell 1.
Arms
  B      plain training (no Opacus)                                   [reproduces wrap_*_B]
  A      Opacus DP-Adam, clip C=1, PRV accountant, eps=1               [reproduces wrap_*_A]
  Acust  own per-sample loop, standard clipping min(1, C/||g||), same accountant and sigma as A
         (checks that the own loop matches Opacus before Global-Adapt is trusted)
  GA     own loop, DPSGD-Global-Adapt (Esipova et al., ICLR 2023, Alg. 2): g_i scaled by C/Z if ||g_i||<=Z,
         clipped to norm C otherwise; Z updated with a noisy count (sigma2=10, eta_Z=0.1, tau=1, Z0=50, values
         from the paper's Appendix B.2, fixed before any run). sigma1 chosen so the composition of the gradient
         mechanism (sigma1, q, T) and the count mechanism (sigma2, q, T) gives eps=1 at delta=1e-5 (PRV).
Normalisation uses the expected batch size q*n (as Opacus does), not the realised |B|.
"""
import os, json, time, random, sys, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, vmap, grad
from opacus import PrivacyEngine
from opacus.accountants import PRVAccountant
from opacus.accountants.utils import get_noise_multiplier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

torch.set_num_threads(int(os.environ.get('NTHREADS', '1')))
DEV = torch.device('cpu')
DATA_DIR = os.environ.get('E10_DATA', 'data')            # folder with <subset>/X_train.npy etc. from the JOURNAL notebook
OUT = os.environ.get('E10_OUT', 'results_e10_cpu')
os.makedirs(OUT, exist_ok=True)
SUBDIR = {'Danmini': 'sub_1tM6', 'Ecobee': 'sub_1SeIF', 'CICIoT2023': 'sub_1X0G'}
NCLS = {'Danmini': 11, 'Ecobee': 11, 'CICIoT2023': 4}
SEEDS = [7, 42, 99, 123, 2026]
DELTA, BATCH, EPOCHS, LR, CLIP = 1e-5, 256, 30, 1e-3, 1.0
GA = dict(Z0=50.0, eta_Z=0.1, tau=1.0, sigma2=10.0)


def load_subset(name):
    d = os.path.join(DATA_DIR, SUBDIR[name])
    out = {k: np.load(os.path.join(d, k + '.npy'), allow_pickle=False)
           for k in ('X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test')}
    for k in out:
        out[k] = out[k].astype(np.int64) if k.startswith('y') else out[k].astype(np.float32)
    out['n_classes'] = NCLS[name]
    return out


class MLP(nn.Module):
    def __init__(self, n_features, n_classes):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(),
                                 nn.Linear(32, n_classes))

    def forward(self, x):
        return self.net(x)


def class_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts = np.where(counts == 0, 1, counts)
    return torch.tensor(len(y) / (n_classes * counts), dtype=torch.float32)


def evaluate(model, X_t, y, nc):
    model.eval()
    with torch.no_grad():
        pred = model(X_t).argmax(dim=1).numpy()
    return {'accuracy': float(accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)),
            'macro_precision': float(precision_score(y, pred, average='macro', zero_division=0)),
            'macro_recall': float(recall_score(y, pred, average='macro', zero_division=0)),
            'per_class_f1': f1_score(y, pred, average=None, zero_division=0, labels=list(range(nc))).tolist(),
            'per_class_recall': recall_score(y, pred, average=None, zero_division=0, labels=list(range(nc))).tolist()}


def prv_eps(history, delta=DELTA):
    acc = PRVAccountant()
    acc.history = list(history)
    return float(acc.get_epsilon(delta))


def sigma_for_ga(q, steps, sigma2, target=1.0):
    lo, hi = 0.3, 50.0
    for _ in range(60):
        mid = (lo + hi) / 2
        e = prv_eps([(mid, q, steps), (sigma2, q, steps)])
        lo, hi = (mid, hi) if e > target else (lo, mid)
    return hi


def run(name, arm, seed):
    data = load_subset(name)
    Xtr, ytr, Xva, yva, Xte, yte = (data[k] for k in ('X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test'))
    nc, n = data['n_classes'], len(ytr)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = MLP(Xtr.shape[1], nc)
    w = class_weights(ytr, nc)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    Xva_t, Xte_t = torch.tensor(Xva), torch.tensor(Xte)
    Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr)
    q = BATCH / n
    info = {'subset': name, 'arm': arm, 'seed': seed, 'n_train': n, 'q': q, 'torch': torch.__version__}
    best_f1, best_state, best_epoch, hist = -1.0, None, -1, []
    n_seen = n_clip = 0
    t0 = time.time()

    if arm in ('B', 'A'):
        from torch.utils.data import TensorDataset, DataLoader
        loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=BATCH, shuffle=True)
        pe = None
        if arm == 'A':
            pe = PrivacyEngine(accountant='prv')
            model, opt, loader = pe.make_private_with_epsilon(module=model, optimizer=opt, data_loader=loader,
                                                              target_epsilon=1.0, target_delta=DELTA, epochs=EPOCHS,
                                                              max_grad_norm=CLIP, poisson_sampling=True)
            info['noise_multiplier'] = float(opt.noise_multiplier)
        info['steps_per_epoch'] = len(loader)
        for epoch in range(EPOCHS):
            model.train()
            for xb, yb in loader:
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                vf1 = float(f1_score(yva, model(Xva_t).argmax(1).numpy(), average='macro', zero_division=0))
            hist.append(vf1)
            if vf1 > best_f1:
                best_f1, best_epoch = vf1, epoch + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if pe is not None:
            info['eps_spent'] = float(pe.get_epsilon(DELTA))
    else:
        steps_per_epoch = int(round(1 / q))
        T = steps_per_epoch * EPOCHS
        info['steps_per_epoch'] = steps_per_epoch
        if arm == 'Acust':
            sigma1 = float(get_noise_multiplier(target_epsilon=1.0, target_delta=DELTA, sample_rate=q,
                                                epochs=EPOCHS, accountant='prv'))
            history = [(sigma1, q, T)]
        else:
            sigma1 = sigma_for_ga(q, T, GA['sigma2'])
            history = [(sigma1, q, T), (GA['sigma2'], q, T)]
        info['noise_multiplier'] = sigma1
        info['eps_spent'] = prv_eps(history)
        params = {k: v.detach() for k, v in model.named_parameters()}

        def loss_one(p, x, y):
            out = functional_call(model, p, (x.unsqueeze(0),))
            return nn.functional.cross_entropy(out, y.unsqueeze(0), weight=w)
        # CrossEntropyLoss(weight) with mean reduction divides by the sum of weights in the batch; per-sample we
        # use the weighted per-sample loss w[y_i]*l_i, which is the per-sample term DP-SGD clips (as Opacus does
        # for its per-sample gradients of the summed weighted loss).
        def loss_one_w(p, x, y):
            out = functional_call(model, p, (x.unsqueeze(0),))
            return nn.functional.cross_entropy(out, y.unsqueeze(0), weight=w, reduction='sum')  # = w[y]*l
        ps_grad = vmap(grad(loss_one_w), in_dims=(None, 0, 0))
        gen = torch.Generator().manual_seed(seed)
        Z = GA['Z0']
        exp_b = q * n
        zhist = []
        for epoch in range(EPOCHS):
            model.train()
            for _ in range(steps_per_epoch):
                mask = torch.rand(n, generator=gen) < q
                idx = mask.nonzero().squeeze(1)
                params = {k: v.detach() for k, v in model.named_parameters()}
                if idx.numel() == 0:
                    summed = {k: torch.zeros_like(v) for k, v in params.items()}
                    norms = torch.zeros(0)
                else:
                    g = ps_grad(params, Xtr_t[idx], ytr_t[idx])
                    # match Opacus: per-sample grads of the batch-mean weighted loss times |B| carry the factor
                    # |B| / sum_j w[y_j]  (mean class weight over the training set is exactly 1)
                    c = float(len(idx)) / float(w[ytr_t[idx]].sum())
                    g = {k: v * c for k, v in g.items()}
                    norms = torch.sqrt(sum((g[k].reshape(len(idx), -1) ** 2).sum(1) for k in g))
                    if arm == 'Acust':
                        scale = torch.clamp(CLIP / (norms + 1e-12), max=1.0)
                    else:
                        scale = torch.where(norms <= Z, torch.full_like(norms, CLIP / Z), CLIP / (norms + 1e-12))
                    summed = {k: (g[k] * scale.view(-1, *[1] * (g[k].dim() - 1))).sum(0) for k in g}
                    n_seen += int(norms.numel()); n_clip += int((norms > (CLIP if arm == 'Acust' else Z)).sum())
                opt.zero_grad()
                for k, p in model.named_parameters():
                    noise = torch.normal(0.0, sigma1 * CLIP, size=p.shape, generator=gen)
                    p.grad = (summed[k] + noise) / exp_b
                opt.step()
                if arm == 'GA':
                    b = float((norms > GA['tau'] * Z).sum()) if norms.numel() else 0.0
                    b_noisy = (b + float(torch.normal(0.0, GA['sigma2'], size=(1,), generator=gen))) / exp_b
                    Z = Z * float(np.exp(-GA['eta_Z'] + b_noisy))
            if arm == 'GA':
                zhist.append(Z)
            model.eval()
            with torch.no_grad():
                vf1 = float(f1_score(yva, model(Xva_t).argmax(1).numpy(), average='macro', zero_division=0))
            hist.append(vf1)
            if vf1 > best_f1:
                best_f1, best_epoch = vf1, epoch + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if arm == 'GA':
            info['Z_per_epoch'] = zhist
            info['ga_hyper'] = GA
    info['train_time_sec'] = time.time() - t0
    info['clip_fraction'] = (n_clip / n_seen) if n_seen else None
    info['test_last'] = evaluate(model, Xte_t, yte, nc)
    model.load_state_dict(best_state)
    info['test_best'] = evaluate(model, Xte_t, yte, nc)
    info.update(best_epoch=best_epoch, best_val_macro_f1=best_f1, val_history=hist)
    return info


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', required=True, help='comma list of subset:arm:seed')
    a = ap.parse_args()
    for job in a.jobs.split(','):
        name, arm, seed = job.split(':')
        path = os.path.join(OUT, f'{name}_{arm}_s{seed}.json')
        if os.path.exists(path):
            print('skip', job, flush=True)
            continue
        r = run(name, arm, int(seed))
        tmp = path + '.tmp'
        json.dump(r, open(tmp, 'w'), indent=1)
        os.replace(tmp, path)
        print(f"{job}  best F1={r['test_best']['macro_f1']:.4f} last={r['test_last']['macro_f1']:.4f} "
              f"sigma={r.get('noise_multiplier')} eps={r.get('eps_spent')} {r['train_time_sec']:.0f}s", flush=True)
