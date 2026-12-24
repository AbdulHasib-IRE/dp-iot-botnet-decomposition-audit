"""Size and single-core time per flow of the compact private network and of the tuned private trees; writes cost.json.
Compile first: gcc -O3 -march=native -ffast-math cost_infer.c -o cost_infer -lm. Needs bundle.npz (script 4) and an idle CPU."""
import json, subprocess, numpy as np
Z = np.load('bundle.npz'); P = json.load(open('trees_best.json')); out = {}
for n in P:
    if n == 'CICIDS2017_orig': continue
    X = Z[n + '|X'][Z[n + '|s'] == 2].astype(np.float32); m = min(3000, len(X)); X[:m].tofile('x.bin'); d = X.shape[1]; k = int(Z[n + '|y'].max()) + 1; T, D = P[n]['T'], P[n]['depth']
    r = [float(q) for q in subprocess.run(['taskset', '-c', '0', './cost_infer', 'x.bin', *map(str, (m, d, k, T, D))], capture_output=True, text=True, check=True).stdout.split()]
    par = d * 64 + 64 + 64 * 32 + 32 + 32 * k + k
    out[n] = dict(d=d, k=k, T=T, depth=D, params=par, net_kb=(par * 4 + 63 * 2 * d) / 1e3, full_kb=(par * 4 + 65536 * 4 * d) / 1e3, tree_kb=T * ((2 ** D - 1) * 5 + 2 ** D * k * 4) / 1e3,
                  net_us=r[0], net_lo=r[1], net_hi=r[2], tree_us=r[3], tree_lo=r[4], tree_hi=r[5]); print(n, out[n])
json.dump(out, open('cost.json', 'w'), indent=1)
