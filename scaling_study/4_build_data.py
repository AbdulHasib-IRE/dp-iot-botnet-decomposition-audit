"""Joins the cleaned files of scripts 1 to 3 into bundle.npz and dp_data_1..3.npz with the exact 60/20/20 split of the study.
splits.npz holds, for every kept row, the first 8 bytes of a BLAKE2b hash of its float32 features, its class index and its part
(0 training, 1 validation, 2 test), in the order used by every run. Rows of cleaned files that are not in splits.npz (classes with
fewer than 500 distinct rows, 'Attempted' classes) are left out. Set CLEAN_DIR to the folder with the cleaned .npz files (joined
from their .part files) and the .json files written next to them, and CICIOT_DIR to the CICIoT2023 arrays X_{train,val,test}.npy and scaler_stats.json of
DP_IoT_Sweep_JOURNAL2026.ipynb."""
import ast, glob, hashlib, json, os, sys
import numpy as np
CLEAN, CICIOT = os.environ.get('CLEAN_DIR', 'clean'), os.environ.get('CICIOT_DIR', 'ciciot2023')
S = {**np.load('splits.npz'), **np.load('splits_unsw10.npz')}; META = json.load(open('bundle_meta.json')); META['UNSW10'] = dict(shape=[len(S['UNSW10|y']), 68])
FILES = {'NB_Danmini': 'Danmini', 'NB_Ecobee': 'Ecobee', 'NB_Ennio': 'Ennio', 'NB_Philips': 'Philips', 'NB_PT737E': '737E', 'NB_PT838': '838', 'NB_Samsung': 'Samsung', 'NB_XCS1002': '1002', 'NB_XCS1003': '1003',
         'RT_IoT2022': 'RT_IoT2022', 'UNSW_NB15': 'UNSW_NB15', 'UNSW10': 'UNSW_NB15', 'CICIDS2017': 'CICIDS2017_improved', 'DIAD2024': 'DIAD', 'CICIDS2017_orig': 'CICIDS2017'}
PARTS = [['NB_Danmini', 'NB_Ecobee', 'NB_Ennio', 'NB_Philips', 'NB_Samsung'], ['NB_PT737E', 'NB_PT838', 'NB_XCS1002', 'NB_XCS1003'], ['CICIDS2017', 'CICIDS2017_orig', 'CICIoT2023', 'DIAD2024', 'RT_IoT2022', 'UNSW_NB15']]
rowhash = lambda X: np.array([int.from_bytes(hashlib.blake2b(r.tobytes(), digest_size=8).digest(), 'little') for r in np.ascontiguousarray(X, '<f4')], dtype=np.uint64)

OH = json.load(open('onehot_features.json')); OH['UNSW10'] = OH['UNSW_NB15']
def onehot(X, n, j):
    """turns the coded categorical columns of RT-IoT2022 and UNSW-NB15 into the one-hot columns of the study; rare values share 'other'"""
    C, fc, names = j['cats'], j['feature_cols'], OH[n]; C = ast.literal_eval(C) if isinstance(C, str) else C; F = np.zeros((len(X), len(names)), np.float32)
    for k, f in enumerate(names):
        c, _, v = f.partition('=')
        if not _: F[:, k] = X[:, fc.index(f)]; continue
        col, L = X[:, fc.index(c)].astype(int), C[c]
        F[:, k] = ~np.isin(col, [L.index(g.split('=', 1)[1]) for g in names if g.startswith(c + '=') and g != c + '=other']) if v == 'other' else col == L.index(v)
    return F

def cleaned(n):
    if n == 'CICIoT2023':
        st = json.load(open(f'{CICIOT}/scaler_stats.json')); c = st['feature_cols']; k = np.array([not ('HH_jit' in q and q.endswith(('mean', 'variance'))) for q in c])
        return np.concatenate([(np.load(f'{CICIOT}/X_{s}.npy')[:, k].astype(float) * np.array(st['std'])[k] + np.array(st['mean'])[k]).astype(np.float32) for s in ('train', 'val', 'test')]) + 0.0
    f = sorted((q for q in glob.glob(f'{CLEAN}/*.npz') if FILES[n] in os.path.basename(q)), key=len); assert f, f'no cleaned file for {n} in {CLEAN}'
    X = np.load(f[0])['X'].astype(np.float32) + 0.0; return onehot(X, n, json.load(open(f[0][:-4] + '.json'))) if n in OH else X

if __name__ == '__main__':
    Z = {}
    for n in (sys.argv[1:] or META):   # UNSW10 is UNSW-NB15 with its three rare classes; it goes to unsw10.npz
        X = cleaned(n); h = rowhash(X); o = np.argsort(h); i = np.searchsorted(h[o], S[n + '|hash']); i = o[np.minimum(i, len(o) - 1)]
        missing = int((h[i] != S[n + '|hash']).sum()); assert missing == 0, f'{n}: {missing} of {len(i)} rows were not found in the cleaned file'
        Z[n + '|X'], Z[n + '|y'], Z[n + '|s'] = X[i], S[n + '|y'], S[n + '|split']; assert list(Z[n + '|X'].shape) == META[n]['shape']; print(n, Z[n + '|X'].shape, 'rebuilt')
    if 'UNSW10|X' in Z: np.savez_compressed('unsw10.npz', X=Z.pop('UNSW10|X'), y=Z.pop('UNSW10|y'), s=Z.pop('UNSW10|s'))
    if Z: np.savez_compressed('bundle.npz', **Z)
    for q, p in enumerate(PARTS if Z else [], 1): np.savez_compressed(f'dp_data_{q}.npz', **{f'{n}|{t}': Z[f'{n}|{t}'] for n in p if n + '|X' in Z for t in 'Xys'})
