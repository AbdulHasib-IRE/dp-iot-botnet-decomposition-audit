"""Joins the cleaned files of scripts 1 to 3 into bundle.npz and dp_data_1..3.npz with the exact 60/20/20 split of the study.
splits.npz holds, for every kept row, the first 8 bytes of a BLAKE2b hash of its float32 features, its class index and its part
(0 training, 1 validation, 2 test), in the order used by every run. Rows of cleaned files that are not in splits.npz (classes with
fewer than 500 distinct rows, 'Attempted' classes) are left out. Set CLEAN_DIR to the folder with the cleaned .npz files (joined
from their .part files) and CICIOT_DIR to the CICIoT2023 arrays X_{train,val,test}.npy and scaler_stats.json of
DP_IoT_Sweep_JOURNAL2026.ipynb."""
import glob, hashlib, json, os, sys
import numpy as np
CLEAN, CICIOT = os.environ.get('CLEAN_DIR', 'clean'), os.environ.get('CICIOT_DIR', 'ciciot2023')
S = np.load('splits.npz'); META = json.load(open('bundle_meta.json'))
FILES = {'NB_Danmini': 'Danmini', 'NB_Ecobee': 'Ecobee', 'NB_Ennio': 'Ennio', 'NB_Philips': 'Philips', 'NB_PT737E': '737E', 'NB_PT838': '838', 'NB_Samsung': 'Samsung', 'NB_XCS1002': '1002', 'NB_XCS1003': '1003',
         'RT_IoT2022': 'RT_IoT2022', 'UNSW_NB15': 'UNSW_NB15', 'CICIDS2017': 'CICIDS2017_improved', 'DIAD2024': 'DIAD', 'CICIDS2017_orig': 'CICIDS2017'}
PARTS = [['NB_Danmini', 'NB_Ecobee', 'NB_Ennio', 'NB_Philips', 'NB_Samsung'], ['NB_PT737E', 'NB_PT838', 'NB_XCS1002', 'NB_XCS1003'], ['CICIDS2017', 'CICIDS2017_orig', 'CICIoT2023', 'DIAD2024', 'RT_IoT2022', 'UNSW_NB15']]
rowhash = lambda X: np.array([int.from_bytes(hashlib.blake2b(r.tobytes(), digest_size=8).digest(), 'little') for r in np.ascontiguousarray(X, '<f4')], dtype=np.uint64)

def cleaned(n):
    if n == 'CICIoT2023':
        st = json.load(open(f'{CICIOT}/scaler_stats.json')); c = st['feature_cols']; k = np.array([not ('HH_jit' in q and q.endswith(('mean', 'variance'))) for q in c])
        return np.concatenate([(np.load(f'{CICIOT}/X_{s}.npy')[:, k].astype(float) * np.array(st['std'])[k] + np.array(st['mean'])[k]).astype(np.float32) for s in ('train', 'val', 'test')]) + 0.0
    f = sorted((q for q in glob.glob(f'{CLEAN}/*.npz') if FILES[n] in os.path.basename(q)), key=len); assert f, f'no cleaned file for {n} in {CLEAN}'
    return np.load(f[0])['X'].astype(np.float32) + 0.0

if __name__ == '__main__':
    Z = {}
    for n in (sys.argv[1:] or META):
        X = cleaned(n); h = rowhash(X); o = np.argsort(h); i = np.searchsorted(h[o], S[n + '|hash']); i = o[np.minimum(i, len(o) - 1)]
        missing = int((h[i] != S[n + '|hash']).sum()); assert missing == 0, f'{n}: {missing} of {len(i)} rows were not found in the cleaned file'
        Z[n + '|X'], Z[n + '|y'], Z[n + '|s'] = X[i], S[n + '|y'], S[n + '|split']; assert list(Z[n + '|X'].shape) == META[n]['shape']; print(n, Z[n + '|X'].shape, 'rebuilt')
    np.savez_compressed('bundle.npz', **Z)
    for q, p in enumerate(PARTS, 1): np.savez_compressed(f'dp_data_{q}.npz', **{f'{n}|{t}': Z[f'{n}|{t}'] for n in p if n + '|X' in Z for t in 'Xys'})
