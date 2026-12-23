# 3. Cleans CIC IoT-DIAD 2024 and CICIDS2017, read as parquet tables with a label column (converted by the notebooks of github.com/AbdulHasib-IRE/nids-dedup and crosssilo-fl-ids). CPU runtime. Safe to run again.
import os, io, gc, json, time, glob, hashlib, subprocess
import numpy as np, pandas as pd, pyarrow.parquet as pq
T0 = time.time()
MY = '/content/drive/MyDrive'
if not os.path.isdir(MY):
    from google.colab import drive
    drive.mount('/content/drive')
OUT = f'{MY}/dp_iot_clean/other'
os.makedirs(OUT, exist_ok=True)
PART, CAP_BENIGN, CAP_ATTACK = 7_000_000, 30_000, 4_000
META = {'y', 'prov', 'rowhash', 'rowhash_port', 'ts', 'label', 'attack', 'class', 'day', 'split'}
IDS = {'flowid', 'srcip', 'dstip', 'sourceip', 'destinationip', 'srcport', 'dstport', 'sourceport', 'destinationport', 'timestamp', 'id', 'unnamed:0', 'index'}
key = lambda c: str(c).lower().replace(' ', '').replace('_', '')

def is_time(a):
    """share of values that look like a Unix time in seconds, milliseconds or microseconds (2014 to 2027)"""
    a = a[np.isfinite(a)]
    return 0.0 if not len(a) else max(float(((a > 1.4e9 * k) & (a < 1.8e9 * k)).mean()) for k in (1.0, 1e3, 1e6))

def build(name, files, label, benign):
    if os.path.exists(f'{OUT}/{name}.json'):
        print(f'\n{name}: already saved, skipped'); return show(json.load(open(f'{OUT}/{name}.json')))
    t = time.time()
    # pass 1: columns, and any column that holds a clock time
    cols, clock = None, {}
    for f in files:
        b = next(pq.ParquetFile(f).iter_batches(batch_size=50_000), None)
        if b is None or not b.num_rows: continue
        d = b.to_pandas()
        c = [x for x in d.columns if x.lower() not in META and key(x) not in IDS and x != label and pd.api.types.is_numeric_dtype(d[x])]
        cols = c if cols is None else [x for x in cols if x in c]
        for x in c:
            s = is_time(d[x].to_numpy(np.float64))
            if s > 0.0005: clock[x] = max(s, clock.get(x, 0))
    feats = [c for c in cols if c not in clock]
    # pass 2: one pass over every row; the hash of a pattern decides which distinct patterns are kept, so the sample is random and has no repeats
    H, Y, keepX, keepH, keepP, names, raw, bad = [], [], {}, {}, {}, {}, {}, 0
    for i, f in enumerate(files):
        d = pd.read_parquet(f, columns=[label] + feats)
        if not len(d): continue
        X = d[feats].to_numpy(np.float32) + 0.0
        yy = d[label].astype(str).str.strip().to_numpy(); del d
        ok = np.isfinite(X).all(1); bad += int((~ok).sum()); X, yy, pos = X[ok], yy[ok], np.flatnonzero(ok)
        h = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy(np.uint64)
        yi = np.empty(len(yy), np.int16)
        for c in np.unique(yy):
            k = names.setdefault(c, len(names)); m = yy == c; yi[m] = k; raw[c] = raw.get(c, 0) + int(m.sum())
            cap = 2 * (CAP_BENIGN if c.lower() in benign else CAP_ATTACK)
            hh, ix = np.unique(h[m], return_index=True); hh, ix = hh[:cap], np.flatnonzero(m)[ix[:cap]]
            A = np.concatenate([keepH.get(c, np.empty(0, np.uint64)), hh]); B = np.concatenate([keepX.get(c, np.empty((0, len(feats)), np.float32)), X[ix]])
            P = np.concatenate([keepP.get(c, np.empty((0, 2), np.int64)), np.stack([np.full(len(ix), i), pos[ix]], 1)])
            u, j = np.unique(A, return_index=True); j = j[:cap]; keepH[c], keepX[c], keepP[c] = A[j], B[j], P[j]
        H.append(h); Y.append(yi); del X, h; gc.collect()
        if (i + 1) % 20 == 0 or i + 1 == len(files): print(f'  {name}: {i+1}/{len(files)} files, {time.time()-t:.0f} s', flush=True)
    H, Y = np.concatenate(H), np.concatenate(Y)
    o = np.lexsort((Y, H)); H, Y = H[o], Y[o]
    new = np.r_[True, (H[1:] != H[:-1]) | (Y[1:] != Y[:-1])]; H, Y = H[new], Y[new]          # distinct (pattern, class) pairs
    two = np.unique(H[1:][H[1:] == H[:-1]])                                                  # patterns that carry two labels
    uniq = np.bincount(Y, minlength=len(names)); amb = np.bincount(Y[np.isin(H, two)], minlength=len(names)); del H, Y; gc.collect()
    classes = sorted(names, key=lambda c: (c.lower() not in benign, c)); XX, yy, pp = [], [], []
    for k, c in enumerate(classes):
        m = np.flatnonzero(~np.isin(keepH[c], two))[:CAP_BENIGN if c.lower() in benign else CAP_ATTACK]
        XX.append(keepX[c][m]); yy.append(np.full(len(m), k, np.int16)); pp.append(keepP[c][m])
    yy = np.concatenate(yy); b = io.BytesIO(); np.savez_compressed(b, X=np.concatenate(XX), y=yy, src=np.concatenate(pp)); b = b.getvalue()
    n = 0
    for s in range(0, len(b), PART):
        open(f'{OUT}/{name}.npz.part{n}', 'wb').write(b[s:s + PART]); n += 1
    info = dict(name=name, classes=classes, benign=[c for c in classes if c.lower() in benign], feature_cols=feats, clock_cols={k: round(v, 4) for k, v in clock.items()},
                rows_raw=int(sum(raw.values()) + bad), rows_not_finite=bad, files=[os.path.basename(f) for f in files], parts=n, bytes=len(b), sha256=hashlib.sha256(b).hexdigest(),
                caps=[CAP_BENIGN, CAP_ATTACK], per_class={c: dict(raw=raw[c], unique=int(uniq[names[c]]), two_label=int(amb[names[c]]), saved=int((yy == k).sum())) for k, c in enumerate(classes)})
    json.dump(info, open(f'{OUT}/{name}.json', 'w'), indent=1)
    print(f'  {name} done in {(time.time()-t)/60:.1f} min'); show(info)

def show(j):
    print(f"\n{j['name']}: {j['parts']} part(s), {j['bytes']/1e6:.1f} MB | raw rows {j['rows_raw']} | removed for missing/infinite {j['rows_not_finite']} | {len(j['feature_cols'])} features")
    print('  columns removed because they hold clock times:', j['clock_cols'] or 'none')
    print(f"  {'class':30}{'raw':>11}{'unique':>11}{'two-label':>11}{'saved':>8}")
    for c, r in j['per_class'].items(): print(f"  {c:30}{r['raw']:>11}{r['unique']:>11}{r['two_label']:>11}{r['saved']:>8}")

BEN = {'benign', 'normal', 'benigntraffic'}
C2 = f'{MY}/NIDS_Contamination/canon_v2'
for name, folder in (('CICIDS2017', 'cicids2017'), ('CIC_IoT_DIAD_2024', 'cic_diad')):
    fs = sorted(glob.glob(f'{C2}/{folder}/*.parquet'))
    print(f'\n{name}: {len(fs)} files found', flush=True)
    if fs: build(name, fs, 'y', BEN)
    else: print('  NOT FOUND. Paste this:', os.listdir(f'{MY}/NIDS_Contamination')[:40] if os.path.isdir(f'{MY}/NIDS_Contamination') else 'folder NIDS_Contamination is not in this Drive')

# the corrected-label version of CICIDS2017, if this Drive has it
try:
    imp = [f for f in subprocess.run(['find', MY, '-name', 'cicids2017_improved.parquet'], capture_output=True, text=True).stdout.split('\n') if f]
    print('\nCICIDS2017 improved:', imp[:2] or 'not found')
    if imp:
        s = pq.ParquetFile(imp[0]).schema_arrow; print('  columns:', len(s.names), s.names[:6], '...', s.names[-6:])
        lab = next((c for c in s.names if c in ('y', 'label', 'Label', 'attack', 'Attack', 'class')), None)
        print('  label column:', lab)
        if lab: build('CICIDS2017_improved', imp[:1], lab, BEN)
except Exception as e:
    print('  improved version skipped:', type(e).__name__, str(e)[:300])
print(f'\nSaved in {OUT}\nCELL 3 FINISHED in {(time.time() - T0) / 60:.1f} min')
