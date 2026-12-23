# 1. Cleans all nine N-BaIoT devices (CPU, free tier).
# Drops the 10 HH_jit mean/variance columns that hold capture timestamps, removes duplicates, saves small files to Drive.
# Safe to re-run after a disconnect: finished devices are skipped.
import os, json, time, glob, shutil, subprocess, zipfile
import numpy as np, pandas as pd

if not os.path.isdir('/content/drive/MyDrive'):
    from google.colab import drive
    drive.mount('/content/drive')
RESEARCH = '/content/drive/MyDrive/Research'
OUT = RESEARCH + '/dp_iot_clean/nbaiot'
WORK = '/content/nbaiot_work'
os.makedirs(OUT, exist_ok=True); os.makedirs(WORK, exist_ok=True)
URL = 'https://archive.ics.uci.edu/static/public/442/detection+of+iot+botnet+attacks+n+baiot.zip'
CLASSES = ['benign'] + ['gafgyt_' + s for s in ('combo', 'junk', 'scan', 'tcp', 'udp')] + \
          ['mirai_' + s for s in ('ack', 'scan', 'syn', 'udp', 'udpplain')]
CAP_BENIGN, CAP_ATTACK, SEED, PART = 20000, 2000, 42, 7_000_000
T0 = time.time()


def write_json(path, obj):
    with open(path + '.tmp', 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(path + '.tmp', path)


# ---- 1. the raw archive: reuse a copy on Drive if there is one, else download it to the Colab disk
ZIP = WORK + '/nbaiot.zip'
old = RESEARCH + '/DP_IoT_Sweep_STI2026/data/raw/nbaiot_master.zip'
if os.path.exists(old) and zipfile.is_zipfile(old):
    ZIP = old
    print('Using the archive already on Drive')
elif not (os.path.exists(ZIP) and zipfile.is_zipfile(ZIP)):
    print('Downloading N-BaIoT from UCI ...')
    subprocess.run(['wget', '-q', '--tries=5', '--timeout=60', '-O', ZIP, URL])
    if not zipfile.is_zipfile(ZIP):
        raise RuntimeError('Download failed or incomplete. Run this cell again.')
print(f'Archive: {os.path.getsize(ZIP) / 1e6:.0f} MB, {(time.time() - T0) / 60:.1f} min')

if shutil.which('unar') is None:
    subprocess.run('apt-get update -qq; apt-get install -y -qq unar', shell=True, capture_output=True)
assert shutil.which('unar'), 'unar did not install. Run this cell again.'

zf = zipfile.ZipFile(ZIP)
names = [n for n in zf.namelist() if not n.endswith('/') and '__MACOSX' not in n]
devices = sorted({n.split('/')[-2] for n in names if n.endswith('/benign_traffic.csv')})
print(len(devices), 'devices:', devices)
assert len(devices) == 9, 'Expected nine devices. Paste this output.'


def class_of(path):
    p = path.replace('\\', '/').lower()
    stem = os.path.splitext(os.path.basename(p))[0]
    if stem == 'benign_traffic':
        return 'benign'
    fam = 'gafgyt' if '/gafgyt' in p else 'mirai' if '/mirai' in p else None
    c = f'{fam}_{stem}'
    return c if c in CLASSES else None


# ---- 2. one device at a time
def process(dev):
    tmp = os.path.join(WORK, 'tmp'); shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    for n in names:
        if f'/{dev}/' in '/' + n:
            dst = os.path.join(tmp, os.path.basename(n))
            with zf.open(n) as a, open(dst, 'wb') as b:
                shutil.copyfileobj(a, b, 1 << 20)
            if dst.lower().endswith('.rar'):
                fam = 'gafgyt' if 'gafgyt' in n.lower() else 'mirai'
                r = subprocess.run(['unar', '-q', '-f', '-o', os.path.join(tmp, fam), dst], capture_output=True, text=True)
                assert r.returncode == 0, (dst, r.stdout[-300:], r.stderr[-300:])
                os.remove(dst)
    files = {}
    for p in glob.glob(tmp + '/**/*.csv', recursive=True):
        c = class_of(p[len(tmp):])
        assert c is not None and c not in files, f'unexpected file {p}'
        files[c] = p
    rng, frames, info, cols, keep = np.random.default_rng(SEED), [], {}, None, None
    for c in CLASSES:
        if c not in files:
            continue
        df = pd.read_csv(files[c])
        if cols is None:
            cols = list(df.columns)
            leak = [x for x in cols if x.startswith('HH_jit') and x.endswith(('mean', 'variance'))]
            keep = [x for x in cols if x not in leak]
            assert len(cols) == 115 and len(leak) == 10, (len(cols), leak)
        assert list(df.columns) == cols, f'columns differ in {c}'
        n_raw = len(df)
        nan = int(df.isna().any(axis=1).sum())
        pos = np.arange(n_raw)
        if nan:
            ok = ~df.isna().any(axis=1).to_numpy(); df, pos = df[ok], pos[ok]
        epoch = ((df >= 1.4e9) & (df <= 1.6e9)).mean()             # which columns hold Unix times from 2014-2020?
        j = df['HH_jit_L0.1_mean'].to_numpy(); j = j[(j > 1.4e9) & (j < 1.6e9)]
        dup_all = int(pd.util.hash_pandas_object(df, index=False).duplicated().sum())
        X = df[keep].to_numpy(np.float32) + 0.0
        h = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()
        u, first, cnt = np.unique(h, return_index=True, return_counts=True)
        o = np.argsort(first); u, first, cnt = u[o], first[o], cnt[o]
        frames.append((c, X[first], pos[first], cnt, u))
        info[c] = dict(raw=n_raw, nan_rows=nan, duplicates_115=dup_all, unique_105=len(u),
                       timestamp_share=round(len(j) / max(len(df), 1), 4),
                       time_median=str(pd.to_datetime(np.median(j), unit='s'))[:19] if len(j) else None,
                       epoch_columns_kept={k: round(float(v), 4) for k, v in epoch.items() if v > 0.001 and k in keep})
        del df, X
    allh = np.concatenate([f[4] for f in frames])                   # same feature row under two labels?
    lab = np.concatenate([[f[0]] * len(f[4]) for f in frames])
    g = pd.DataFrame({'h': allh, 'c': lab}).groupby('h').c.agg(['nunique', lambda s: '|'.join(sorted(set(s)))])
    g.columns = ['n', 'pair']; bad = g[g.n > 1]
    conflicts = bad.pair.value_counts().to_dict(); badset = bad.index.to_numpy()
    Xs, ys, ps, ms, cs = [], [], [], [], []
    for c, X, p, m, u in frames:
        cap = CAP_BENIGN if c == 'benign' else CAP_ATTACK
        k = np.sort(rng.choice(len(X), cap, replace=False)) if len(X) > cap else np.arange(len(X))
        Xs.append(X[k]); ps.append(p[k]); ms.append(m[k]); cs.append(np.isin(u[k], badset))
        ys.append(np.full(len(k), CLASSES.index(c), np.int64)); info[c]['saved'] = len(k)
    path = os.path.join(WORK, dev + '.npz')
    np.savez_compressed(path, X=np.concatenate(Xs), y=np.concatenate(ys), pos=np.concatenate(ps),
                        mult=np.concatenate(ms), conflict=np.concatenate(cs))
    data = open(path, 'rb').read()
    for q in glob.glob(f'{OUT}/{dev}.npz.part*'):
        os.remove(q)
    parts = [data[i:i + PART] for i in range(0, len(data), PART)]
    for i, b in enumerate(parts):
        open(f'{OUT}/{dev}.npz.part{i}', 'wb').write(b)
    import hashlib
    write_json(f'{OUT}/{dev}.json', dict(device=dev, classes=CLASSES, feature_cols=keep, dropped=leak, per_class=info,
               label_conflicts=conflicts, parts=len(parts), bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
               caps=[CAP_BENIGN, CAP_ATTACK], seed=SEED))
    shutil.rmtree(tmp, ignore_errors=True); os.remove(path)


for i, dev in enumerate(devices, 1):
    if not os.path.exists(f'{OUT}/{dev}.json'):
        t = time.time(); process(dev); print(f'[{i}/9] {dev} done in {(time.time() - t) / 60:.1f} min', flush=True)
    else:
        print(f'[{i}/9] {dev} already done')

# ---- 3. what to paste back
print('\n' + '=' * 100)
total = 0
for dev in devices:
    r = json.load(open(f'{OUT}/{dev}.json')); total += r['bytes']
    print(f"\n{dev}: {r['parts']} part(s), {r['bytes'] / 1e6:.1f} MB | same row under two labels: {r['label_conflicts'] or 'none'}")
    print(f"  {'class':15}{'raw':>9}{'dup(115)':>10}{'unique(105)':>12}{'saved':>7}{'timestamps':>11}  median capture time")
    for c, v in r['per_class'].items():
        print(f"  {c:15}{v['raw']:>9}{v['duplicates_115']:>10}{v['unique_105']:>12}{v['saved']:>7}{v['timestamp_share']:>11.1%}  "
              f"{v['time_median'] or '-'}{'  KEPT COLUMNS WITH TIMES: ' + str(v['epoch_columns_kept']) if v['epoch_columns_kept'] else ''}")
print(f'\nSaved {total / 1e6:.1f} MB in {OUT}\nCELL 1 FINISHED in {(time.time() - T0) / 60:.1f} min')
