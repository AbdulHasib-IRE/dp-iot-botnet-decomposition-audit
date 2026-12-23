# 2. Cleans UNSW-NB15 (from your Drive) and RT-IoT2022 (from UCI). CPU runtime. Safe to run again.
import os, io, json, time, glob, hashlib, zipfile, subprocess, urllib.request
import numpy as np, pandas as pd
T0 = time.time()
MY = '/content/drive/MyDrive'
if not os.path.isdir(MY):
    from google.colab import drive
    drive.mount('/content/drive')
OUT = f'{MY}/dp_iot_clean/other'
os.makedirs(OUT, exist_ok=True)
PART = 7_000_000

def save(name, df, label, drop, cats, benign, official=None):
    """Drop columns, remove repeated rows within a class, flag rows that carry two labels, save in small parts."""
    y_name = df[label].astype(str).str.strip()
    raw = y_name.value_counts()
    feats = [c for c in df.columns if c not in drop and c != label]
    vocab, cols = {}, []
    for c in feats:
        if c in cats:
            s = df[c].astype(str).str.strip()
            vocab[c] = sorted(s.unique())
            cols.append(s.map({v: i for i, v in enumerate(vocab[c])}).to_numpy(np.float64))
        else:
            cols.append(pd.to_numeric(df[c], errors='coerce').to_numpy(np.float64))
    X = np.stack(cols, 1).astype(np.float32) + 0.0
    bad = ~np.isfinite(X)
    bad_cols = {feats[j]: int(bad[:, j].sum()) for j in np.flatnonzero(bad.any(0))}
    keep = ~bad.any(1)
    X, y_name, pos = X[keep], y_name.to_numpy()[keep], np.flatnonzero(keep)
    off = None if official is None else np.asarray(official)[keep]
    classes = sorted(set(y_name), key=lambda c: (c not in benign, c))
    y = np.array([classes.index(c) for c in y_name], np.int16)
    h = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()
    g = pd.DataFrame({'h': h, 'y': y, 'i': np.arange(len(y))})
    if off is not None:
        g['o'] = off
    first = g.groupby(['h', 'y'], sort=False)['i'].agg(['min', 'size']).reset_index().sort_values('min')
    conflict = first.groupby('h')['y'].transform('nunique').to_numpy() > 1
    ix = first['min'].to_numpy()
    arr = dict(X=X[ix], y=y[ix], pos=pos[ix], mult=first['size'].to_numpy(np.int32), conflict=conflict)
    crossed = None
    if off is not None:
        arr['official_train'] = off[ix]
        crossed = int((g.groupby('h')['o'].nunique() > 1).sum())
    b = io.BytesIO(); np.savez_compressed(b, **arr); b = b.getvalue()
    for f in glob.glob(f'{OUT}/{name}.npz.part*'):
        os.remove(f)
    n = 0
    for s in range(0, len(b), PART):
        open(f'{OUT}/{name}.npz.part{n}', 'wb').write(b[s:s + PART]); n += 1
    info = dict(name=name, classes=classes, benign=sorted(benign), feature_cols=feats, cats=vocab, dropped=sorted(drop), rows_raw=int(len(df)),
                rows_not_finite=int((~keep).sum()), not_finite_cols=bad_cols, rows_kept=int(len(ix)), rows_conflict=int(conflict.sum()),
                patterns_in_both_official_files=crossed, parts=n, bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
    json.dump(info, open(f'{OUT}/{name}.json', 'w'), indent=1)
    print(f'\n{name}: {n} part(s), {len(b)/1e6:.1f} MB | raw {len(df)} -> kept {len(ix)} | removed for missing/infinite: {(~keep).sum()} {bad_cols} | two-label rows: {conflict.sum()}'
          + ('' if crossed is None else f' | patterns in both official files: {crossed}'))
    print(f'  {len(feats)} features, categorical: ' + (', '.join(f'{c}={len(v)}' for c, v in vocab.items()) or 'none'))
    print(f"  {'class':28}{'raw':>9}{'unique':>9}{'two-label':>11}")
    for k, c in enumerate(classes):
        m = arr['y'] == k
        print(f'  {c:28}{raw.get(c, 0):>9}{m.sum():>9}{(m & conflict).sum():>11}')

# ---- 1. UNSW-NB15 (the two official files, found by name anywhere in your Drive)
found = subprocess.run(['find', MY, '-name', 'UNSW_NB15_t*ing-set.csv', '-size', '+1M'], capture_output=True, text=True).stdout.split('\n')
tr = [f for f in found if f.endswith('UNSW_NB15_training-set.csv')]
te = [f for f in found if f.endswith('UNSW_NB15_testing-set.csv')]
if not tr or not te:
    print('UNSW-NB15 files NOT FOUND in this Drive. Paste this line in the chat.', found)
else:
    print('Reading', tr[0]); print('Reading', te[0])
    a, b_ = pd.read_csv(tr[0], encoding='utf-8-sig', low_memory=False), pd.read_csv(te[0], encoding='utf-8-sig', low_memory=False)
    print('rows: training-set', len(a), '| testing-set', len(b_))
    df = pd.concat([a, b_], ignore_index=True)
    df['attack_cat'] = df['attack_cat'].astype(str).str.strip()
    save('UNSW_NB15', df, 'attack_cat', {'id', 'label'}, {'proto', 'service', 'state'}, {'Normal'}, np.r_[np.ones(len(a), bool), np.zeros(len(b_), bool)])

# ---- 2. RT-IoT2022 (UCI, about 3 MB)
z = '/content/rt-iot2022.zip'
if not os.path.exists(z):
    urllib.request.urlretrieve('https://archive.ics.uci.edu/static/public/942/rt-iot2022.zip', z + '.tmp'); os.replace(z + '.tmp', z)
with zipfile.ZipFile(z) as f:
    names = [i for i in f.infolist() if not i.is_dir()]
    print('\nIn the RT-IoT2022 archive:', [(i.filename, i.file_size) for i in names])
    big = max(names, key=lambda i: i.file_size)
    df = pd.read_csv(f.open(big), low_memory=False)
df.columns = [str(c).strip() for c in df.columns]
idx = {c for c in df.columns if c.lower().startswith('unnamed') or c.lower() in ('no', 'index')}
ports = {'id.orig_p', 'id.resp_p'} & set(df.columns)      # port numbers can name the attack tool, so they are left out
save('RT_IoT2022', df, 'Attack_type', idx | ports, {'proto', 'service'}, {'MQTT_Publish', 'MQTT', 'Thing_Speak', 'Thing_speak', 'Wipro_bulb', 'Wipro_bulb_Dataset', 'Amazon-Alexa'})
print('left out:', sorted(idx | ports))
print(f'\nCELL 2 FINISHED in {(time.time() - T0) / 60:.1f} min')
