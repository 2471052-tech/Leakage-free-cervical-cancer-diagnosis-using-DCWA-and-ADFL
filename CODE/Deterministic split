IMG_EXT = {'.bmp', '.png', '.jpg', '.jpeg', '.tif', '.tiff'}
MANIFEST = SPLIT_DIR / 'split_manifest.csv'

def sha256_file(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(buf)
            if not b: break
            h.update(b)
    return h.hexdigest()

def build_manifest():
    rows = []
    for p in sorted(q for q in DATA.rglob('*') if q.suffix.lower() in IMG_EXT):
        rel = p.relative_to(DATA).as_posix()
        cls = [c for c in CLASSES if c.lower() in rel.lower()]
        if len(cls) != 1: raise ValueError(f'cannot infer class for {rel}')
        cls = cls[0]
        rows.append(dict(path=rel, **{'class': cls}, label=CLASSES.index(cls),
                         group=f"{cls}|{Path(rel).stem.split('_')[0]}", sha256=sha256_file(p)))
    df = pd.DataFrame(rows).sort_values('path').reset_index(drop=True)

    rng, split = np.random.RandomState(SEED), {}
    for cls in CLASSES:
        sizes = df[df['class'] == cls].groupby('group').size().sort_index()
        order = list(sizes.index); rng.shuffle(order)
        total, acc = sizes.sum(), 0
        for g in order:
            f = acc / total
            split[g] = 'train' if f < 0.70 else ('val' if f < 0.85 else 'test')
            acc += sizes[g]
    df['split'] = df['group'].map(split)
    return df

if MANIFEST.exists():
    df = pd.read_csv(MANIFEST); print('loaded frozen split')
else:
    df = build_manifest(); df.to_csv(MANIFEST, index=False); print('built and froze split')
(SPLIT_DIR / 'split_manifest.sha256').write_text(sha256_file(MANIFEST))

g = {s: set(df[df.split == s].group) for s in ('train', 'val', 'test')}
assert not (g['train'] & g['val']) and not (g['train'] & g['test']) and not (g['val'] & g['test']), 'group leakage'
h = {s: set(df[df.split == s].sha256) for s in ('train', 'val', 'test')}
dups = len(h['train'] & h['test']) + len(h['train'] & h['val']) + len(h['val'] & h['test'])
print('byte-identical images across splits:', dups)
print(pd.crosstab(df['class'], df['split'], margins=True))
print(df.groupby('split').group.nunique().rename('clusters'))

train_df, val_df, test_df = (df[df.split == s].reset_index(drop=True) for s in ('train', 'val', 'test'))
