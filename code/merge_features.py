"""Merge the 10,492 existing Uni-Mol3 vectors with the newly encoded ones -> data/np_unimol3_v44.npz,
and report coverage against the v4.4 compound table."""
import numpy as np, pandas as pd, sys
from pathlib import Path
P = Path(__file__).resolve().parents[1]
old = np.load(P / 'data/np_unimol3_existing.npz', allow_pickle=True)
newf = P / 'data/features/np_unimol3/np_unimol3.npz'
new = np.load(newf, allow_pickle=True)
d = dict(zip(old['ik1'].tolist(), old['emb']))
n_over = sum(k in d for k in new['ik1'].tolist())
for k, v in zip(new['ik1'].tolist(), new['emb']): d.setdefault(k, v)
ids = sorted(d); emb = np.stack([d[k] for k in ids]).astype(np.float32)
assert np.isfinite(emb).all() and emb.shape[1] == 256
np.savez(P / 'data/np_unimol3_v44.npz', ik1=np.asarray(ids), emb=emb)
print('existing', len(old['ik1']), '+ new', len(new['ik1']), '(overlap %d)' % n_over, '-> merged', emb.shape)
cov = P / 'data/features/np_unimol3/np_unimol3_coverage.csv'
if cov.exists():
    c = pd.read_csv(cov); print(c.status.value_counts().to_dict())
