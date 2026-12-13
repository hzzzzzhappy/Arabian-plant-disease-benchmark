"""Resumable, shardable Uni-Mol3 encoding of natural products.

Reuses unimol3_features.UniMol3FeatureExtractor unchanged (same checkpoints, same 3D-SMILES pipeline, same
256-d T5 first-token readout as the drug features). One molecule never stops the run: structure exclusions
are recorded with their reason, unexpected errors are recorded as 'error' and the loop goes on.

  encode  --shard K --nshard N     encode every N-th record starting at K; progress is saved every --save-every
                                   molecules and the run resumes from its own files if restarted
  merge                            join all shards into np_unimol3.npz (arrays ik1, emb) + np_unimol3_coverage.csv
"""
import argparse, csv, json, signal, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import unimol3_features as U


def atomic_npz(path, **arrays):
    tmp = path.with_suffix('.tmp.npz'); np.savez(tmp, **arrays); tmp.replace(path)


def encode(a):
    root = U.ROOT; out = U.local_path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    recs = U.read_records(U.local_path(a.input))
    if a.limit: recs = recs[:a.limit]
    recs = recs[a.shard::a.nshard]
    f_npz, f_st = out / f'shard{a.shard}of{a.nshard}.npz', out / f'shard{a.shard}of{a.nshard}.status.json'
    vecs, status = {}, {}
    if f_npz.exists() and f_st.exists():
        z = np.load(f_npz); vecs = {i: v for i, v in zip(z['ids'].tolist(), z['features'])}
        status = json.loads(f_st.read_text()); print(f'resume: {len(status)} done', flush=True)
    skip = set()                                    # ids finished by shard files from an earlier shard layout
    for f in out.glob('shard*.status.json'):
        if f != f_st: skip |= set(json.loads(f.read_text()))
    print(f'to do: {sum(r["drug_id"] not in status and r["drug_id"] not in skip for r in recs)} of {len(recs)}', flush=True)
    ext = U.UniMol3FeatureExtractor(a.weights, a.device, a.seed, a.max_atoms, a.max_tokens, 256)

    import torch; torch.set_num_threads(a.threads)

    def save():
        ids = list(vecs)
        atomic_npz(f_npz, ids=np.asarray(ids), features=np.stack([vecs[i] for i in ids]).astype(np.float32) if ids else np.zeros((0, 256), np.float32))
        tmp = f_st.with_suffix('.tmp'); tmp.write_text(json.dumps(status)); tmp.replace(f_st)

    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))      # `timeout N` => save progress and leave cleanly
    t0 = time.time(); n_new = 0
    for rec in recs:
        if stop: break
        i = rec['drug_id']
        if i in status or i in skip: continue
        try:
            v, d = ext.encode(rec['smiles']); vecs[i] = v
            status[i] = dict(status='encoded', heavy_atoms=d['heavy_atoms'], input_tokens=d['input_tokens'], geometry=d['geometry'])
        except U.DrugEncodingError as e:
            status[i] = dict(status='excluded', reason=str(e))
        except Exception as e:                       # anything unexpected: record and go on
            status[i] = dict(status='error', reason=f'{type(e).__name__}: {str(e)[:150]}')
        n_new += 1
        if n_new % a.save_every == 0:
            save(); print(f'[{time.time()-t0:7.0f}s] {len(status)}/{len(recs)} encoded={len(vecs)} '
                          f'{n_new/(time.time()-t0):.2f} mol/s', flush=True)
    save(); print(f'done shard {a.shard}/{a.nshard}: {len(status)} records, encoded {len(vecs)}', flush=True)


def merge(a):
    out = U.local_path(a.out_dir); ids, feats, cov = [], [], []
    for f in sorted(out.glob('shard*.npz')):
        z = np.load(f); ids += z['ids'].tolist(); feats.append(z['features'])
        st = json.loads(f.with_suffix('.status.json').read_text())
        cov += [dict(ik1=k, **{c: v.get(c, '') for c in ('status', 'reason', 'heavy_atoms', 'input_tokens', 'geometry')}) for k, v in st.items()]
    emb = np.concatenate(feats).astype(np.float32)
    first = {}
    for r, i in enumerate(ids): first.setdefault(i, r)
    keep = sorted(first.values()); ids = [ids[r] for r in keep]; emb = emb[keep]
    seen = set(); cov = [c for c in cov if not (c['ik1'] in seen or seen.add(c['ik1']))]
    assert len(set(ids)) == len(ids) and np.isfinite(emb).all()
    np.savez(out / 'np_unimol3.npz', ik1=np.asarray(ids), emb=emb)
    with open(out / 'np_unimol3_coverage.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['ik1', 'status', 'reason', 'heavy_atoms', 'input_tokens', 'geometry']); w.writeheader(); w.writerows(cov)
    n = {s: sum(c['status'] == s for c in cov) for s in ('encoded', 'excluded', 'error')}
    print('merged', emb.shape, n)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['encode', 'merge'])
    p.add_argument('--input', default='data/np_structures.json'); p.add_argument('--out-dir', default='data/features/np_unimol3')
    p.add_argument('--weights', default='weights/unimol3'); p.add_argument('--device', default='cuda'); p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-atoms', type=int, default=512); p.add_argument('--max-tokens', type=int, default=400)
    p.add_argument('--shard', type=int, default=0); p.add_argument('--nshard', type=int, default=1)
    p.add_argument('--threads', type=int, default=1); p.add_argument('--save-every', type=int, default=200); p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    encode(a) if a.command == 'encode' else merge(a)
