import os, sys, json, time, copy, pickle
import numpy as np, pandas as pd, scipy.sparse as sp, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); NS = PACK + '/data/'; OUTD = os.environ.get('OUTD', PACK + '/results_v44/').rstrip('/') + '/'; os.makedirs(OUTD, exist_ok=True)
FEATS = os.environ.get('FEATS', 'unimol3'); INFER = os.environ.get('INFER', 'none')      # none | tc08 | tc07
SEEDS = [int(s) for s in os.environ.get('SEEDS', '0,1,2').split(',')]; EPOCHS = int(os.environ.get('EPOCHS', '150'))
MODELS = os.environ.get('MODELS', 'MLP,GAT_plantnode,Hyper,Hyper_GAT').split(','); SPLIT = os.environ.get('SPLIT', 'random'); TAG = os.environ.get('TAG', f'{SPLIT}_{FEATS}_{INFER}')
D_HID = int(os.environ.get('D_HID', '128')); torch.set_num_threads(int(os.environ.get('NTHREADS', '2')))
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:5.0f}s]', *a, flush=True)

# ================= graph tensors =================
E = pd.read_csv(NS + 'graph_v44/pathway_graph_v4_4_edges.tsv', sep='\t', dtype=str, keep_default_na=False); V = pd.read_csv(NS + 'graph_v44/pathway_graph_v4_4_nodes.tsv', sep='\t', dtype=str, keep_default_na=False)
for c in ['x_id', 'y_id']: E[c] = E[c].astype(str)
V['node_id'] = V.node_id.astype(str)
ntypes = ['plant', 'np', 'gene', 'pathway', 'disease', 'taxon', 'drug', 'pheno']
tmap = {'plant': 'plant', 'natural_product': 'np', 'gene/protein': 'gene', 'pathway': 'pathway', 'disease': 'disease', 'taxon': 'taxon', 'drug': 'drug', 'effect/phenotype': 'pheno'}
key2idx, node_type = {}, []
def add(t, i):
    k = (t, i)
    if k not in key2idx: key2idx[k] = len(node_type); node_type.append(t)
    return key2idx[k]
for r in V.itertuples():
    t = tmap.get(r.node_type)
    if t is None or t == 'np': continue
    add(t, r.node_id)
ik1_all = set(E[E.x_type == 'natural_product'].x_id.str[:14]) | set(E[E.y_type == 'natural_product'].y_id.str[:14])
for ik in sorted(ik1_all): add('np', ik)
N = len(node_type); node_type = np.array(node_type); log('nodes', N, {t: int((node_type == t).sum()) for t in ntypes})
def nid(t, i): return key2idx.get((t, i))
def ids(df, xt, yt, xcol='x_id', ycol='y_id', xnp=False, ynp=False):
    a = [nid(xt, (i[:14] if xnp else i)) for i in df[xcol]]; b = [nid(yt, (i[:14] if ynp else i)) for i in df[ycol]]
    m = [(u is not None and v is not None) for u, v in zip(a, b)]; return np.array(a, dtype=object)[m].astype(int), np.array(b, dtype=object)[m].astype(int)

A2 = E[E.edge_sublayer == 'A2_LOTUS_literature_occurrence']; pl, npn = ids(A2, 'plant', 'np', ynp=True)
Bm = E[E.edge_layer == 'B_experimental_assay']; bn, bg = ids(Bm, 'np', 'gene', xnp=True)
Ie = E[E.edge_layer == 'I_inferred_similarity']
if INFER == 'tc08': Ie = Ie[pd.to_numeric(Ie.tanimoto, errors='coerce') >= 0.8]
elif INFER == 'none': Ie = Ie.iloc[0:0]
inn, ig = ids(Ie, 'np', 'gene', xnp=True)
gene_ok = set(bg.tolist()) | set(ig.tolist())      # genes that have an NP->gene edge under the chosen evidence setting
P1 = E[E.edge_sublayer == 'P1_gene_pathway_Reactome']; pg, pw = ids(P1, 'gene', 'pathway'); k1 = np.array([g in gene_ok for g in pg], bool); pg, pw = pg[k1], pw[k1]
P2 = E[E.edge_sublayer == 'P2_gene_disease']; dg, dd = ids(P2, 'gene', 'disease'); k2 = np.array([g in gene_ok for g in dg], bool); dg, dd = dg[k2], dd[k2]
D1 = E[E.edge_sublayer == 'D1_NCBI_taxonomy']
d1p = D1[D1.x_type == 'plant']; ptx_p, ptx_t = ids(d1p, 'plant', 'taxon')
d1t = D1[(D1.x_type == 'taxon') & (D1.y_type == 'taxon')]; tt_a, tt_b = ids(d1t, 'taxon', 'taxon')
C1 = E[E.edge_sublayer == 'C1_exact_DrugBank_id']; cn, cd = ids(C1, 'np', 'drug', xnp=True) if (C1.x_type == 'natural_product').all() else (np.array([], int), np.array([], int))
log('A2', len(pl), 'B', len(bn), 'I', len(inn), 'P1', len(pg), 'P2', len(dg), 'D1 plant-taxon', len(ptx_p), 'taxon-taxon', len(tt_a), 'C1', len(cn))
# node-level graph edges (undirected), plant-free version and with plant nodes
def und(a, b): return np.concatenate([a, b]), np.concatenate([b, a])
g_src, g_dst = zip(*[und(a, b) for a, b in [(bn, bg), (inn, ig), (pg, pw), (dg, dd), (tt_a, tt_b), (cn, cd)]])
G0 = (np.concatenate(g_src), np.concatenate(g_dst))
pn_s, pn_d = und(pl, npn); pt_s, pt_d = und(ptx_p, ptx_t)
Gp = (np.concatenate([G0[0], pn_s, pt_s]), np.concatenate([G0[1], pn_d, pt_d]))
def with_loops(G): s = np.concatenate([G[0], np.arange(N)]); d = np.concatenate([G[1], np.arange(N)]); return torch.tensor(s), torch.tensor(d)
G0t, Gpt = with_loops(G0), with_loops(Gp)

# plant hyperedge membership: its compounds + the targets reached through them + its taxa
pl_idx = np.where(node_type == 'plant')[0]; pl_pos = {u: k for k, u in enumerate(pl_idx)}
mem = set()
for p, n in zip(pl, npn): mem.add((pl_pos[p], n))
for p, t in zip(ptx_p, ptx_t): mem.add((pl_pos[p], t))
np_gene = pd.DataFrame({'n': np.concatenate([bn, inn]), 'g': np.concatenate([bg, ig])}).drop_duplicates()
pn_df = pd.DataFrame({'p': [pl_pos[p] for p in pl], 'n': npn}).drop_duplicates()
pg_df = pn_df.merge(np_gene, on='n')[['p', 'g']].drop_duplicates()
for p, g in zip(pg_df.p, pg_df.g): mem.add((p, g))
mem = np.array(sorted(mem)); H_pl = (torch.tensor(mem[:, 0]), torch.tensor(mem[:, 1]))
di_idx = np.where(node_type == 'disease')[0]; di_pos = {u: k for k, u in enumerate(di_idx)}
dm = {(di_pos[d], g) for g, d in zip(dg, dd)} | {(k, u) for k, u in enumerate(di_idx)}
dm = np.array(sorted(dm)); H_di = (torch.tensor(dm[:, 0]), torch.tensor(dm[:, 1]))
log('plants', len(pl_idx), 'diseases', len(di_idx), 'plant hyperedge members', len(mem), 'disease hyperedge members', len(dm))

# ================= features =================
sap = pickle.load(open(NS + 'sapbert_cache.pkl', 'rb')); XS = np.zeros((N, 768), np.float32)
for (t, i), u in key2idx.items():
    if t not in ('plant', 'np'):
        v = sap.get(({'gene': 'gene/protein', 'pheno': 'effect/phenotype'}.get(t, t), i))
        if v is not None: XS[u] = v
if FEATS == 'unimol3':
    z = np.load(NS + 'np_unimol3_v44.npz', allow_pickle=True); fe = dict(zip(z['ik1'], z['emb'])); XN = np.zeros((N, z['emb'].shape[1]), np.float32); got = 0
    for (t, i), u in key2idx.items():
        if t == 'np' and i in fe: XN[u] = fe[i]; got += 1
    log('Uni-Mol3 features for NPs', got, 'of', int((node_type == 'np').sum()))
else:
    z = np.load(NS + 'np_morgan.npz'); fe = dict(zip(z['ik1'], z['bits'])); XN = np.zeros((N, 2048), np.float32); got = 0
    for (t, i), u in key2idx.items():
        if t == 'np' and i in fe: XN[u] = np.unpackbits(fe[i])[:2048]; got += 1
    log('Morgan features for NPs', got, 'of', int((node_type == 'np').sum()))
XS, XN = torch.tensor(XS), torch.tensor(XN)
# plant raw features = mean of its compounds' raw features (used by the MLP and plain-GAT variants)
Pinc = sp.coo_matrix((np.ones(len(pn_df)), (pn_df.p, pn_df.n)), shape=(len(pl_idx), N)).tocsr()
cnt = np.maximum(np.asarray(Pinc.sum(1)), 1); XPl = torch.tensor((Pinc @ XN.numpy()) / cnt, dtype=torch.float32)

# ================= labels =================
L = E[(E.edge_sublayer == 'L1_second_read_confirmed') & (E.y_type == 'disease')]; lp, ld = ids(L, 'plant', 'disease')
pairs = np.unique(np.stack([[pl_pos[p] for p in lp], [di_pos[d] for d in ld]], 1), axis=0)
n_p, n_d = len(pl_idx), len(di_idx); lab_plants = np.unique(pairs[:, 0])
log('label pairs', len(pairs), 'labelled plants', len(lab_plants), 'distinct label diseases', len(np.unique(pairs[:, 1])))

# ================= models =================
def seg_softmax(e, idx, n):
    m = torch.full((n,) + e.shape[1:], -1e30).scatter_reduce(0, idx.view(-1, *([1] * (e.dim() - 1))).expand_as(e), e, 'amax', include_self=True)
    w = torch.exp(e - m[idx]); s = torch.zeros((n,) + e.shape[1:]).index_add_(0, idx, w); return w / (s[idx] + 1e-16)
class GAT(nn.Module):
    def __init__(s, d, heads=4, drop=0.2):
        super().__init__(); s.h, s.c = heads, d // heads; s.W = nn.Linear(d, d, bias=False); s.a1 = nn.Parameter(torch.randn(heads, s.c) * 0.1); s.a2 = nn.Parameter(torch.randn(heads, s.c) * 0.1); s.dp = nn.Dropout(drop); s.ln = nn.LayerNorm(d)
    def forward(s, x, G):
        src, dst = G; h = s.W(x).view(-1, s.h, s.c)
        e = F.leaky_relu((h[src] * s.a1).sum(-1) + (h[dst] * s.a2).sum(-1), 0.2); a = s.dp(seg_softmax(e, dst, x.shape[0]))
        out = torch.zeros_like(h).index_add_(0, dst, a.unsqueeze(-1) * h[src]).reshape(-1, s.h * s.c)
        return s.ln(x + F.elu(out))
class HyperReadout(nn.Module):
    def __init__(s, d):
        super().__init__(); s.k = nn.Linear(d, d); s.q = nn.Parameter(torch.randn(d) * 0.1); s.out = nn.Sequential(nn.Linear(2 * d, d), nn.ELU(), nn.LayerNorm(d))
    def forward(s, Z, H, n_h):
        he, nd = H; z = Z[nd]; a = seg_softmax((torch.tanh(s.k(z)) * s.q).sum(-1), he, n_h).unsqueeze(-1)
        att = torch.zeros(n_h, Z.shape[1]).index_add_(0, he, a * z)
        cnt = torch.zeros(n_h).index_add_(0, he, torch.ones(len(he))).clamp(min=1).unsqueeze(-1)
        mean = torch.zeros(n_h, Z.shape[1]).index_add_(0, he, z) / cnt
        return s.out(torch.cat([att, mean], 1))
class Net(nn.Module):
    def __init__(s, kind, d=D_HID, layers=2, drop=0.2):
        super().__init__(); s.kind = kind; s.dp = nn.Dropout(drop)
        s.pN = nn.Linear(XN.shape[1], d); s.pS = nn.Linear(768, d); s.pP = nn.Linear(XN.shape[1], d)
        s.gat = nn.ModuleList([GAT(d, drop=drop) for _ in range(layers)]) if kind in ('GAT_plantnode', 'Hyper_GAT') else None
        s.rp = HyperReadout(d) if kind in ('Hyper', 'Hyper_GAT') else None; s.rd = HyperReadout(d) if kind in ('Hyper', 'Hyper_GAT') else None
        s.mp = nn.Sequential(nn.Linear(d, d), nn.ELU(), nn.LayerNorm(d)) if kind == 'MLP' else None; s.md = nn.Sequential(nn.Linear(d, d), nn.ELU(), nn.LayerNorm(d)) if kind == 'MLP' else None
        s.dec = nn.Sequential(nn.Linear(d, d), nn.ELU(), nn.Dropout(drop), nn.Linear(d, 1)); s.bp = nn.Linear(d, 1); s.bd = nn.Linear(d, 1)
    def nodes(s):
        X = torch.zeros(N, D_HID); is_np = torch.tensor(node_type == 'np'); is_pl = torch.tensor(node_type == 'plant')
        X = torch.where(is_np.unsqueeze(1), s.pN(XN), s.pS(XS)); X = X.clone(); X[torch.tensor(pl_idx)] = s.pP(XPl); return s.dp(F.elu(X))
    def reps(s):
        X = s.nodes()
        if s.kind == 'MLP': return s.mp(X[torch.tensor(pl_idx)]), s.md(X[torch.tensor(di_idx)])
        if s.kind == 'GAT_plantnode':
            Z = X
            for g in s.gat: Z = g(Z, Gpt)
            return Z[torch.tensor(pl_idx)], Z[torch.tensor(di_idx)]
        Z = X
        if s.gat is not None:
            for g in s.gat: Z = g(Z, G0t)
        return s.rp(Z, H_pl, n_p), s.rd(Z, H_di, n_d)
    def score(s, hp, hd, pi, di_): a, b = hp[pi], hd[di_]; return (s.dec(a * b) + s.bp(a) + s.bd(b)).squeeze(-1)
    def full(s, hp, hd):
        out = torch.empty(n_p, n_d); bd = s.bd(hd).squeeze(-1)
        for i in range(0, n_p, 64):
            a = hp[i:i + 64]; out[i:i + 64] = s.dec(a.unsqueeze(1) * hd.unsqueeze(0)).squeeze(-1) + s.bp(a) + bd.unsqueeze(0)
        return out

# ================= evaluation =================
def metrics(S, test, known_mask, cols=None, ks=(10, 50, 100)):
    """Filtered ranking of each test positive among candidate diseases (cols = allowed candidate columns; None = all); AUROC/AUPR over test-plant rows x candidate columns."""
    S = np.asarray(S, dtype=np.float64); ranks = []; cm = np.ones(n_d, bool) if cols is None else cols
    for p, d in test:
        s = S[p].copy(); mask = known_mask[p].copy(); mask[d] = False; s[mask | ~cm] = -np.inf
        ranks.append(1 + (s > s[d]).sum() + 0.5 * ((s == s[d]).sum() - 1))
    ranks = np.array(ranks); cand = int(cm.sum())
    m = {'MRR': float(np.mean(1 / ranks)), 'mean_percentile': float(np.mean(1 - ranks / cand)), 'n_candidates': cand}
    for k in ks: m[f'Hits@{k}'] = float(np.mean(ranks <= k))
    tp = np.zeros_like(known_mask); tp[test[:, 0], test[:, 1]] = True
    rows = np.isin(np.arange(n_p), np.unique(test[:, 0])); neg = (~known_mask) & (~tp) & rows[:, None] & cm[None, :]; use = (tp | neg) & cm[None, :]
    y = tp[use]; sc = S[use]; m['AUROC'] = float(roc_auc_score(y, sc)); m['AUPR'] = float(average_precision_score(y, sc)); m['n_test'] = int(len(test)); return m

def baselines(train, test, known_mask, rng, train_cols=None):
    out = {}
    Y = np.zeros((n_p, n_d), np.float32); Y[train[:, 0], train[:, 1]] = 1
    pop = Y.sum(0); out['Popularity'] = np.tile(pop, (n_p, 1)) + rng.random((n_p, n_d)) * 1e-6
    # chemistry kNN: cosine similarity of compound sets (ubiquitous compounds down-weighted by idf), neighbours' train diseases
    M = sp.csr_matrix((np.ones(len(pn_df)), (pn_df.p, pn_df.n)), shape=(n_p, N)); df = np.asarray(M.sum(0)).ravel() + 1e-9; M = M.multiply(1 / np.log(2 + df)).tocsr()
    nrm = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()) + 1e-9; Sim = (M @ M.T).toarray() / nrm[:, None] / nrm[None, :]; np.fill_diagonal(Sim, 0)
    top = np.argsort(-Sim, 1)[:, :20]; Sk = np.zeros((n_p, n_d), np.float32)
    for p in range(n_p): Sk[p] = (Sim[p, top[p]][:, None] * Y[top[p]]).sum(0)
    if SPLIT != 'disease': out['Chem-kNN(k=20)'] = Sk + rng.random((n_p, n_d)) * 1e-9
    # mechanistic overlap z (plant target set vs disease gene set)
    Gm = sp.csr_matrix((np.ones(len(pg_df)), (pg_df.p, pg_df.g)), shape=(n_p, N)); Gm.data[:] = 1
    Dm = sp.csr_matrix((np.ones(len(dg)), (dg, [di_pos[d] for d in dd])), shape=(N, n_d)); Dm.data[:] = 1
    gset = np.asarray(Gm.sum(0)).ravel() > 0; Nn = max(int(gset.sum()), 2); n_ = np.asarray(Gm.sum(1)).ravel()[:, None]; K = np.asarray(Dm[np.where(gset)[0]].sum(0)).ravel()[None, :]
    obs = (Gm @ Dm).toarray(); var = n_ * (K / Nn) * (1 - K / Nn) * (Nn - n_) / (Nn - 1)
    with np.errstate(divide='ignore', invalid='ignore'): z = np.nan_to_num((obs - n_ * K / Nn) / np.sqrt(var), nan=0, posinf=0, neginf=0)
    out['Target-overlap z'] = z + rng.random((n_p, n_d)) * 1e-9
    if SPLIT == 'disease':
        Xd = XS[torch.tensor(di_idx)].numpy(); Xd = Xd / (np.linalg.norm(Xd, axis=1, keepdims=True) + 1e-9); Sd = Xd @ Xd[train_cols].T; trn = np.where(train_cols)[0]
        Sdk = np.zeros((n_p, n_d), np.float32)
        for j in range(n_d):
            sims = Sd[j].copy(); sims[trn == j] = 0; top = np.argsort(-sims)[:20]; Sdk[:, j] = Y[:, trn[top]] @ sims[top]
        out['Disease-kNN(SapBERT,k=20)'] = Sdk + rng.random((n_p, n_d)) * 1e-9
    return out

def run_model(kind, split_seed, train, val, test, known_mask, neg_cols=None, val_cols=None):
    torch.manual_seed(split_seed); rng = np.random.default_rng(split_seed); net = Net(kind); opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-5)
    tp = torch.tensor(train); pos_set = set(map(tuple, train.tolist())); best, best_state, bad = -1, None, 0; t1 = time.time()
    for ep in range(1, EPOCHS + 1):
        net.train(); hp, hd = net.reps()
        allowed = np.arange(n_d) if neg_cols is None else np.where(neg_cols)[0]; neg = np.stack([np.repeat(train[:, 0], 5), allowed[rng.integers(0, len(allowed), len(train) * 5)]], 1); neg = neg[[tuple(x) not in pos_set for x in neg.tolist()]]
        pi = torch.cat([tp[:, 0], torch.tensor(neg[:, 0])]); di_ = torch.cat([tp[:, 1], torch.tensor(neg[:, 1])]); y = torch.cat([torch.ones(len(tp)), torch.zeros(len(neg))])
        loss = F.binary_cross_entropy_with_logits(net.score(hp, hd, pi, di_), y, pos_weight=torch.tensor(2.0)); opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 0 or ep == EPOCHS:
            net.eval()
            with torch.no_grad(): hp, hd = net.reps(); S = net.full(hp, hd).numpy()
            vm = known_mask.copy(); vm[val[:, 0], val[:, 1]] = False; vm[test[:, 0], test[:, 1]] = False
            v = metrics(S, val, vm, val_cols)['MRR']
            if v > best: best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
            else: bad += 1
            if bad >= 4: break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad(): hp, hd = net.reps(); S = net.full(hp, hd).numpy()
    log(kind, 'seed', split_seed, 'epochs', ep, 'best val MRR %.4f' % best, 'time %.0fs' % (time.time() - t1)); return S, sum(p.numel() for p in net.parameters())

def make_split(seed):
    rng = np.random.default_rng(100 + seed); n = len(pairs); tr_cols = va_cols = te_cols = None
    if SPLIT == 'random':
        perm = rng.permutation(n); a, b = int(.8 * n), int(.9 * n); idx = [perm[:a], perm[a:b], perm[b:]]
    elif SPLIT == 'plant':      # train / val / test plants are disjoint (cold-start plants)
        pp = rng.permutation(lab_plants); a, b = int(.8 * len(pp)), int(.9 * len(pp)); grp = {int(p): 0 for p in pp[:a]} | {int(p): 1 for p in pp[a:b]} | {int(p): 2 for p in pp[b:]}
        g = np.array([grp[int(p)] for p in pairs[:, 0]]); idx = [np.where(g == k)[0] for k in range(3)]
    else:                       # disease split: ALL diseases are partitioned 80/10/10; test candidates = test-partition diseases only (cold-start diseases)
        dperm = rng.permutation(n_d); a, b = int(.8 * n_d), int(.9 * n_d); part = np.zeros(n_d, int); part[dperm[a:b]] = 1; part[dperm[b:]] = 2
        g = part[pairs[:, 1]]; idx = [np.where(g == k)[0] for k in range(3)]; tr_cols, va_cols, te_cols = part == 0, part == 1, part == 2
    return pairs[idx[0]], pairs[idx[1]], pairs[idx[2]], tr_cols, va_cols, te_cols
NAMES = {'MLP': 'MLP (compound features only)', 'GAT_plantnode': 'GAT (plant as a node)', 'Hyper': 'Hypergraph (no GAT)', 'Hyper_GAT': 'Hypergraph + GAT'}
rows = []
for seed in SEEDS:
    train, val, test, tr_cols, va_cols, te_cols = make_split(seed); rng = np.random.default_rng(100 + seed)
    log('split', SPLIT, 'seed', seed, 'train/val/test pairs', len(train), len(val), len(test), '| test plants', len(np.unique(test[:, 0])), 'train plants', len(np.unique(train[:, 0])), '| test diseases', len(np.unique(test[:, 1])), 'train diseases', len(np.unique(train[:, 1])))
    known = np.zeros((n_p, n_d), bool); known[train[:, 0], train[:, 1]] = True; known[val[:, 0], val[:, 1]] = True
    for name, S in baselines(train, test, known, rng, tr_cols).items(): rows.append({'seed': seed, 'model': name, 'n_params': 0, **metrics(S, test, known, te_cols)})
    for kind in MODELS:
        S, npar = run_model(kind, seed, train, val, test, known, tr_cols, va_cols); rows.append({'seed': seed, 'model': NAMES[kind], 'n_params': npar, **metrics(S, test, known, te_cols)})
    log('seed', seed, 'done'); pd.DataFrame(rows).to_csv(OUTD + f'model_performance_by_seed_{TAG}.csv', index=False)
R = pd.DataFrame(rows); mets = ['AUROC', 'AUPR', 'MRR', 'Hits@10', 'Hits@50', 'Hits@100', 'mean_percentile', 'n_test', 'n_candidates']
summ = R.groupby('model')[mets + ['n_params']].agg(['mean', 'std']); summ.columns = [f'{a}_{b}' for a, b in summ.columns]
summ.to_csv(OUTD + f'model_performance_{TAG}.csv'); print(summ[[c for c in summ.columns if c.endswith('_mean')]].round(4).to_string())
json.dump({'split': SPLIT, 'feats': FEATS, 'infer': INFER, 'seeds': SEEDS, 'epochs_max': EPOCHS, 'n_label_pairs': int(len(pairs)), 'n_labelled_plants': int(len(lab_plants)), 'n_candidate_diseases': int(n_d)}, open(OUTD + f'model_config_{TAG}.json', 'w'), indent=1)
