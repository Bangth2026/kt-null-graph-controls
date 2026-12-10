"""Release 24 (post hoc diagnostic): edge purity. For each edge, an empirical p-value of its residual R(A,B) against the
pooled residuals of the edges of 200 uniform rewirings (as NG-Select); pi0_hat = min(1, #{p > 0.5} / (0.5 m)) (Storey,
2002) estimates the share of edges without individual support. Computed on the discovery learners for the candidate graphs
of the online study and for the real graphs."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C, r38_exp as E, r38_online as O
import r14_controls as R14
from r35_ngselect import load
def purity(T, W, G, seed=0):
    R = C.residualize(T); R = np.where(W >= 5, R, np.nan).ravel()
    null = np.concatenate([R[h] for h in C.rewirings(G, 200, 7000 + seed)]); null = np.sort(null[~np.isnan(null)])
    e = R[np.flatnonzero(G.ravel() > 0)]; e = e[~np.isnan(e)]
    p = (1 + len(null) - np.searchsorted(null, e, 'left')) / (1 + len(null))
    return dict(m=int(len(p)), pi0=float(min(1.0, (p > 0.5).sum() / (0.5 * len(p)))) if len(p) else None)
out = {}
for w in O.WORLDS:
    df = load(w, 1.0, 0); K = int(df.kc.max()) + 1; names = R14.kc_names(df, K); tr = df[df.split == 'train'].reset_index(drop=True)
    G = O.candidates(w, names, K, tr); T, W = C.edge_stats(C.Log(tr, K))
    for g, A in G.items(): out[f'{w}:{g}'] = purity(T, W, A); print(w, g, out[f'{w}:{g}'], flush=True)
for c in ('dbe_kt22', 'junyi', 'a09', 'a09sb', 'a12'):
    tr, _, G, K = E.corpus(c); T, W = C.edge_stats(C.Log(tr, K))
    if c == 'dbe_kt22': G['relations_reversed'] = G['relations'].T.copy()
    for g, A in G.items(): out[f'{c}:{g}'] = purity(T, W, A); print(c, g, out[f'{c}:{g}'], flush=True)
json.dump(out, open(f'{C.OUT}/purity.json', 'w'), indent=1)
