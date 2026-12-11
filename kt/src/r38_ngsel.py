"""Release 24: NG-Select with Benjamini-Hochberg (BH) and Benjamini-Yekutieli (BY) on candidates made of the 50 true
edges plus 50 random non-edges and on the transition-built graph, simulated worlds, 50% of discovery learners, 5 subsamples."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C, r38_exp as E
from r35_ngselect import ng_select
def sel(p, q, by=False):
    pv = p[~np.isnan(p)]; m = len(pv)
    if not m: return np.zeros_like(p, bool)
    c = np.sum(1.0 / np.arange(1, m + 1)) if by else 1.0
    o = np.sort(pv); ok = o <= q * np.arange(1, m + 1) / (m * c)
    if not ok.any(): return np.zeros_like(p, bool)
    return (p <= o[np.nonzero(ok)[0].max()]) & ~np.isnan(p)
out = {}
for w in ('sim_dbe', 'sim_dbe_mix', 'sim_pfa_mix', 'sim_pfa_mix0', 'sim_kss'):
    for s in range(5):
        tr, _, G, K = E.corpus(w, 0.5, s); T, W = C.edge_stats(C.Log(tr, K)); Gt = G['true'] > 0
        rng = np.random.default_rng(s); cand = Gt.copy(); n = 0
        while n < Gt.sum():
            a, b = rng.integers(K, size=2)
            if a != b and not cand[a, b] and not cand[b, a]: cand[a, b] = True; n += 1
        for cname, Cg in (('truth+distractors', cand), ('transition', G['transition'] > 0)):
            _, p = ng_select(Cg.astype(np.float32), T, W, R=200, seed=s)
            for meth, by in (('BH', False), ('BY', True)):
                S_ = sel(p, 0.10, by); tp = int((S_ & Gt).sum()); ns = int(S_.sum())
                out.setdefault(f'{w}|{cname}|{meth}', []).append(dict(selected=ns, true=tp))
        print(w, s, flush=True)
json.dump(out, open(f'{C.OUT}/ngselect_bh_by.json', 'w'), indent=1)
for k, v in out.items(): print(k, np.mean([x['selected'] for x in v]), np.mean([x['true'] for x in v]))
