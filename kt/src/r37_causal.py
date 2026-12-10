"""Release 23: causal tier for the ASSISTments graphs rebuilt from TRAINING learners only (graph_<tag>_train.npy of
r37_exp.py), with the estimator of r34_robust.py (randomised problem order; Mantel-Haenszel over the position of B;
pooling weights fixed; 100 degree-preserving rewirings; Poisson bootstrap over students, B = 300). Adds the standard
error, the minimum detectable effect at 80% power (two-sided 5%: 2.80 SE), the number of randomised sets and of sets
with at least two KCs, and the share of graph edges covered.  Usage: python r37_causal.py a09|a12"""
import sys, os, json, itertools, numpy as np, pandas as pd, networkx as nx
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R34 = f'{ROOT}/results_r34'; OUT = f'{ROOT}/results_r37'
tag = sys.argv[1]; B = 300
from r35_seqnull import load_assist
import pandas as pd
# names in the order used by r37_exp.corpus (load_assist)
if tag == 'a09':
    d = pd.read_csv('/tmp/asst09/non_skill_builder_2009_10.csv', low_memory=False, encoding='latin-1')
else:
    d = pd.read_parquet('/tmp/asst12/a12_slim.parquet')
d = d[(d['original'] == 1) & d['skill_id'].notna() & ~d['type'].astype(str).str.startswith('Random')].copy()
d['skill_id'] = d['skill_id'].astype(str).str.split('_').str[0]
G0 = json.load(open(f'{R34}/graph_{tag}_s10.json'))
names = sorted(set(d.skill_id) | set(G0) | {a for v in G0.values() for a in v})
A = np.load(f'{OUT}/graph_{tag}_train.npy'); src, dst = np.nonzero(A)
E = set((names[a], names[b]) for a, b in zip(src, dst))
F = pd.read_parquet(f'{R34}/firsts_pred_{tag}.parquet'); F['skill_id'] = F['skill_id'].astype(str)
users = F.user_id.unique(); uix = {u: i for i, u in enumerate(users)}
obs = []; pairs = []; nsets = 0; nsets2 = 0
for sid, g in F.groupby('sequence_id'):
    nsets += 1
    if g.user_id.nunique() < 60 or g.skill_id.nunique() < 2: continue
    nsets2 += 1
    P = g.pivot_table(index='user_id', columns='skill_id', values='pos'); Y = g.pivot_table(index='user_id', columns='skill_id', values='correct')
    for a, b in itertools.permutations(P.columns, 2):
        m = P[a].notna() & P[b].notna()
        if m.sum() < 40: continue
        pid = len(pairs); pairs.append((sid, a, b))
        u = np.array([uix[x] for x in P.index[m]]); bef = (P.loc[m, a] < P.loc[m, b]).values.astype(int)
        obs.append(pd.DataFrame(dict(pid=pid, u=u, bef=bef, k=P.loc[m, b].values.astype(int), y=Y.loc[m, b].values)))
O = pd.concat(obs, ignore_index=True); PR = pd.DataFrame(pairs, columns=['set', 'a', 'b']); nP = len(PR)
O['cell'] = O.pid * 1000 + O.k; cells, cinv = np.unique(O.cell.values, return_inverse=True); cpid = cells // 1000
def pair_effects(wu):
    w = wu[O.u.values]; y = O.y.values; b1 = O.bef.values == 1
    n1 = np.bincount(cinv, w * b1, len(cells)); n0 = np.bincount(cinv, w * ~b1, len(cells))
    s1 = np.bincount(cinv, w * b1 * y, len(cells)); s0 = np.bincount(cinv, w * ~b1 * y, len(cells))
    ok = (n1 >= 2) & (n0 >= 2); wk = np.where(ok, n1 * n0 / np.maximum(n1 + n0, 1e-9), 0.0)
    dd = np.where(ok, s1 / np.maximum(n1, 1e-9) - s0 / np.maximum(n0, 1e-9), 0.0)
    num = np.bincount(cpid, wk * dd, nP); den = np.bincount(cpid, wk, nP)
    return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan), den
eff0, den0 = pair_effects(np.ones(len(users))); ok = den0 > 0; W = np.where(ok, den0, 0.0)
fw = np.array([(a, b) in E for a, b in zip(PR.a, PR.b)]); bk = np.array([(b, a) in E for a, b in zip(PR.a, PR.b)]); un = ~fw & ~bk
G = nx.DiGraph(list(E)); rng = np.random.default_rng(0); RW = []
for r in range(100):
    H = nx.directed_edge_swap(G.copy(), nswap=4 * G.number_of_edges(), max_tries=100 * G.number_of_edges(), seed=int(rng.integers(1e9)))
    EH = set(H.edges()); RW.append(np.array([(a, b) in EH for a, b in zip(PR.a, PR.b)]))
def stats(e):
    e = np.where(np.isnan(e), 0.0, e); wm = lambda m: (W[m] * e[m]).sum() / W[m].sum()
    null = np.mean([wm(rw & ok) for rw in RW if (rw & ok).any()])
    return dict(pooled=wm(ok), forward=wm(fw & ok), backward=wm(bk & ok), unlinked=wm(un & ok), edge_term=wm(fw & ok) - null)
est = stats(eff0); boot = [stats(pair_effects(rng.poisson(1.0, len(users)).astype(float))[0]) for _ in range(B)]
res = dict(tag=tag, random_sets=nsets, sets_two_kcs=nsets2, pairs=int(ok.sum()), pairs_forward=int((fw & ok).sum()),
           graph_edges=len(E), edges_covered=int(len({(a, b) for a, b, f in zip(PR.a, PR.b, fw & ok) if f})), students=len(users))
for k in est:
    v = np.array([b[k] for b in boot]); se = float(v.std(ddof=1))
    res[k] = dict(est=round(float(est[k]), 4), ci=[round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)], se=round(se, 4), mde80=round(2.80 * se, 4))
json.dump(res, open(f'{OUT}/causal_{tag}.json', 'w'), indent=1); print(json.dumps(res))
