"""Release 29 (ESWA V10): per-pair estimates of the causal tier and robustness of Delta_int (ASSISTments 2009-10),
registered as secondary in prereg/r43_heldout4.json.

Same estimator as r38_causal.py (release 24): within a randomised problem set, the effect of meeting KC A before KC B
on first-attempt success on B, Mantel-Haenszel over the position of B, pooled over pairs with Mantel-Haenszel weights;
Delta_int = weighted mean over pairs linked by the training-only transition graph minus the mean over 100
degree-preserving rewirings; Poisson bootstrap over students. Variants:
  main          release 24 settings (>= 60 students per set, >= 40 per pair, MH pair weights), B = 300
  equal_w       every pair weighted equally
  pair30/60/80  at least 30 / 60 / 80 students per pair
  set40/100     sets with at least 40 / 100 students
  loso          leave one randomised set out (point estimates)
Output: results_r43/causal_pairs_a09.csv (one row per pair: set, A, B, effect, MH weight, n students, linked forward /
backward / not) and results_r43/causal_robust_a09.json.   Usage: python r43_causal.py
"""
import os, sys, json, itertools, numpy as np, pandas as pd, networkx as nx
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R34 = f'{ROOT}/results_r34'; R38 = f'{ROOT}/results_r38'
OUT = f'{ROOT}/results_r43'; os.makedirs(OUT, exist_ok=True)
RAW = '/tmp/asst09/non_skill_builder_2009_10.csv'


def names_and_edges():
    d = pd.read_csv(RAW, low_memory=False, encoding='latin-1')
    d = d[(d['original'] == 1) & d['skill_id'].notna() & ~d['type'].astype(str).str.startswith('Random')].copy()
    d['skill_id'] = d['skill_id'].astype(str).str.split('_').str[0]
    G0 = json.load(open(f'{R34}/graph_a09_s10.json'))
    names = sorted(set(d.skill_id) | set(G0) | {a for v in G0.values() for a in v})
    A = np.load(f'{R38}/graph_a09_train.npy'); assert A.shape[0] == len(names)
    s, t = np.nonzero(A); return set((names[a], names[b]) for a, b in zip(s, t))


def build(F, users, min_set, min_pair):
    uix = {u: i for i, u in enumerate(users)}; obs = []; pairs = []
    for sid, g in F.groupby('sequence_id'):
        if g.user_id.nunique() < min_set or g.skill_id.nunique() < 2: continue
        P = g.pivot_table(index='user_id', columns='skill_id', values='pos'); Y = g.pivot_table(index='user_id', columns='skill_id', values='correct')
        for a, b in itertools.permutations(P.columns, 2):
            m = P[a].notna() & P[b].notna()
            if m.sum() < min_pair: continue
            pid = len(pairs); pairs.append((sid, a, b, int(m.sum())))
            u = np.array([uix[x] for x in P.index[m]]); bef = (P.loc[m, a] < P.loc[m, b]).values.astype(int)
            obs.append(pd.DataFrame(dict(pid=pid, u=u, bef=bef, k=P.loc[m, b].values.astype(int), y=Y.loc[m, b].values)))
    O = pd.concat(obs, ignore_index=True); PR = pd.DataFrame(pairs, columns=['set', 'a', 'b', 'n'])
    O['cell'] = O.pid * 1000 + O.k; cells, cinv = np.unique(O.cell.values, return_inverse=True)
    return O, PR, cells, cinv


def pair_effects(O, cells, cinv, nP, wu):
    cpid = cells // 1000; w = wu[O.u.values]; y = O.y.values; b1 = O.bef.values == 1
    n1 = np.bincount(cinv, w * b1, len(cells)); n0 = np.bincount(cinv, w * ~b1, len(cells))
    s1 = np.bincount(cinv, w * b1 * y, len(cells)); s0 = np.bincount(cinv, w * ~b1 * y, len(cells))
    ok = (n1 >= 2) & (n0 >= 2); wk = np.where(ok, n1 * n0 / np.maximum(n1 + n0, 1e-9), 0.0)
    dd = np.where(ok, s1 / np.maximum(n1, 1e-9) - s0 / np.maximum(n0, 1e-9), 0.0)
    num = np.bincount(cpid, wk * dd, nP); den = np.bincount(cpid, wk, nP)
    return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan), den


def analyse(F, users, E, min_set=60, min_pair=40, equal=False, B=300, drop_set=None, seed=0):
    if drop_set is not None: F = F[F.sequence_id != drop_set]
    O, PR, cells, cinv = build(F, users, min_set, min_pair); nP = len(PR)
    eff0, den0 = pair_effects(O, cells, cinv, nP, np.ones(len(users))); ok = den0 > 0
    W = np.where(ok, 1.0 if equal else den0, 0.0)
    fw = np.array([(a, b) in E for a, b in zip(PR.a, PR.b)]); bk = np.array([(b, a) in E for a, b in zip(PR.a, PR.b)])
    G = nx.DiGraph(list(E)); rng = np.random.default_rng(0); RW = []
    for r in range(100):
        H = nx.directed_edge_swap(G.copy(), nswap=4 * G.number_of_edges(), max_tries=100 * G.number_of_edges(), seed=int(rng.integers(1e9)))
        EH = set(H.edges()); RW.append(np.array([(a, b) in EH for a, b in zip(PR.a, PR.b)]))
    def term(e):
        e = np.where(np.isnan(e), 0.0, e); wm = lambda m: (W[m] * e[m]).sum() / W[m].sum()
        return wm(fw & ok) - np.mean([wm(rw & ok) for rw in RW if (rw & ok).any()])
    est = term(eff0); res = dict(est=float(est), pairs=int(ok.sum()), pairs_forward=int((fw & ok).sum()),
                                  edges_covered=int(len({(a, b) for a, b, f in zip(PR.a, PR.b, fw & ok) if f})))
    if B:
        brng = np.random.default_rng(seed + 1)
        v = np.array([term(pair_effects(O, cells, cinv, nP, brng.poisson(1.0, len(users)).astype(float))[0]) for _ in range(B)])
        res.update(ci=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], se=float(v.std(ddof=1)), mde80=float(2.8 * v.std(ddof=1)))
    return res, PR.assign(effect=eff0, weight=den0, forward=fw, backward=bk)


def main():
    E = names_and_edges()
    F = pd.read_parquet(f'{R34}/firsts_pred_a09.parquet'); F['skill_id'] = F['skill_id'].astype(str); users = F.user_id.unique()
    out = {}
    out['main'], PR = analyse(F, users, E); print('main', out['main'], flush=True)
    PR.to_csv(f'{OUT}/causal_pairs_a09.csv', index=False)
    out['equal_w'], _ = analyse(F, users, E, equal=True); print('equal_w', out['equal_w'], flush=True)
    for mp in (30, 60, 80): out[f'pair{mp}'], _ = analyse(F, users, E, min_pair=mp); print(mp, out[f'pair{mp}'], flush=True)
    for ms in (40, 100): out[f'set{ms}'], _ = analyse(F, users, E, min_set=ms); print(ms, out[f'set{ms}'], flush=True)
    sets = sorted(PR.set.unique()); lo = []
    for s in sets:
        r, _ = analyse(F, users, E, B=0, drop_set=s); lo.append(dict(set=int(s), est=r['est']))
    v = np.array([x['est'] for x in lo])
    out['loso'] = dict(sets=len(sets), min=float(v.min()), max=float(v.max()), share_positive=float((v > 0).mean()),
                       most_influential=lo[int(np.argmin(v))], per_set=lo)
    print('loso', {k: out['loso'][k] for k in ('sets', 'min', 'max', 'share_positive')}, flush=True)
    json.dump(out, open(f'{OUT}/causal_robust_a09.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
