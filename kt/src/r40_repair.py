"""Release 26: GraphAudit-R, audit and repair of a concept graph.

Repair (discovery learners only)
  For every linked pair {A, B} of the candidate graph, the stratified contrasts T are compared with D logs redrawn
  from the sequence null (Eq. 3) on the same KC sequences, pair by pair:
    z_dep(A, B) = standardised (R(A,B) + R(B,A)) / 2 against its null (R: double-centred contrast)
    z_or(A, B)  = standardised T(A,B) - T(B,A) against its null
  keep the edge when z_dep >= C_DEP and z_or(A->B) > -C_OR (evidence against its direction removes it; edges are never reversed).
  Pairs that are untestable (W < 5 in both directions) are dropped.
Verdict (confirmation learners only)
  The repaired graph G_hat is audited with all four tests (rewired, sequence null, omega, kappa) on the held-out
  learners; DEPLOY G_hat when all pass. Because G_hat was chosen on other learners, the confirmation tests keep
  their level (Proposition 3 with the selection made on independent data).

Commands
  python r40_repair.py edges <world>             per-pair z on discovery learners for the 11 candidates (dev or test world)
  python r40_repair.py loopgrid <world>           gating effect of repaired graphs on a grid of thresholds (dev only)
  python r40_repair.py confirm <world>            confirmation audit of the repaired graphs at the frozen thresholds
  python r40_repair.py loop <world>               gating effect of original and repaired graphs at the frozen thresholds
"""
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C
import r38_online as O
import r14_controls as R14
from r35_ngselect import load

OUT = os.path.join(C.ROOT if hasattr(C, 'ROOT') else os.environ.get('KT_ROOT', '/home/claude/kt'), 'results_r40')
os.makedirs(OUT, exist_ok=True)
PREREG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'prereg', 'r40_graphaudit_r.json')


def jdump(o, name):
    json.dump(o, open(f'{OUT}/{name}.json', 'w'), indent=1, default=float); print(name, 'written', flush=True)


def pair_z(log, D=100, seed=0, min_w=5.0):
    """Per ordered pair: z of (R(a,b)+R(b,a))/2 and of T(a,b)-T(b,a) against D logs redrawn from Eq. (3)."""
    T, W = C.edge_stats(log); R = C.residualize(T)
    U = (R + R.T) / 2; Dm = T - T.T
    ok_u = (W >= min_w) | (W.T >= min_w); ok_d = (W >= min_w) & (W.T >= min_w)
    fit = C.fit_additive(log); rng = np.random.default_rng(900 + seed)
    su = np.zeros_like(U); su2 = np.zeros_like(U); nu = np.zeros_like(U)
    sd = np.zeros_like(U); sd2 = np.zeros_like(U); nd = np.zeros_like(U)
    for _ in range(D):
        l2 = log.with_answers((rng.random(len(fit['p'])) < fit['p']).astype(np.int8)); T2, W2 = C.edge_stats(l2)
        R2 = C.residualize(T2); U2 = (R2 + R2.T) / 2; D2 = T2 - T2.T
        m = ~np.isnan(U2); su[m] += U2[m]; su2[m] += U2[m] ** 2; nu[m] += 1
        m = ~np.isnan(D2); sd[m] += D2[m]; sd2[m] += D2[m] ** 2; nd[m] += 1
    with np.errstate(all='ignore'):
        mu = su / nu; vu = su2 / nu - mu ** 2; md = sd / nd; vd = sd2 / nd - md ** 2
        zu = np.where(ok_u & (nu > 10), (U - mu) / np.sqrt(np.maximum(vu, 1e-12)), np.nan)
        zd = np.where(ok_d & (nd > 10), (Dm - md) / np.sqrt(np.maximum(vd, 1e-12)), np.nan)
    return zu, zd


def repair(G, zu, zd, c_dep, c_or):
    a, b = np.nonzero(G > 0); H = np.zeros_like(G, dtype=np.float32); log = []
    for i, j in zip(a, b):
        u = zu[i, j]
        if np.isnan(u) or u < c_dep: log.append((int(i), int(j), 'drop')); continue
        o = zd[i, j]
        if not np.isnan(o) and o <= -c_or: log.append((int(i), int(j), 'drop_orientation'))
        else: H[i, j] = 1; log.append((int(i), int(j), 'keep'))
    H[(H > 0) & (H.T > 0)] = 0   # a pair kept in both directions carries no orientation: drop it
    return H, log


def world_parts(world):
    df = load(world, 1.0, 0); K = int(df.kc.max()) + 1; names = R14.kc_names(df, K)
    tr = df[df.split == 'train'].reset_index(drop=True); ho = df[df.split != 'train'].reset_index(drop=True)
    return df, K, names, tr, ho


def is_test(world): return world.startswith('test_')


def get_candidates(world, names, K, tr):
    if is_test(world):
        import r40_worlds as TW; return TW.candidates(world, names, K, tr)
    return O.candidates(world, names, K, tr)


def cmd_edges(world, D=100):
    _, K, names, tr, _ = world_parts(world); G = get_candidates(world, names, K, tr); t = time.time()
    zu, zd = pair_z(C.Log(tr, K), D=D, seed=0)
    np.savez_compressed(f'{OUT}/pairz_{world}.npz', zu=zu, zd=zd, **{f'G_{g}': A for g, A in G.items()})
    print(world, 'pair z', round(time.time() - t), 's')


def load_pairz(world):
    z = np.load(f'{OUT}/pairz_{world}.npz'); G = {k[2:]: z[k] for k in z.files if k.startswith('G_')}
    return z['zu'], z['zd'], G


def gating_effects(world, graphs, N=2000, WARM=20, HZ=60):
    """Same protocol and random streams as r38_online.cmd_loop."""
    if is_test(world):
        import r40_worlds as TW; W = TW.load_world(world); mk = TW.learners; s_l, s_r = 778, 2025
    else:
        W = O.load_world(world); mk = O.learners; s_l, s_r = 777, 2024
    K = W['K']; graphs = dict(graphs); graphs['none'] = np.zeros((K, K), np.float32); out = {}
    for g, A in graphs.items():
        L = mk(world, W, N, s_l); last = -np.ones((N, K, 2), int); rr = np.random.default_rng(s_r)
        for t in range(WARM):
            ch = L.walk_choice(); y = L.step(ch, walk=True); last[np.arange(N), ch] = np.stack([last[np.arange(N), ch, 1], y], 1)
        m0 = L.m.sum(1).astype(float)
        for t in range(HZ):
            passed = (last == 1).all(2); ch = O.gated_choice(passed, A, rr.random((N, K)))
            y = L.step(ch); last[np.arange(N), ch] = np.stack([last[np.arange(N), ch, 1], y], 1)
        out[g] = L.m.sum(1) - m0
    res = {}
    for g, v in out.items():
        if g == 'none': continue
        d = v - out['none']; m = float(d.mean()); h = 1.96 * float(d.std(ddof=1)) / np.sqrt(len(d)); res[g] = dict(mean=m, ci=[m - h, m + h])
    return res


def cmd_loopgrid(world):
    zu, zd, G = load_pairz(world); res = {}
    for c_dep in (0.0, 1.0, 2.0, 3.0):
        for c_or in (0.0, 0.5, 1.0, 2.0, 99.0):
            H = {g: repair(A, zu, zd, c_dep, c_or)[0] for g, A in G.items()}
            eff = gating_effects(world, H)
            res[f'{c_dep}|{c_or}'] = {g: dict(edges=int(H[g].sum()), **eff[g]) for g in H}
            print(world, c_dep, c_or, {g: round(eff[g]['mean'], 2) for g in H}, flush=True)
    jdump(res, f'loopgrid_{world}')


def frozen():
    p = json.load(open(PREREG)); return p['c_dep'], p['c_or']


def cmd_confirm(world):
    c_dep, c_or = frozen(); zu, zd, G = load_pairz(world); _, K, _, _, ho = world_parts(world)
    H = {g: repair(A, zu, zd, c_dep, c_or)[0] for g, A in G.items()}
    H = {g: A for g, A in H.items() if A.sum() >= 3}
    t = time.time()
    import r38_exp as E
    r = E.full_audit(C.Log(ho, K), H, D=200, Dk=100, seed=1) if H else {}
    for g in G:
        if g not in r: r[g] = dict(edges=int(repair(G[g], zu, zd, c_dep, c_or)[0].sum()), empty=True)
    r['learners'] = int(ho.user.nunique()); r['seconds'] = time.time() - t; r['c_dep'] = c_dep; r['c_or'] = c_or
    jdump(r, f'confirm_repaired_{world}')


def cmd_auditorig(world, part):
    """Release-24 audit (Algorithm 6 inputs) of the original candidates of a test world."""
    import r38_exp as E
    _, K, names, tr, ho = world_parts(world); G = get_candidates(world, names, K, tr); d = tr if part == 'discovery' else ho; t = time.time()
    r = E.full_audit(C.Log(d, K), G, D=200, Dk=100, seed=0 if part == 'discovery' else 1)
    r['learners'] = int(d.user.nunique()); r['seconds'] = time.time() - t
    jdump(r, f'audit_orig_{world}_{part}')


def cmd_looporig(world):
    _, K, names, tr, _ = world_parts(world); G = get_candidates(world, names, K, tr)
    jdump(dict(world=world, effect=gating_effects(world, G), edges={g: int(A.sum()) for g, A in G.items()}), f'loop_orig_{world}')


def cmd_loop(world):
    c_dep, c_or = frozen(); zu, zd, G = load_pairz(world)
    H = {f'repaired:{g}': repair(A, zu, zd, c_dep, c_or)[0] for g, A in G.items()}
    eff = gating_effects(world, {**G, **H})
    jdump(dict(world=world, c_dep=c_dep, c_or=c_or, effect=eff,
               edges={g: int(A.sum()) for g, A in {**G, **H}.items()}), f'loop_{world}')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'auditorig': cmd_auditorig(a[1], a[2])
    else: {'edges': cmd_edges, 'looporig': cmd_looporig, 'loopgrid': cmd_loopgrid, 'confirm': cmd_confirm, 'loop': cmd_loop}[a[0]](a[1])
