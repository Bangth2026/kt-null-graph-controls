"""Release 23: simulated online study (Q5), an externally specified learner (KSS of EduSim) and logs produced by a gated
platform (identifiability, F4 of the review).

  kss                       build the KSS world: the learner of EduSim's KSS environment (Liu et al. 2019; EduSim 0.0.2,
                            Envs/KSS/Learner.py: capacity growth discounted by exp(sum over prerequisites of (5 - a)),
                            promotion of successors by half the increment, IRT test with discrimination 5 and guessing
                            0.25) placed on the 59-KC graph G* of the other worlds; its warm-up policy (Env.py) writes the
                            log. Two changes, both stated in the article: answers are drawn from the IRT probability
                            instead of thresholded at 0.5, and the learner may learn any KC (no influence-control
                            restriction). Writes data/sim_kss.parquet, _true.json.
  gatedlog <world> <eps>    logs of 3,000 learners x 200 steps in which, at each step, a platform gates by G* (uniform
                            among KCs whose prerequisites are passed) with probability 1 - eps and follows the world's
                            curriculum walk otherwise. Writes data/<world>_g<eps*100>.parquet (+ _true.json).
  audit <world> <part>      candidate graphs audited on the world's training (discovery) or held-out (confirmation)
                            learners; D = 200 redraws, 100 refits for kappa, 500 rewirings
  loop <world>              2,000 fresh learners: 20 warm-up steps of the world's own policy, 60 steps of a graph-gated
                            sequencer per candidate graph, common random numbers; effect = KCs mastered gained minus that of
                            the ungated sequencer
"""
import os, sys, json, time, shutil, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C
import r20_sim as S, r22_sim as M, r25_sim as P
import r37_exp as E
import r14_controls as R14, r20_controls as R20
from r35_ngselect import load, transition_support
DATA = R20.DATA; OUT = C.OUT
WORLDS = ('sim_dbe', 'sim_dbe_mix', 'sim_pfa_mix', 'sim_pfa_mix0', 'sim_kss')


# ----------------------------------------------------------------------------------------------- KSS learner
class KSSLearners:
    """EduSim KSS learner (Learner.learn / Tester.test) on an arbitrary DAG, vectorised over learners."""
    def __init__(s, W, n, seed):
        s.W = W; K = W['K']; s.n = n; rng = np.random.default_rng(seed); s.rng = rng
        A = W['A'] > 0; s.A = A; s.pre = [np.flatnonzero(A[:, k]) for k in range(K)]; s.suc = [np.flatnonzero(A[k]) for k in range(K)]
        s.topo = W['order']; rank = np.empty(K, int); rank[s.topo] = np.arange(K)
        s.a = rng.integers(-3, 1, (n, K)).astype(float) - (rank[None, :] / K)          # KSS: randint(-3, 0) - 0.1 i
        s.diff = W['kss_diff']; s.last = -np.ones(n, int); s.lasty = np.ones(n, int)

    def prob(s):
        return 0.25 + 0.75 / (1 + np.exp(-1.7 * 5 * (s.a - s.diff[None, :])))

    @property
    def m(s):
        return s.prob() >= 0.5                       # KSS binary test

    def _promote(s, u, k, inc, depth=0):
        s.a[u, k] = min(5.0, s.a[u, k] + inc)
        if depth < 60:
            for j in s.suc[k]: s._promote(u, j, inc * 0.5, depth + 1)

    def learn(s, u, k):
        disc = np.exp(np.sum(5 - s.a[u, s.pre[k]])) if len(s.pre[k]) else 1.0
        s._promote(u, k, (5 - s.a[u, k]) / disc * 0.5)

    def walk_choice(s):
        """KSS warm-up policy: after a wrong answer repeat with prob. 0.7; else with prob. 0.9 the first KC in
        topological order whose success probability is below 0.6; else a random KC."""
        P_ = s.prob(); ch = np.zeros(s.n, int); K = s.W['K']
        for u in range(s.n):
            r = s.rng.random()
            if s.last[u] >= 0 and s.lasty[u] == 0 and r < 0.7: ch[u] = s.last[u]; continue
            if s.rng.random() < 0.9:
                low = [k for k in s.topo if P_[u, k] < 0.6]; ch[u] = low[0] if low else s.rng.integers(K)
            else: ch[u] = s.rng.integers(K)
        return ch

    def step(s, ch, walk=False):
        y = np.zeros(s.n, int)
        for u in range(s.n):
            k = int(ch[u]); s.learn(u, k)
            p = 0.25 + 0.75 / (1 + np.exp(-8.5 * (s.a[u, k] - s.diff[k])))
            y[u] = int(s.rng.random() < p); s.last[u] = k; s.lasty[u] = y[u]
        return y


def build_kss():
    W = S.load_world('sim_dbe'); K = W['K']; rng = np.random.default_rng(10)
    d = np.sort(rng.integers(0, 6, K)); diff = np.zeros(K); diff[W['order']] = d          # QBank: sorted along the order
    W['kss_diff'] = diff
    np.savez_compressed(f'{DATA}/sim_kss_world.npz', **{k: W[k] for k in ('A', 'g', 's', 'l', 'pi', 'order', 'rank')}, kss_diff=diff)
    shutil.copy(f'{DATA}/sim_dbe_true.json', f'{DATA}/sim_kss_true.json')
    L = KSSLearners(W, 3000, 4242); Q = np.zeros((3000, 200), int); Y = np.zeros((3000, 200), int)
    for t in range(200):
        ch = L.walk_choice(); Q[:, t] = ch; Y[:, t] = L.step(ch, walk=True)
    write_log('sim_kss', W, Q, Y)
    print('kss correct', Y.mean(), 'mastered at end', L.m.mean())


def write_log(name, W, Q, Y):
    n, T = Q.shape; names = W['names']
    df = pd.DataFrame({'user': np.repeat([f'u{u:05d}' for u in range(n)], T), 'kc': Q.ravel(), 'kc_name': [names[k] for k in Q.ravel()],
                       'correct': Y.ravel(), 'order': np.tile(np.arange(T), n)})
    df.to_parquet(f'{DATA}/{name}.parquet')


def load_world(world):
    if world == 'sim_kss':
        W = S.load_world('sim_dbe'); W['kss_diff'] = np.load(f'{DATA}/sim_kss_world.npz')['kss_diff']; return W
    return S.load_world(world.split('_g')[0] if '_g' in world and world.split('_g')[-1].isdigit() else world)


def learners(world, W, n, seed):
    base = world.split('_g')[0] if world.split('_g')[-1].isdigit() else world
    if base == 'sim_kss': return KSSLearners(W, n, seed)
    if base == 'sim_dbe': return S.Learners(W, n, seed)
    if base == 'sim_dbe_mix': return M.MixLearners(W, n, seed, W['K'] / 3)
    P.RHO = 1.0 if base == 'sim_pfa_mix0' else 0.05
    return P.PFALearners(W, n, seed, W['K'] / 3)


# ----------------------------------------------------------------------------------------------- gated sequencer
def gated_choice(passed, A, R):
    """Vectorised: uniformly (keys R) among KCs not passed whose prerequisites in A are all passed; among all KCs not
    passed if none is open; among all KCs if every KC is passed."""
    notp = ~passed; blocked = (notp.astype(np.int32) @ (A > 0).astype(np.int32)) > 0
    open_ = notp & ~blocked
    pool = np.where(open_.any(1)[:, None], open_, np.where(notp.any(1)[:, None], notp, True))
    return np.argmax(np.where(pool, R, -1.0), 1)


def gen_gated(world, eps):
    W = load_world(world); K = W['K']; A = W['A'] > 0; L = learners(world, W, 3000, 4242); rng = np.random.default_rng(31)
    last = -np.ones((3000, K, 2), int); Q = np.zeros((3000, 200), int); Y = np.zeros((3000, 200), int)
    for t in range(200):
        passed = (last == 1).all(2); g = gated_choice(passed, A, rng.random((3000, K)))
        wc = L.walk_choice(); use_walk = rng.random(3000) < eps
        ch = np.where(use_walk, wc, g); Q[:, t] = ch; Y[:, t] = L.step(ch, walk=True)
        last[np.arange(3000), ch] = np.stack([last[np.arange(3000), ch, 1], Y[:, t]], 1)
    name = f'{world}_g{int(round(eps * 100))}'; write_log(name, W, Q, Y)
    shutil.copy(f'{DATA}/{world}_true.json', f'{DATA}/{name}_true.json')
    print(name, 'correct', Y.mean(), 'mastered at end', L.m.mean())


# ----------------------------------------------------------------------------------------------- candidates
def perturb(A, kind, q, seed):
    rng = np.random.default_rng(seed); B = (A > 0).copy(); s, d = np.nonzero(B); E_ = len(s); n = int(round(q * E_)); K = len(A)
    idx = rng.choice(E_, n, replace=False)
    if kind == 'drop': B[s[idx], d[idx]] = False
    elif kind == 'flip': B[s[idx], d[idx]] = False; B[d[idx], s[idx]] = True
    elif kind == 'add':
        added = 0
        while added < n:
            a, b = rng.integers(K, size=2)
            if a != b and not B[a, b] and not B[b, a]: B[a, b] = True; added += 1
    return B.astype(np.float32)


def candidates(world, names, K, tr):
    G = E.sim_graphs(world.split('_g')[0] if world.split('_g')[-1].isdigit() else world, names, K, tr) if world != 'sim_kss' else None
    if world == 'sim_kss':
        Gt = R20.named_graph(f'{DATA}/sim_kss_true.json', names)
        G = {'true': Gt, 'reversed': Gt.T.copy(), 'random_orientation': R20.named_graph(f'{DATA}/sim_dbe_mixrnd_true.json', names),
             'transition': (transition_support(tr, K) > 0).astype(np.float32)}
    A = G['true']; G['rewired'] = C.rewire(A, seed=1).astype(np.float32)
    for kind in ('drop', 'add', 'flip'):
        for q in (0.2, 0.5): G[f'{kind}{int(q * 100)}'] = perturb(A, kind, q, 100 + int(q * 100))
    return G


def cmd_audit(world, part):
    df = load(world, 1.0, 0); K = int(df.kc.max()) + 1; names = R14.kc_names(df, K)
    tr = df[df.split == 'train'].reset_index(drop=True); ho = df[df.split != 'train'].reset_index(drop=True)
    G = candidates(world, names, K, tr); d = tr if part == 'discovery' else ho; t = time.time()
    r = E.full_audit(C.Log(d, K), G, D=200, Dk=100, seed=0 if part == 'discovery' else 1)
    r['learners'] = int(d.user.nunique()); r['seconds'] = time.time() - t
    E.jdump(r, f'online_audit_{world}_{part}')


def cmd_loop(world, N=2000, WARM=20, HZ=60):
    W = load_world(world); K = W['K']; df = load(world, 1.0, 0); names = R14.kc_names(df, K)
    tr = df[df.split == 'train'].reset_index(drop=True); G = candidates(world, names, K, tr); G['none'] = np.zeros((K, K), np.float32)
    out = {}
    for g, A in G.items():
        L = learners(world, W, N, 777); last = -np.ones((N, K, 2), int); rr = np.random.default_rng(2024)
        for t in range(WARM):
            ch = L.walk_choice(); y = L.step(ch, walk=True); last[np.arange(N), ch] = np.stack([last[np.arange(N), ch, 1], y], 1)
        m0 = L.m.sum(1).astype(float)
        for t in range(HZ):
            passed = (last == 1).all(2); ch = gated_choice(passed, A, rr.random((N, K)))
            y = L.step(ch); last[np.arange(N), ch] = np.stack([last[np.arange(N), ch, 1], y], 1)
        out[g] = (L.m.sum(1) - m0); print(world, g, round(float(out[g].mean()), 3), flush=True)
    res = dict(world=world, N=N, warm=WARM, horizon=HZ, mean_gain={g: float(v.mean()) for g, v in out.items()})
    def eff(a, b):
        d = a - b; m = float(d.mean()); h = 1.96 * float(d.std(ddof=1)) / np.sqrt(len(d)); return dict(mean=m, ci=[m - h, m + h])
    res['effect_vs_none'] = {g: eff(v, out['none']) for g, v in out.items() if g != 'none'}
    E.jdump(res, f'online_loop_{world}')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'kss': build_kss()
    elif a[0] == 'gatedlog': gen_gated(a[1], float(a[2]))
    elif a[0] == 'audit': cmd_audit(a[1], a[2])
    elif a[0] == 'loop': cmd_loop(a[1])
