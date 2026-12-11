"""Release 26: held-out test worlds for GraphAudit-R.

Ten worlds that no earlier release used. Two new true graphs, each a random local graph on the 59 KCs of DBE-KT22 with
the size and curriculum locality of the instructor relations and no edge in common with them (r25_sim.matched_graph,
seeds 3101 and 3102). Five learner families on each: BKT with gating (as sim-DBE), BKT with a wide walk (sim-DBE-mix),
graded PFA learner (sim-PFA-mix), graded learner whose learning ignores prerequisites (sim-PFA-mix0) and the EduSim KSS
learner (sim-KSS). New random streams: logs with seed 5151 (release 24: 4242), fresh learners of the online test with
seed 778 and sequencer keys with seed 2025 (release 24: 777 and 2024). Candidates are built as in release 24, the
random orientation from seed 3200 + graph seed.

Usage: python r40_worlds.py build        writes data/test_<family>_<seed>.parquet, _world.npz, _true.json
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r20_sim as S, r22_sim as M, r25_sim as P
import r38_online as O
import ga_core as C
from r35_ngselect import transition_support

DATA = S.DATA
FAMILIES = ('bkt', 'mix', 'pfa', 'pfa0', 'kss')
SEEDS = (3101, 3102)
TEST_WORLDS = [f'test_{f}_{s}' for s in SEEDS for f in FAMILIES]


def parse(world):
    _, fam, seed = world.split('_'); return fam, int(seed)


def load_world(world):
    z = np.load(f'{DATA}/{world}_world.npz'); W = {k: z[k] for k in z.files}; W['K'] = len(W['g'])
    W['names'] = S.load_world('sim_dbe')['names']; return W


def learners(world, W, n, seed):
    fam, _ = parse(world); K = W['K']
    if fam == 'kss': return O.KSSLearners(W, n, seed)
    if fam == 'bkt': return S.Learners(W, n, seed)
    if fam == 'mix': return M.MixLearners(W, n, seed, K / 3)
    P.RHO = 1.0 if fam == 'pfa0' else 0.05
    return P.PFALearners(W, n, seed, K / 3)


def build():
    base = S.load_world('sim_dbe'); K = base['K']; names = base['names']
    kss = np.load(f'{DATA}/sim_kss_world.npz')['kss_diff']
    for seed in SEEDS:
        A = P.matched_graph(base, seed=seed)
        for fam in FAMILIES:
            w = f'test_{fam}_{seed}'; W = dict(base); W['A'] = A; W['kss_diff'] = kss
            np.savez_compressed(f'{DATA}/{w}_world.npz', **{k: W[k] for k in ('A', 'g', 's', 'l', 'pi', 'order', 'rank', 'kss_diff')})
            json.dump({'note': f'true graph of {w} (r40_worlds.py)', 'pairs': [(names[i], names[j]) for i, j in zip(*np.nonzero(A))]},
                      open(f'{DATA}/{w}_true.json', 'w'))
            L = learners(w, W, 3000, 5151); Q = np.zeros((3000, 200), int); Y = np.zeros((3000, 200), int)
            for t in range(200):
                ch = L.walk_choice(); Q[:, t] = ch; Y[:, t] = L.step(ch, walk=True)
            O.write_log(w, W, Q, Y)
            print(w, 'edges', int(A.sum()), 'shared with G*', int(((A > 0) & (base['A'] > 0)).sum()), 'correct', round(Y.mean(), 3), flush=True)


def candidates(world, names, K, tr):
    fam, seed = parse(world); A = load_world(world)['A'].astype(np.float32)
    rng = np.random.default_rng(3200 + seed); R = A.copy(); s, d = np.nonzero(A); f = rng.random(len(s)) < 0.5
    R[s[f], d[f]] = 0; R[d[f], s[f]] = 1
    G = {'true': A, 'reversed': A.T.copy(), 'random_orientation': R, 'transition': (transition_support(tr, K) > 0).astype(np.float32)}
    G['rewired'] = C.rewire(A, seed=1).astype(np.float32)
    for kind in ('drop', 'add', 'flip'):
        for q in (0.2, 0.5): G[f'{kind}{int(q * 100)}'] = O.perturb(A, kind, q, 100 + int(q * 100))
    return G


if __name__ == '__main__':
    if sys.argv[1] == 'build': build()
