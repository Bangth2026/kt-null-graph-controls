"""Release 29/30: secondary analysis registered in prereg/r43_heldout4.json ("KSS"), run in release 30.

Chunks 4-15 of world test_kss_3101 (seeds 6161 + chunk, 4,000 learners x 200 answers each, generator of r42_kss.py)
form three further logs of 16,000 learners (i = 1, 2, 3). With log 0 of release 28 they form two discovery/confirmation
pairs, (0, 1) and (2, 3). Reported: every tier for the true and the reversed graph on each log, and the verdict on each
pair. Registered prediction: the reversed graph is certified on neither pair.

The world file is rebuilt from the archived sim_dbe world (graphs_r20/sim_dbe_world.npz) by rebuild_worlds.py; chunk 0
regenerated this way is identical to results_r42/kss_chunk0.parquet (checked by rebuild_worlds.py verify).

Usage: python r43_kss.py gen <chunk> | audit <i> | analyse
"""
import os, sys, json, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C, r38_exp as E, r40_worlds as TW

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{ROOT}/results_r44'; os.makedirs(OUT, exist_ok=True)
R42 = f'{ROOT}/results_r42'; WORLD = 'test_kss_3101'; CH = 4000


def chunk_file(c): return f'{R42}/kss_chunk{c}.parquet' if c < 4 else f'{OUT}/kss_chunk{c}.parquet'


def gen(chunk):
    c = int(chunk); W = TW.load_world(WORLD); L = TW.learners(WORLD, W, CH, 6161 + c)
    Q = np.zeros((CH, 200), int); Y = np.zeros((CH, 200), int)
    for t in range(200):
        ch = L.walk_choice(); Q[:, t] = ch; Y[:, t] = L.step(ch, walk=True)
    pd.DataFrame({'user': np.repeat([f'c{c}u{u:05d}' for u in range(CH)], 200), 'kc': Q.ravel(), 'correct': Y.ravel(),
                  'order': np.tile(np.arange(200), CH)}).to_parquet(chunk_file(c))
    print('chunk', c, 'correct', round(float(Y.mean()), 3), flush=True)


def audit(i):
    i = int(i); d = pd.concat([pd.read_parquet(chunk_file(c)) for c in range(4 * i, 4 * i + 4)]).reset_index(drop=True)
    W = TW.load_world(WORLD); A = W['A'].astype(np.float32); t = time.time()
    r = E.full_audit(C.Log(d, W['K']), {'true': A, 'reversed': A.T.copy()}, D=100, Dk=60, M=200, seed=100 + i)
    r.update(learners=int(d.user.nunique()), seconds=time.time() - t)
    json.dump(r, open(f'{OUT}/kss16k_i{i}.json', 'w'), indent=1, default=float); print('log', i, round(time.time() - t), flush=True)


def analyse():
    logs = {0: json.load(open(f'{R42}/kss_power_n16000_i0.json'))}
    for i in (1, 2, 3): logs[i] = json.load(open(f'{OUT}/kss16k_i{i}.json'))
    tier = lambda x: dict(rew=x['p_rew'] <= .05, seq=x['p_seq'] <= .05, omega=(x.get('p_omega_ind') or 1) <= .05, kappa=x['p_kappa'] <= .05)
    out = {'logs': {i: {g: dict(theta=r[g]['theta'], z_rew=r[g]['z_rew'], p_rew=r[g]['p_rew'], p_seq=r[g]['p_seq'],
                                p_omega=r[g].get('p_omega_ind'), p_kappa=r[g]['p_kappa'], **tier(r[g])) for g in ('true', 'reversed')} for i, r in logs.items()}}
    out['pairs'] = {}
    for a, b in ((0, 1), (2, 3)):
        out['pairs'][f'{a}-{b}'] = {g: all(all(tier(logs[x][g]).values()) for x in (a, b)) for g in ('true', 'reversed')}
    out['prediction_reversed_certified_on_neither_pair'] = not any(v['reversed'] for v in out['pairs'].values())
    json.dump(out, open(f'{OUT}/kss16k.json', 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    a = sys.argv[1:]; {'gen': lambda: gen(a[1]), 'audit': lambda: audit(a[1]), 'analyse': analyse}[a[0]]()
