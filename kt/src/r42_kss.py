"""Release 28 (ESWA V9): why GraphAudit certifies nothing in the KSS worlds (diagnostic, registered as secondary in
prereg/r42_orientation.json).

Fresh learners of world test_kss_3101 (EduSim KSS learner, warm-up walk policy of release 26), drawn in chunks of
4,000 learners with seeds 6161 + chunk, 200 answers each. The true graph and its reversal are audited on logs of
2,000 (8 disjoint), 4,000 (4), 8,000 (2) and 16,000 (1) learners. Reported: theta-hat of the true graph, the share of
logs on which it passes both dependence tiers, and the orientation tiers.

Usage: python r42_kss.py gen <chunk>      (chunk 0..3)
       python r42_kss.py audit <size> <i>
       python r42_kss.py analyse
"""
import os, sys, json, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C, r38_exp as E, r40_worlds as TW, r38_online as O

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{ROOT}/results_r42'; os.makedirs(OUT, exist_ok=True)
WORLD = 'test_kss_3101'; CH = 4000


def gen(chunk):
    W = TW.load_world(WORLD); L = TW.learners(WORLD, W, CH, 6161 + int(chunk)); Q = np.zeros((CH, 200), int); Y = np.zeros((CH, 200), int)
    for t in range(200):
        ch = L.walk_choice(); Q[:, t] = ch; Y[:, t] = L.step(ch, walk=True)
    df = pd.DataFrame({'user': np.repeat([f'c{chunk}u{u:05d}' for u in range(CH)], 200), 'kc': Q.ravel(), 'correct': Y.ravel(),
                       'order': np.tile(np.arange(200), CH)})
    df.to_parquet(f'{OUT}/kss_chunk{chunk}.parquet'); print('chunk', chunk, 'correct', round(float(Y.mean()), 3), flush=True)


def audit(size, i):
    size, i = int(size), int(i); per = size // 2000
    df = pd.concat([pd.read_parquet(f'{OUT}/kss_chunk{c}.parquet') for c in range(4)]); users = df.user.unique()
    sel = set(users[i * size:(i + 1) * size]); d = df[df.user.isin(sel)].reset_index(drop=True)
    W = TW.load_world(WORLD); A = W['A'].astype(np.float32); K = W['K']; t = time.time()
    r = E.full_audit(C.Log(d, K), {'true': A, 'reversed': A.T.copy()}, D=100, Dk=60, M=200, seed=i)
    r.update(learners=len(sel), seconds=time.time() - t)
    json.dump(r, open(f'{OUT}/kss_power_n{size}_i{i}.json', 'w'), indent=1, default=float); print(size, i, round(time.time() - t), flush=True)


def analyse():
    out = {}
    for size, n in ((2000, 8), (4000, 4), (8000, 2), (16000, 1)):
        rs = [json.load(open(f'{OUT}/kss_power_n{size}_i{i}.json')) for i in range(n) if os.path.exists(f'{OUT}/kss_power_n{size}_i{i}.json')]
        if not rs: continue
        t = [r['true'] for r in rs]; rv = [r['reversed'] for r in rs]
        dep = lambda x: x['p_rew'] <= .05 and x['p_seq'] <= .05
        out[size] = dict(logs=len(rs), theta_true=float(np.mean([x['theta'] for x in t])), z_rew=float(np.mean([x['z_rew'] for x in t])),
                         dependence_pass=sum(dep(x) for x in t), omega_pass=sum((x.get('p_omega_ind') or 1) <= .05 for x in t),
                         kappa_pass=sum(x['p_kappa'] <= .05 for x in t), reversed_omega=sum((x.get('p_omega_ind') or 1) <= .05 for x in rv),
                         reversed_kappa=sum(x['p_kappa'] <= .05 for x in rv))
        print(size, out[size])
    json.dump(out, open(f'{OUT}/kss_power.json', 'w'), indent=1)


if __name__ == '__main__':
    a = sys.argv[1:]
    {'gen': lambda: gen(a[1]), 'audit': lambda: audit(a[1], a[2]), 'analyse': analyse}[a[0]]()
