"""Release 30 (ESWA V11): Algorithm 6, the decisive-sample rule that replaces the calibrated n* of Algorithm 5.

When a graph does not beat its rewirings on the discovery learners (line 8 of Algorithm 5), the calibrated rule of
V10 rejects it if the log has at least n* learners, n* being calibrated on simulated learner families. That
calibration does not transfer to a learner model it was not run on (KSS: n* = 102-205 calibrated, about 23,000
needed). Algorithm 6 decides from the log itself:

  theta_hat, se      dependence beyond rewirings and its grouped-jackknife standard error over learners (20 groups)
  U = theta_hat + z_{1-alpha} se                        one-sided upper bound
  REJECTED     if U < theta_min                         (no dependence of the smallest size of interest)
  COLLECT-DATA otherwise, with n_hat = n (z_{1-alpha} + z_pi)^2 se^2 / theta_min^2
n_hat is the number of discovery learners at which, with probability pi, the log either shows dependence (if
theta >= theta_min) or rules it out (if theta = 0). theta_min = 1 percentage point by default.

Usage: python r45_absence.py dev        development check on the archived KSS logs of release 28 (results_r42)
"""
import os, sys, json, time, numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C, r40_worlds as TW

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{ROOT}/results_r45'; os.makedirs(OUT, exist_ok=True)
THETA_MIN = 0.01; ALPHA = 0.05; POWER = 0.8


def decide(log, graphs, M=500, seed=0, theta_min=THETA_MIN, alpha=ALPHA, power=POWER, groups=20):
    a = C.audit(log, graphs, M=M, D=0, sym=False, seed=seed)
    jk = C.jackknife(log, graphs, groups=groups, M=200, seed=seed)
    za, zp = norm.ppf(1 - alpha), norm.ppf(power); n = int(log.N); out = {}
    for g in graphs:
        th, se = a[g]['theta'], jk[g]['theta']['se']; U = th + za * se
        res = 'dependence' if a[g]['p_rew'] <= alpha else ('absent' if U < theta_min else 'undecided')
        out[g] = dict(theta=th, se=se, upper=U, p_rew=a[g]['p_rew'], z_rew=a[g]['z_rew'], null_sd=a[g]['S_null_sd'], outcome=res,
                      n_hat=int(np.ceil(n * ((za + zp) * se / theta_min) ** 2)), learners=n)
    return out


def dev():
    R42 = f'{ROOT}/results_r42'; W = TW.load_world('test_kss_3101'); A = W['A'].astype(np.float32)
    df = pd.concat([pd.read_parquet(f'{R42}/kss_chunk{c}.parquet') for c in range(4)]); users = df.user.unique(); res = {}
    for size, n in ((2000, 8), (4000, 4), (8000, 2)):
        for i in range(n):
            d = df[df.user.isin(set(users[i * size:(i + 1) * size]))].reset_index(drop=True); t = time.time()
            r = decide(C.Log(d, W['K']), {'true': A, 'reversed': A.T.copy(), 'rewired': C.rewire(A, seed=1).astype(np.float32)}, seed=i)
            res[f'{size}_{i}'] = r; print(size, i, {g: (round(100 * v['theta'], 2), round(100 * v['se'], 2), v['outcome'], v['n_hat']) for g, v in r.items()}, round(time.time() - t), flush=True)
    json.dump(res, open(f'{OUT}/dev_kss.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    {'dev': dev}[sys.argv[1]]()
