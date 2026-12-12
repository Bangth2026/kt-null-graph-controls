"""Release 37 (ESWA V18): level of REJECTED (Algorithm 6, t boundary) when the jackknife SE is calibrated on the log
itself, and the shortfall of n_hat when Eq. (5) keeps z quantiles. Not registered; no registered result changes.

  python r52_calibrate.py      # results_r52/calibration.json

Setting: theta_hat ~ N(theta_min, sigma^2) at the boundary; SE^2 = f^2 sigma^2 chi2_19 / 19 (20 jackknife groups).
The team estimates f from G graphs audited on m disjoint pilots of its own log, f_hat = sqrt(mean SE^2 / mean var),
and divides the SE by f_hat when f_hat < 1 (graphaudit_reject.algorithm6(..., f=f_hat)). The level is that of a new
audit on an independent pilot. G = 22 as on the real logs of Supplementary S15; m = 3 and 8 as there, and m = 5.
"""
import os, json, numpy as np
from scipy.stats import norm, t as tdist
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{ROOT}/results_r52'; os.makedirs(OUT, exist_ok=True)
A, GR = 0.05, 20; T19 = tdist.ppf(1 - A, GR - 1); Z = norm.ppf(1 - A)


def level(f, m, G=22, reps=400000, seed=0, calibrate=True):
    rng = np.random.default_rng(seed)
    if calibrate:
        th = rng.normal(0, 1, (reps, G, m)); se2 = f ** 2 * rng.chisquare(GR - 1, (reps, G, m)) / (GR - 1)
        fh = np.sqrt(se2.mean((1, 2)) / th.var(axis=2, ddof=1).mean(1))
        scale = np.where(fh < 1, 1 / fh, 1.0)
    else:
        scale = np.ones(reps); fh = np.full(reps, np.nan)
    x = rng.normal(0, 1, reps); se = f * np.sqrt(rng.chisquare(GR - 1, reps) / (GR - 1)) * scale
    rej = x + T19 * se < 0
    # power cost: probability of rejecting a graph without dependence 2 SE-units below theta_min (theta = theta_min - 2 sigma)
    rej0 = (x - 2) + T19 * se < 0
    return dict(level=float(rej.mean()), reject_at_minus_2sd=float(rej0.mean()),
                share_scaled=float(np.mean(fh < 1)) if calibrate else 0.0, f_hat_median=float(np.nanmedian(fh)) if calibrate else None)


def main():
    res = {'t19': float(T19), 'eq5_t_over_z': float(((T19 + tdist.ppf(0.8, GR - 1)) / (Z + norm.ppf(0.8))) ** 2), 'cases': {}}
    for f in (0.85, 0.93, 1.0, 1.1, 1.27):
        res['cases'][f'{f}'] = {'t_only': level(f, 3, calibrate=False)}
        for m in (3, 5, 8):
            res['cases'][f'{f}'][f'calibrated_m{m}'] = level(f, m, seed=m)
        print(f, json.dumps(res['cases'][f'{f}']), flush=True)
    json.dump(res, open(f'{OUT}/calibration.json', 'w'), indent=1); print(res['eq5_t_over_z'])


if __name__ == '__main__':
    main()
