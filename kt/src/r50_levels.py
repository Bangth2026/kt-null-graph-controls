"""Release 35 (ESWA V16): levels of Algorithm 7 as composed with Algorithm 5, with data-dependent stage sizes, and a
planning variant that uses the boundary of the next look (simulation only; no registered result changes).

  python r50_levels.py composition   # Z1: Algorithm 7 alone vs. after a fixed-level first test (fixed stages 500/4,000/8,000)
  python r50_levels.py adaptive      # Z4: levels with the stage sizes Algorithm 7 itself plans, per case of the sixth test
  python r50_levels.py replay        # Z3: registered planning vs. next-boundary planning, cases of the sixth test at their reference theta
  python r50_levels.py finite      # Z4: level of REJECTED under jackknife-SE scenarios; t quantiles
  python r50_levels.py normal        # Z4: normal approximation of the rewired p-value on every archived stage audit
Outputs results_r50/*.json.
"""
import os, sys, json, glob, numpy as np
from scipy.stats import norm, multivariate_normal, t as student_t
from scipy.interpolate import RegularGridInterpolator
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r49_seqaudit as SA
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{ROOT}/results_r50'; os.makedirs(OUT, exist_ok=True)
A, TMIN, ZP = SA.ALPHA, SA.THETA_MIN, norm.ppf(SA.POWER)
S1, S2, S3 = SA.SPEND


def _b2(r, b1):
    R = np.array([[1, r], [r, 1]]); mvn = multivariate_normal(np.zeros(2), R); p1 = norm.cdf(b1); lo, hi = 0.0, 6.0
    for _ in range(40):
        m = (lo + hi) / 2; lo, hi = (m, hi) if p1 - mvn.cdf([b1, m]) > S2 else (lo, m)
    return hi


def _b3(r12, r23, b1, b2):
    r13 = r12 * r23; R = np.array([[1, r12, r13], [r12, 1, r23], [r13, r23, 1]])
    p2 = multivariate_normal(np.zeros(2), R[:2, :2]).cdf([b1, b2]); mvn = multivariate_normal(np.zeros(3), R); lo, hi = 0.0, 6.0
    for _ in range(30):
        m = (lo + hi) / 2; lo, hi = (m, hi) if p2 - mvn.cdf([b1, b2, m]) > S3 else (lo, m)
    return hi


def tables(b1):
    """Boundaries of looks 2 and 3 as functions of r12 = sqrt(I1/I2) and r23 = sqrt(I2/I3), first boundary b1."""
    f = f'{OUT}/grid_b1_{b1:.4f}.npz'
    if os.path.exists(f):
        z = np.load(f); g, B2, B3 = z['g'], z['B2'], z['B3']
    else:
        g = np.linspace(0.02, 0.98, 25); B2 = np.array([_b2(r, b1) for r in g])
        B3 = np.array([[_b3(r12, r23, b1, B2[i]) for r23 in g] for i, r12 in enumerate(g)]); np.savez(f, g=g, B2=B2, B3=B3)
    f2 = lambda r: np.interp(np.clip(r, g[0], g[-1]), g, B2)
    I3 = RegularGridInterpolator((g, g), B3)
    f3 = lambda r12, r23: I3(np.c_[np.clip(r12, g[0], g[-1]), np.clip(r23, g[0], g[-1])])
    return f2, f3


def simulate(se_u, nsd_u, theta, reps, rng, first_dep=None, first_rej=None, plan='registered', noise=True, sd_true=None, tcorr=False):
    """Run Algorithm 7 on `reps` simulated graphs with unit (500-learner) jackknife SE se_u and rewired-null SD nsd_u.
    theta: true dependence. Stage statistic theta_hat_k ~ N(theta, sd_k^2) with sd_k the null SD when theta == 0
    (exchangeable graph) and the SE otherwise. first_dep / first_rej: boundaries actually used at look 1 (default
    those of Algorithm 7, z_{1-alpha/2}); later boundaries are always those Algorithm 7 computes assuming its own
    first boundary. plan: 'registered' (z_{1-alpha}) or 'next' (z_{1-alpha/4}) in the planning formula.
    Returns decisions (0 undecided, 1 dependence, 2 rejected), looks and learners."""
    b1 = norm.ppf(1 - S1); f2, f3 = TAB[b1]
    d1 = b1 if first_dep is None else first_dep; c1 = b1 if first_rej is None else first_rej
    zplan = norm.ppf(1 - A) if plan == 'registered' else norm.ppf(1 - S3)
    sd_u = (nsd_u if theta == 0 else se_u) if sd_true is None else sd_true
    n = np.full(reps, 500.0); N = n.copy(); dec = np.zeros(reps, int); look = np.zeros(reps, int)
    wR = np.zeros(reps); wD = np.zeros(reps); sR = np.zeros(reps); sD = np.zeros(reps); infR, infD = [], []
    active = np.ones(reps, bool)
    for k in (1, 2, 3):
        f = np.sqrt(500 / n); th = rng.normal(theta, sd_u * f)
        se = se_u * f * (np.sqrt(rng.chisquare(19, reps) / 19) if noise else 1)
        ns = nsd_u * f * (np.sqrt(rng.chisquare(199, reps) / 199) if noise else 1)
        wR += 1 / se ** 2; wD += 1 / ns ** 2; sR += th / se ** 2; sD += th / ns ** 2
        infR.append(wR.copy()); infD.append(wD.copy())
        T, S = sR / wR, wR ** -0.5; U, V = sD / wD, wD ** -0.5
        if k == 1: dk, ck = np.full(reps, d1), np.full(reps, c1)
        elif k == 2:
            dk = f2(np.sqrt(infD[0] / infD[1])); ck = f2(np.sqrt(infR[0] / infR[1]))
        else:
            dk = f3(np.sqrt(infD[0] / infD[1]), np.sqrt(infD[1] / infD[2])); ck = f3(np.sqrt(infR[0] / infR[1]), np.sqrt(infR[1] / infR[2]))
        if tcorr: ck = student_t.ppf(norm.cdf(ck), 19 * k)
        dep = active & (U / V > dk); rej = active & ~dep & ((TMIN - T) / S > ck)
        dec[dep] = 1; dec[rej] = 2; look[dep | rej] = k; active &= ~(dep | rej)
        if k == 3: break
        nhat = np.ceil(N * ((zplan + ZP) * S / TMIN) ** 2)
        nxt = np.maximum(nhat, 250) if k == 1 else np.maximum(nhat - N, np.ceil(N / 2))
        n = np.minimum(SA.CAPS[k], nxt); N = np.where(active, N + n, N)
    look[active] = 3
    return dec, look, N


TAB = {}


def init():
    b1 = norm.ppf(1 - S1); TAB[b1] = tables(b1)


def composition(reps=2_000_000, seed=7):
    init(); rng = np.random.default_rng(seed); se_u, nsd_u = 0.012, 0.009; out = {}
    # fixed stage sizes 500 / 4,000 / 8,000 as in S17: emulate by noise-free SE and fixed sizes
    def fixed(theta, d1, c1):
        b1 = norm.ppf(1 - S1); f2, f3 = TAB[b1]; ns = np.array([500, 4000, 8000.])
        sd = (nsd_u if theta == 0 else se_u) * np.sqrt(500 / ns); se = se_u * np.sqrt(500 / ns); nsd = nsd_u * np.sqrt(500 / ns)
        th = rng.normal(theta, sd, size=(reps, 3)); iR = np.cumsum(1 / se ** 2); iD = np.cumsum(1 / nsd ** 2)
        dB = [d1, float(f2(np.sqrt(iD[0] / iD[1]))), float(f3(np.sqrt(iD[0] / iD[1]), np.sqrt(iD[1] / iD[2]))[0])]
        cB = [c1, float(f2(np.sqrt(iR[0] / iR[1]))), float(f3(np.sqrt(iR[0] / iR[1]), np.sqrt(iR[1] / iR[2]))[0])]
        stop = np.zeros(reps, bool); D = np.zeros(reps, bool); Rj = np.zeros(reps, bool)
        for k in range(3):
            T = (th[:, :k + 1] / se[:k + 1] ** 2).sum(1) / iR[k]; U = (th[:, :k + 1] / nsd[:k + 1] ** 2).sum(1) / iD[k]
            dep = ~stop & (U * np.sqrt(iD[k]) > dB[k]); rej = ~stop & ~dep & ((TMIN - T) * np.sqrt(iR[k]) > cB[k])
            D |= dep; Rj |= rej; stop |= dep | rej
        return float(D.mean()), float(Rj.mean()), [round(x, 3) for x in dB], [round(x, 3) for x in cB]
    z1, z2 = norm.ppf(1 - A), norm.ppf(1 - S1)
    for name, d1, c1 in (('alg7_alone', z2, z2), ('rewired_test_at_alpha_then_alg7', z1, z2), ('alg6_at_alpha_then_alg7', z2, z1)):
        dz = fixed(0.0, d1, c1); dm = fixed(TMIN, d1, c1)
        out[name] = {'dependence_at_theta0': dz[0], 'rejected_at_theta_min': dm[1], 'dep_boundaries': dz[2], 'rej_boundaries': dm[3]}
    json.dump(out, open(f'{OUT}/composition.json', 'w'), indent=1); print(json.dumps(out, indent=1))


def cases():
    import pandas as pd
    D = pd.read_csv(f'{ROOT}/results_r49/heldout6_cases.csv'); rows = []
    for _, r in D.iterrows():
        R = json.load(open(f'{ROOT}/results_r49/h6_{r.world}_p{r.pilot}.json'))[r.graph]; s = R['stages'][0]
        rows.append(dict(case=f'{r.world}_p{r.pilot}_{r.graph}', se_u=s['se'], nsd_u=s['null_sd'], ref_theta=r.ref_theta, cls=r.cls,
                         obs_sizes=[int(x['learners']) for x in R['stages']]))
    return rows


def adaptive(reps=20000, seed=11):
    init(); rng = np.random.default_rng(seed); C = cases(); res = {'per_case': []}
    for plan in ('registered', 'next'):
        L0, L1 = [], []
        for c in C:
            d0, _, _ = simulate(c['se_u'], c['nsd_u'], 0.0, reps, rng, plan=plan)
            d1, _, _ = simulate(c['se_u'], c['nsd_u'], TMIN, reps, rng, plan=plan)
            L0.append(float((d0 == 1).mean())); L1.append(float((d1 == 2).mean()))
        res[plan] = {'dependence_at_theta0': {'mean': float(np.mean(L0)), 'min': float(np.min(L0)), 'max': float(np.max(L0))},
                     'rejected_at_theta_min': {'mean': float(np.mean(L1)), 'min': float(np.min(L1)), 'max': float(np.max(L1))}}
        if plan == 'registered': res['per_case'] = [dict(case=c['case'], dep0=a, rej_min=b) for c, a, b in zip(C, L0, L1)]
    # with the stage sizes observed in the sixth test held fixed (cases that reached look 2 or 3)
    b1 = norm.ppf(1 - S1); f2, f3 = TAB[b1]; Lf0, Lf1 = [], []
    for c in C:
        sz = np.array(c['obs_sizes'], float)
        if len(sz) < 2: continue
        for theta, store in ((0.0, Lf0), (TMIN, Lf1)):
            sd = (c['nsd_u'] if theta == 0 else c['se_u']) * np.sqrt(500 / sz); se = c['se_u'] * np.sqrt(500 / sz); nsd = c['nsd_u'] * np.sqrt(500 / sz)
            th = rng.normal(theta, sd, size=(reps, len(sz))); iR = np.cumsum(1 / se ** 2); iD = np.cumsum(1 / nsd ** 2)
            dB = [b1, float(f2(np.sqrt(iD[0] / iD[1])))] + ([float(f3(np.sqrt(iD[0] / iD[1]), np.sqrt(iD[1] / iD[2]))[0])] if len(sz) == 3 else [])
            cB = [b1, float(f2(np.sqrt(iR[0] / iR[1])))] + ([float(f3(np.sqrt(iR[0] / iR[1]), np.sqrt(iR[1] / iR[2]))[0])] if len(sz) == 3 else [])
            stop = np.zeros(reps, bool); hit = np.zeros(reps, bool)
            for k in range(len(sz)):
                T = (th[:, :k + 1] / se[:k + 1] ** 2).sum(1) / iR[k]; U = (th[:, :k + 1] / nsd[:k + 1] ** 2).sum(1) / iD[k]
                dep = ~stop & (U * np.sqrt(iD[k]) > dB[k]); rej = ~stop & ~dep & ((TMIN - T) * np.sqrt(iR[k]) > cB[k])
                hit |= dep if theta == 0 else rej; stop |= dep | rej
            store.append(float(hit.mean()))
    res['observed_sizes'] = {'cases': len(Lf0), 'dependence_at_theta0': [float(np.min(Lf0)), float(np.max(Lf0))],
                             'rejected_at_theta_min': [float(np.min(Lf1)), float(np.max(Lf1))]}
    json.dump(res, open(f'{OUT}/adaptive_levels.json', 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'per_case'}, indent=1))


def replay(reps=20000, seed=13):
    """Each case of the sixth test simulated at its reference theta with its pilot SEs; registered vs next-boundary planning."""
    init(); rng = np.random.default_rng(seed); C = cases(); res = {}
    for plan in ('registered', 'next'):
        dec_all, look_all, N_all, cls_all = [], [], [], []
        for c in C:
            th = c['ref_theta']
            d, l, N = simulate(c['se_u'], c['nsd_u'], th, reps, rng, plan=plan, sd_true=c['se_u'])
            dec_all.append(d); look_all.append(l); N_all.append(N); cls_all += [c['cls']] * reps
        d = np.concatenate(dec_all); l = np.concatenate(look_all); N = np.concatenate(N_all); cl = np.array(cls_all)
        res[plan] = {'decided': float((d > 0).mean()), 'decided_by_look2': float(((d > 0) & (l <= 2)).mean()),
                     'reach_look3': float((l == 3).mean()), 'learners_mean': float(N.mean()),
                     'dep_plus_rejected': float(((d == 2) & (cl == 'DEP+')).mean() * 90), 'ambiguous_rejected': float(((d == 2) & (cl == 'ambiguous')).mean() * 90),
                     'per_case_learners_mean_by_class': {k: float(N[cl == k].mean()) for k in ('DEP+', 'ambiguous', 'DEP-')}}
    json.dump(res, open(f'{OUT}/replay_planning.json', 'w'), indent=1); print(json.dumps(res, indent=1))


def normal():
    out = []
    def walk(o):
        if isinstance(o, dict):
            if all(k in o for k in ('theta', 'se', 'null_sd', 'p_rew')): out.append((o['theta'], o['null_sd'], o['p_rew'], o.get('learners') or np.nan))
            else: [walk(v) for v in o.values()]
        elif isinstance(o, list): [walk(v) for v in o]
    for d in ('results_r45', 'results_r48', 'results_r49'):
        for f in glob.glob(f'{ROOT}/{d}/*.json'): walk(json.load(open(f)))
    X = np.unique(np.array(out, float), axis=0); p = X[:, 2]; pn = 1 - norm.cdf(X[:, 0] / X[:, 1]); m = (p > 0.004) & (p < 0.996); s5 = X[:, 3] == 500
    res = {'stage_audits': len(X), 'at_500_learners': int(s5.sum()),
           'disagreements': {str(lv): int(((p <= lv) != (pn <= lv)).sum()) for lv in (0.05, 0.025, 0.01)},
           'disagreements_500': {str(lv): int((((p <= lv) != (pn <= lv)) & s5).sum()) for lv in (0.05, 0.025)},
           'abs_diff_midrange': {'median': float(np.median(abs(p - pn)[m])), 'p95': float(np.percentile(abs(p - pn)[m], 95)), 'max': float(abs(p - pn)[m].max())}}
    json.dump(res, open(f'{OUT}/normal_approx.json', 'w'), indent=1); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    if sys.argv[1] != 'finite':
        {'composition': composition, 'adaptive': adaptive, 'replay': replay, 'normal': normal}[sys.argv[1]]()


def finite(reps=20000, seed=5):
    """Level of REJECTED at theta_min under jackknife-SE scenarios (Supplementary S18.2) and the effect of t quantiles on
    the sixth test's rejections."""
    from scipy.stats import t as tdist
    init(); rng = np.random.default_rng(seed); C = cases(); res = {}
    for lab, kw, f in (('noise_free_se', dict(noise=False), None), ('unbiased_se', {}, None), ('se_1.2x_spread', {}, 1.2),
                       ('se_1.5x_spread', {}, 1.5), ('unbiased_se_t_quantiles', dict(tcorr=True), None)):
        r = [float((simulate(c['se_u'], c['nsd_u'], TMIN, reps, rng, sd_true=None if f is None else c['se_u'] / f, **kw)[0] == 2).mean()) for c in C]
        res[lab] = {'mean': float(np.mean(r)), 'min': float(np.min(r)), 'max': float(np.max(r))}
    ch, n = [], 0
    for fn in sorted(glob.glob(f'{ROOT}/results_r49/h6_*.json')):
        R = json.load(open(fn))
        for g in ('true', 'reversed', 'rewired'):
            for s in R[g]['seq']:
                if s['decision'] == 'absent':
                    n += 1; ct = float(tdist.ppf(norm.cdf(s['c']), 19 * s['look']))
                    if s['zR'] <= ct: ch.append(dict(file=os.path.basename(fn), graph=g, look=s['look'], zR=s['zR'], c=s['c'], c_t=ct))
    res['sixth_test_rejections'] = n; res['postponed_by_t'] = ch
    json.dump(res, open(f'{OUT}/finite_sample.json', 'w'), indent=1); print(json.dumps(res, indent=1))


if __name__ == '__main__' and sys.argv[1] == 'finite':
    finite()


def look_t(stages, n_total):
    """Release option (Supplementary S18.2): Algorithm 7's look with t quantiles (19k degrees of freedom) for the
    rejection boundary; the registered r49_seqaudit.look is unchanged and remains the default."""
    from scipy.stats import t as tdist
    out = SA.look(stages, n_total); k = out['look']
    out['c'] = float(tdist.ppf(norm.cdf(out['c']), 19 * k))
    if out['decision'] == 'absent' and out['zR'] <= out['c']:
        out['decision'] = 'undecided' if k == SA.K else 'continue'
        if k < SA.K:
            nxt = max(out['n_hat'], 250) if k == 1 else max(out['n_hat'] - n_total, int(np.ceil(n_total / 2)))
            out['next_n'] = int(min(SA.CAPS[k], nxt))
    return out
