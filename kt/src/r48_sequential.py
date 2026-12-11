"""Release 33 (ESWA V14): two-look sequential version of Algorithm 6 (Algorithm 6S), evaluated post hoc on the
released per-case table of the fifth held-out test (results_r45/heldout5_cases.csv). No audit is re-run.

Registered Algorithm 6: look 1 on a 500-learner pilot, look 2 on a fresh follow-up log only, each with the
one-sided bound at z_0.95. A graph with theta = theta_min can then be rejected at either look:
Pr <= 1 - (1 - alpha)^2 = 0.0975.
Algorithm 6S: look 2 pools pilot and follow-up learners (independent samples; inverse-variance weights) and the
two bounds use an alpha-spending split (alpha_1 at look 1, the rest at look 2 given the correlation
rho = SE_pooled / SE_pilot of the two statistics), so Pr(REJECTED at any look | theta >= theta_min) <= alpha."""
import json, os, numpy as np, pandas as pd
from scipy.stats import norm, multivariate_normal
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
TH, ALPHA = 0.01, 0.05

def c2_for(c1, rho, alpha=ALPHA):
    """Look-2 boundary: Pr(Z1 > c1 or Z2 > c2) = alpha for standard bivariate normal with correlation rho."""
    lo, hi = 0.5, 5.0
    mvn = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]])
    for _ in range(60):
        mid = (lo + hi) / 2
        p = 1 - mvn.cdf([c1, mid])          # Pr(Z1 > c1 or Z2 > mid)
        lo, hi = (mid, hi) if p > alpha else (lo, mid)
    return hi

def pr_reject_two_looks(theta, se1, se2, alpha1=0.025, theta_min=TH, alpha=ALPHA):
    """Probability that Algorithm 6S rejects at either look for true dependence theta, pilot SE se1 and
    pooled SE se2 (planning aid; equals alpha at theta = theta_min)."""
    rho = se2 / se1; c1 = norm.ppf(1 - alpha1); c2 = c2_for(c1, rho, alpha)
    m1, m2 = (theta_min - theta) / se1, (theta_min - theta) / se2
    mvn = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]])
    return float(1 - mvn.cdf([c1 - m1, c2 - m2]))

def follow_se(row):
    f = json.load(open(os.path.join(ROOT, 'results_r45', f"follow_{row.world}_p{int(row.pilot)}.json")))[row.graph]
    return f['theta'], f['se'], f['learners']

def main():
    d = pd.read_csv(os.path.join(ROOT, 'results_r45', 'heldout5_cases.csv'))
    rows = []
    for alpha1 in (0.025, 0.035):
        c1 = norm.ppf(1 - alpha1)
        for r in d.itertuples():
            out = dict(world=r.world, family=r.family, pilot=r.pilot, graph=r.graph, cls=r.cls, alpha1=alpha1,
                       registered=r.pilot_outcome if r.pilot_outcome != 'undecided' else f'follow:{r.follow_outcome}')
            if r.pilot_outcome == 'dependence':
                out['seq'] = 'dependence'
            elif r.pilot_theta + c1 * r.pilot_se < TH:
                out['seq'] = 'absent'
            else:
                if isinstance(r.follow_outcome, float):        # registered rule rejected at look 1, no follow-up log
                    out['seq'] = 'undecided_no_followup'
                else:
                    t2, s2, n2 = follow_se(r)
                    w1, w2 = 1 / r.pilot_se ** 2, 1 / s2 ** 2
                    tc, sc = (w1 * r.pilot_theta + w2 * t2) / (w1 + w2), (w1 + w2) ** -0.5
                    rho = sc / r.pilot_se
                    c2 = c2_for(c1, rho)
                    out.update(pooled_theta=tc, pooled_se=sc, rho=rho, c2=c2, follow_n=n2)
                    if r.follow_outcome == 'dependence': out['seq'] = 'dependence'
                    elif tc + c2 * sc < TH: out['seq'] = 'absent'
                    else: out['seq'] = 'undecided'
            rows.append(out)
    R = pd.DataFrame(rows)
    summ = {}
    for a1, g in R.groupby('alpha1'):
        rej = g.seq == 'absent'
        reg_rej = g.registered.isin(['absent', 'follow:absent'])
        s = {'c1': round(float(norm.ppf(1 - a1)), 3),
             'rejected': int(rej.sum()), 'registered_rejected': int(reg_rej.sum()),
             'unsupported_ref': int((rej & g.cls.isin(['DEP+', 'ambiguous'])).sum()),
             'registered_unsupported_ref': int((reg_rej & g.cls.isin(['DEP+', 'ambiguous'])).sum()),
             'true_graphs_rejected': int((rej & (g.graph == 'true')).sum()),
             'registered_true_rejected': int((reg_rej & (g.graph == 'true')).sum()),
             'dep_minus_rejected': int((rej & (g.cls == 'DEP-')).sum()),
             'registered_dep_minus_rejected': int((reg_rej & (g.cls == 'DEP-')).sum()),
             'undecided_final': int(g.seq.isin(['undecided', 'undecided_no_followup']).sum()),
             'undecided_no_followup': int((g.seq == 'undecided_no_followup').sum()),
             'c2_median': round(float(g.c2.median()), 3) if 'c2' in g else None,
             'changed': g[(g.seq == 'absent') != reg_rej][['world', 'pilot', 'graph', 'cls', 'registered', 'seq']].to_dict('records')}
        summ[f'alpha1={a1}'] = s
    for rho in (0.10, 0.18, 0.30, 0.50):
        m = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]])
        summ.setdefault('level_two_looks', {})[f'rho={rho}'] = {
            'fresh_log_only_registered': round(1 - (1 - ALPHA) ** 2, 4),
            'pooled_no_adjustment': round(float(1 - m.cdf([norm.ppf(1 - ALPHA)] * 2)), 4),
            'algorithm_6S': round(pr_reject_two_looks(TH, 1.0, rho), 4)}
    rng = np.random.default_rng(1); N = 400000; mc = {}
    for s1, sf in ((0.012, 0.004), (0.017, 0.006), (0.006, 0.005)):      # SE in probability units
        t1 = rng.normal(TH, s1, N); tf = rng.normal(TH, sf, N)
        w1, wf = s1 ** -2, sf ** -2; t2 = (w1 * t1 + wf * tf) / (w1 + wf); s2 = (w1 + wf) ** -0.5
        c1 = norm.ppf(0.975); c2 = c2_for(c1, s2 / s1)
        six = ((t1 + c1 * s1 < TH) | (t2 + c2 * s2 < TH)).mean()
        reg = ((t1 + norm.ppf(0.95) * s1 < TH) | (tf + norm.ppf(0.95) * sf < TH)).mean()
        mc[f'se1={s1},se_f={sf}'] = {'rho': round(s2 / s1, 2), 'algorithm_6S': round(float(six), 4), 'registered_every_case_followed': round(float(reg), 4)}
    summ['monte_carlo_level_at_theta_min'] = mc
    print(json.dumps(summ, indent=1, default=str))
    os.makedirs(os.path.join(ROOT, 'results_r48'), exist_ok=True)
    R.to_csv(os.path.join(ROOT, 'results_r48', 'sequential_cases.csv'), index=False)
    json.dump(summ, open(os.path.join(ROOT, 'results_r48', 'sequential.json'), 'w'), indent=1, default=str)

if __name__ == '__main__':
    main()
