"""Release 31 (ESWA V12): re-analysis of the fifth held-out test from its released per-case table.

No new data are generated. Everything is computed from results_r45/heldout5_cases.csv and results_r45/ref_*.json.

  sensitivity   theta_min = 0.5, 1, 2 points (replaces the unreleased computation behind Supplementary S14.2)
  labels        decisions by generator label (true, reversed, rewired graph) instead of reference class
  quantile      Algorithm 6 with the t(19) quantile instead of the normal one (20 jackknife groups)
  bias          pilot estimate minus reference estimate, by graph (shared-bias check of the reference classes)

Usage: python r46_reanalyse5.py      writes results_r46/reanalyse5.json
"""
import os, json, numpy as np, pandas as pd
from scipy.stats import norm, t, binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R45, OUT = f'{ROOT}/results_r45', f'{ROOT}/results_r46'
os.makedirs(OUT, exist_ok=True)
ALPHA, POWER, NSTAR, CAP = 0.05, 0.8, 205, 16000


def classes(df, tmin):
    lo, hi = df.ref_theta - 1.96 * df.ref_se, df.ref_theta + 1.96 * df.ref_se
    return np.where(lo > tmin, 'DEP+', np.where(hi < tmin, 'DEP-', 'ambiguous'))


def alg6(df, tmin, qa, qp):
    """Pilot decision of Algorithm 6. 'dependence' is unchanged (p_rew <= alpha does not involve theta_min)."""
    dep = df.calib_outcome == 'dependence'          # p_rew <= alpha on the pilot log
    U = df.pilot_theta + qa * df.pilot_se
    out = np.where(dep, 'dependence', np.where(U < tmin, 'absent', 'undecided'))
    nhat = np.ceil(500 * ((qa + qp) * df.pilot_se / tmin) ** 2)
    return out, nhat


def main():
    df = pd.read_csv(f'{R45}/heldout5_cases.csv')
    za, zp = norm.ppf(1 - ALPHA), norm.ppf(POWER)
    ta, tp = t.ppf(1 - ALPHA, 19), t.ppf(POWER, 19)
    R = {}

    # consistency with the registered analysis
    o, nh = alg6(df, 0.01, za, zp)
    R['check'] = dict(pilot_outcomes_equal=bool((o == df.pilot_outcome).all()), n_hat_equal=bool((nh == df.n_hat).all()))

    # theta_min sensitivity (pilot logs)
    S = {}
    for tmin in (0.005, 0.01, 0.02):
        cls = classes(df, tmin); o, nh = alg6(df, tmin, za, zp)
        uns = cls != 'DEP-'
        a6 = (o == 'absent'); cal = (df.calib_outcome == 'absent')
        b, c = int((cal & uns & ~(a6 & uns)).sum()), int((a6 & uns & ~(cal & uns)).sum())
        S[str(tmin)] = dict(classes={k: int((cls == k).sum()) for k in ('DEP+', 'ambiguous', 'DEP-')},
                            rejected=int(a6.sum()), undecided=int((o == 'undecided').sum()),
                            wrong_DEP_plus=int((a6 & (cls == 'DEP+')).sum()), unsupported=int((a6 & uns).sum()),
                            calib_unsupported=int((cal & uns).sum()),
                            mcnemar_p=float(binomtest(b, b + c, .5, alternative='greater').pvalue) if b + c else None,
                            nhat_median=float(np.median(nh[o == 'undecided'])) if (o == 'undecided').any() else None)
    R['sensitivity'] = S

    # by generator label: pilot, then follow-up of undecided cases
    L = {}
    for g in ('true', 'reversed', 'rewired'):
        s = df[df.graph == g]
        fin = s.pilot_outcome.where(s.pilot_outcome != 'undecided', s.follow_outcome)
        L[g] = dict(cases=int(len(s)),
                    calibrated_rejected=int((s.calib_outcome == 'absent').sum()),
                    alg6_pilot_rejected=int((s.pilot_outcome == 'absent').sum()),
                    alg6_pilot_undecided=int((s.pilot_outcome == 'undecided').sum()),
                    alg6_final=fin.value_counts().to_dict(),
                    calibrated_rejected_by_family=s[s.calib_outcome == 'absent'].family.value_counts().to_dict(),
                    alg6_rejected_by_family=s[fin == 'absent'].family.value_counts().to_dict())
    # McNemar on true graphs only (every edge a planted prerequisite)
    s = df[df.graph == 'true']; cal = s.calib_outcome == 'absent'; a6 = s.pilot_outcome == 'absent'
    b, c = int((cal & ~a6).sum()), int((a6 & ~cal).sum())
    L['true_mcnemar'] = dict(calib_only=b, alg6_only=c, p_one_sided=float(binomtest(b, b + c, .5, alternative='greater').pvalue))
    R['labels'] = L

    # t(19) quantile in place of the normal quantile
    o_t, nh_t = alg6(df, 0.01, ta, tp)
    R['quantile'] = dict(t_alpha=float(ta), t_power=float(tp), z_alpha=float(za), z_power=float(zp),
                         decisions_changed=int((o_t != df.pilot_outcome).sum()), rejected=int((o_t == 'absent').sum()),
                         n_hat_ratio=float(((ta + tp) / (za + zp)) ** 2),
                         nhat_median_t=float(np.median(nh_t[o_t == 'undecided'])),
                         undecided_t_above_cap=int(((o_t == 'undecided') & (nh_t > CAP)).sum()),
                         undecided_z_above_cap=int(((df.pilot_outcome == 'undecided') & (df.n_hat > CAP)).sum()),
                         margin_min_points=float(100 * (0.01 - (df.pilot_theta + za * df.pilot_se))[df.pilot_outcome == 'absent'].min()))

    # shared-bias check: pilot estimate minus reference estimate (fresh learners on both sides)
    B = {}
    for g in ('true', 'reversed', 'rewired'):
        s = df[df.graph == g]; dlt = 100 * (s.pilot_theta - s.ref_theta)
        B[g] = dict(mean_points=float(dlt.mean()), sd_points=float(dlt.std()), se_mean=float(dlt.std() / np.sqrt(len(dlt))),
                    mean_ref_se_points=float(100 * s.ref_se.mean()), mean_pilot_se_points=float(100 * s.pilot_se.mean()))
    s = df[df.family == 'kss']; dlt = 100 * (s.pilot_theta - s.ref_theta)
    B['kss_all'] = dict(mean_points=float(dlt.mean()), sd_points=float(dlt.std()), n=int(len(s)))
    zs = (df.pilot_theta - df.ref_theta) / np.sqrt(df.pilot_se ** 2 + df.ref_se ** 2)
    B['standardised'] = dict(mean=float(zs.mean()), sd=float(zs.std()), share_abs_gt_1_96=float((zs.abs() > 1.96).mean()))
    R['bias'] = B

    # follow-up rejections of ambiguous cases
    a = df[(df.cls == 'ambiguous') & (df.follow_outcome == 'absent')]
    R['followup_ambiguous_rejections'] = [dict(world=r.world, graph=r.graph, pilot=int(r.pilot), ref_theta_points=round(100 * r.ref_theta, 2),
                                               ref_se_points=round(100 * r.ref_se, 2), follow_n=int(r.follow_n)) for r in a.itertuples()]
    json.dump(R, open(f'{OUT}/reanalyse5.json', 'w'), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float))


if __name__ == '__main__':
    main()
