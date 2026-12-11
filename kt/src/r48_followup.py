"""Release 33 (ESWA V14): follow-up logs for the three pilot cases that Algorithm 6S withholds (post hoc, not registered).
The registered rule rejected these graphs on their 500-learner pilots, so no follow-up log was drawn. Here the pilot log
is regenerated (and checked against the archived estimate), the follow-up log is drawn exactly as the registered
protocol draws follow-up logs (seed 46000 + 10 w + p, min(n_hat, 16,000) learners), and Algorithm 6S is applied.
Writes results_r48/followup_withheld.json; registered results in results_r45 are not touched.
Usage: KT_ROOT=<dir with rebuilt worlds> python r48_followup.py"""
import os, sys, json, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C, r45_heldout5 as H, r45_absence as AB, r48_sequential as SQ
from scipy.stats import norm
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = [('test_kss_3102', 0, 'true'), ('test_mix_3102', 0, 'rewired'), ('test_pfa0_3102', 0, 'rewired')]
d5 = pd.read_csv(f'{ROOT}/results_r45/heldout5_cases.csv')
out = {}
for w, p, g in CASES:
    wi = H.WORLDS.index(w); t0 = time.time()
    row = d5[(d5.world == w) & (d5.pilot == p) & (d5.graph == g)].iloc[0]
    dp, K = H.make_log(w, 500, 45000 + 10 * wi + p)
    rp = AB.decide(C.Log(dp, K), {g: H.graphs(w)[g]}, seed=p)[g]
    n_f = int(min(row.n_hat, H.CAP))
    df, K = H.big_log(w, n_f, 46000 + 10 * wi + p)
    users = df.user.unique(); df = df[df.user.isin(set(users[:n_f]))].reset_index(drop=True)
    rf = AB.decide(C.Log(df, K), {g: H.graphs(w)[g]}, seed=p)[g]
    s1, sf = rp['se'], rf['se']; w1, wf = s1 ** -2, sf ** -2
    t2 = (w1 * rp['theta'] + wf * rf['theta']) / (w1 + wf); s2 = (w1 + wf) ** -0.5
    c1 = norm.ppf(0.975); c2 = SQ.c2_for(c1, s2 / s1)
    if rp['theta'] + c1 * s1 < SQ.TH: dec = 'absent (look 1)'
    elif rf['p_rew'] <= 0.05: dec = 'dependence'
    elif t2 + c2 * s2 < SQ.TH: dec = 'absent (look 2)'
    else: dec = 'undecided'
    out[f'{w}_p{p}_{g}'] = dict(cls=row.cls, pilot_theta_archived=float(row.pilot_theta), pilot_theta_regenerated=float(rp['theta']),
                                pilot_se_archived=float(row.pilot_se), pilot_se_regenerated=float(s1), follow_n=n_f,
                                follow_theta=float(rf['theta']), follow_se=float(sf), follow_p_rew=float(rf['p_rew']),
                                follow_outcome_alg6=rf['outcome'], pooled_theta=float(t2), pooled_se=float(s2), c2=float(c2),
                                decision_6S=dec, seconds=round(time.time() - t0))
    print(w, p, g, out[f'{w}_p{p}_{g}'], flush=True)
os.makedirs(f'{ROOT}/results_r48', exist_ok=True)
json.dump(out, open(f'{ROOT}/results_r48/followup_withheld.json', 'w'), indent=1)
