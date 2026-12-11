"""Release 34 (ESWA V15): sixth held-out test, pre-registered in prereg/r49_heldout6.json (Algorithm 7).
Usage: KT_ROOT=<dir with rebuilt worlds> python r49_heldout6.py run <w> <p> | analyse
"""
import os, sys, json, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C, r45_heldout5 as H, r45_absence as AB, r49_seqaudit as SA
from scipy.stats import norm, binomtest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{ROOT}/results_r49'; os.makedirs(OUT, exist_ok=True)
Z95 = norm.ppf(0.95)


def reg_decision(s):
    if s['p_rew'] <= 0.05: return 'dependence'
    return 'absent' if s['theta'] + Z95 * s['se'] < SA.THETA_MIN else 'undecided'


def audit_on(d, K, g, G, n, seed):
    users = d.user.unique(); sub = d[d.user.isin(set(users[:n]))].reset_index(drop=True)
    r = AB.decide(C.Log(sub, K), {g: G[g]}, seed=seed)[g]; return {k: r[k] for k in ('theta', 'se', 'p_rew', 'null_sd', 'n_hat', 'learners')}


def run(wi, p):
    wi, p = int(wi), int(p); w = H.WORLDS[wi]; t0 = time.time(); G = H.graphs(w)
    d1, K = H.make_log(w, 500, 48000 + 10 * wi + p)
    r1 = AB.decide(C.Log(d1, K), G, seed=p)
    st = {g: [{k: r1[g][k] for k in ('theta', 'se', 'p_rew', 'null_sd', 'n_hat', 'learners')}] for g in G}
    res = {g: {'stages': st[g], 'reg': {'pilot': reg_decision(st[g][0])}, 'seq': [SA.look(st[g], 500)]} for g in G}
    # stage 2: registered follow-up (min(n_hat, 16000)) and Algorithm 7 look 2 use the same first learners
    need2 = {}
    for g in G:
        if res[g]['reg']['pilot'] == 'undecided': need2[g] = min(st[g][0]['n_hat'], H.CAP)
        if res[g]['seq'][0]['decision'] == 'continue': need2[g] = max(need2.get(g, 0), res[g]['seq'][0]['next_n'])
    if need2:
        d2, K = H.big_log(w, max(need2.values()), 49000 + 10 * wi + p)
        for g, n in need2.items():
            s2 = audit_on(d2, K, g, G, n, seed=p); res[g]['stage2'] = s2
            if res[g]['reg']['pilot'] == 'undecided':
                n_reg = min(st[g][0]['n_hat'], H.CAP)
                s_reg = s2 if n_reg == n else audit_on(d2, K, g, G, n_reg, seed=p)
                res[g]['reg']['follow'] = reg_decision(s_reg); res[g]['reg']['follow_n'] = n_reg
            if res[g]['seq'][0]['decision'] == 'continue':
                n_seq = res[g]['seq'][0]['next_n']
                s_seq = s2 if n_seq == n else audit_on(d2, K, g, G, n_seq, seed=p)
                st[g].append(s_seq); res[g]['seq'].append(SA.look(st[g], 500 + n_seq))
    need3 = {g: res[g]['seq'][-1]['next_n'] for g in G if res[g]['seq'][-1]['decision'] == 'continue'}
    if need3:
        d3, K = H.big_log(w, max(need3.values()), 50000 + 10 * wi + p)
        for g, n in need3.items():
            s3 = audit_on(d3, K, g, G, n, seed=p); st[g].append(s3)
            res[g]['seq'].append(SA.look(st[g], res[g]['seq'][-1]['N'] + n))
    res['seconds'] = round(time.time() - t0)
    json.dump(res, open(f'{OUT}/h6_{w}_p{p}.json', 'w'), indent=1, default=float)
    print(w, p, {g: (res[g]['reg'], res[g]['seq'][-1]['decision'], len(res[g]['seq'])) for g in G}, res['seconds'], flush=True)


def cls(ref):
    lo, hi = ref['theta'] - 1.96 * ref['se'], ref['theta'] + 1.96 * ref['se']
    return 'DEP+' if lo > SA.THETA_MIN else ('DEP-' if hi < SA.THETA_MIN else 'ambiguous')


def analyse():
    rows = []
    for wi, w in enumerate(H.WORLDS):
        ref = json.load(open(f'{ROOT}/results_r45/ref_{w}.json'))
        for p in range(3):
            R = json.load(open(f'{OUT}/h6_{w}_p{p}.json'))
            for g in ('true', 'reversed', 'rewired'):
                r = R[g]; reg = r['reg']['pilot'] if r['reg']['pilot'] != 'undecided' else r['reg'].get('follow', 'undecided')
                seq = r['seq'][-1]['decision']; seq = 'undecided' if seq == 'continue' else seq
                rows.append(dict(world=w, family=w.split('_')[1], pilot=p, graph=g, cls=cls(ref[g]), ref_theta=ref[g]['theta'],
                                 reg=reg, reg_learners=500 + r['reg'].get('follow_n', 0), seq=seq, seq_look=r['seq'][-1]['look'],
                                 seq_learners=r['seq'][-1]['N']))
    D = pd.DataFrame(rows); D.to_csv(f'{OUT}/heldout6_cases.csv', index=False)
    unsup = lambda col: int(((D[col] == 'absent') & D.cls.isin(['DEP+', 'ambiguous'])).sum())
    S = {'n_cases': len(D),
         'H10_dep_plus_rejected_alg7': int(((D.seq == 'absent') & (D.cls == 'DEP+')).sum()),
         'dep_plus_rejected_registered': int(((D.reg == 'absent') & (D.cls == 'DEP+')).sum()),
         'H11_unsupported_alg7': unsup('seq'), 'unsupported_registered': unsup('reg'),
         'H12_decided_alg7': int(D.seq.isin(['dependence', 'absent']).sum()), 'decided_registered': int(D.reg.isin(['dependence', 'absent']).sum()),
         'by_class_alg7': pd.crosstab(D.cls, D.seq).to_dict(), 'by_class_registered': pd.crosstab(D.cls, D.reg).to_dict(),
         'by_graph_alg7': pd.crosstab(D.graph, D.seq).to_dict(), 'by_graph_registered': pd.crosstab(D.graph, D.reg).to_dict(),
         'looks_alg7': D.seq_look.value_counts().sort_index().to_dict(),
         'learners': {'alg7_mean': float(D.seq_learners.mean()), 'alg7_median': float(D.seq_learners.median()),
                      'registered_mean': float(D.reg_learners.mean()), 'registered_median': float(D.reg_learners.median())},
         'disagreements': D[D.seq != D.reg][['world', 'pilot', 'graph', 'cls', 'reg', 'seq', 'seq_look']].to_dict('records'),
         'level_check': SA.level_check()}
    S['H10_holds'] = S['H10_dep_plus_rejected_alg7'] <= 1; S['H11_holds'] = S['H11_unsupported_alg7'] <= S['unsupported_registered']
    S['H12_holds'] = S['H12_decided_alg7'] >= 72
    json.dump(S, open(f'{OUT}/heldout6_summary.json', 'w'), indent=1, default=str); print(json.dumps(S, indent=1, default=str))


if __name__ == '__main__':
    {'run': run, 'analyse': analyse}[sys.argv[1]](*sys.argv[2:])
