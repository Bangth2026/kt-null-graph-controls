"""Release 27: claim benchmark of release 26 (328 cases) plus the registered XES3G5M cases (45)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r39_benchmark as B, r40_claims as RC, r41_analyse as X
from scipy.stats import beta
cp = lambda k, n: [float(beta.ppf(.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.0]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(f'{ROOT}/results_r40/claims.json'))
sim = [dict(c, family=c['split']) for c in d['cases'] if c['claim'] is not None]
ctrl = [dict(c, claim=c['link']) for c in B.control_cases()]
xes = [dict(c, cluster=f"xes_{c['family']}") for c in X.cases() if not c['sensitivity']]
out = {}
for nm, cs in (('xes', xes), ('all_373', sim + ctrl + xes), ('real_sequences_208', ctrl + xes)):
    T = RC.summarise(cs, 'claim')
    for a, r in T.items():
        neg = r['fp'] + r['tn']; r['false_certification_ci'] = cp(r['fp'], neg)
    out[nm] = T
json.dump(out, open(f'{ROOT}/results_r41/combined.json', 'w'), indent=1, default=float)
for nm, T in out.items():
    print('==', nm)
    for a, r in T.items():
        ci = r.get('mcc_ci'); vs = r.get('vs_graphaudit'); fc = r['false_certification_ci']
        print(f"  {a:20s} n {r['n']} pos {r['positives']} TP {r['tp']} FP {r['fp']} FN {r['fn']} prec {r['precision'] or 0:.2f} rec {r['recall'] or 0:.2f} FCR {100*r['false_certification']:.1f} [{100*fc[0]:.1f},{100*fc[1]:.1f}] MCC {r['mcc']:.2f}" + (f" [{ci[0]:.2f},{ci[1]:.2f}]" if ci else '') + (f" McN {vs['graphaudit_only_right']}:{vs['other_only_right']} p={vs['p_mcnemar']:.3g}" if vs else ''))
