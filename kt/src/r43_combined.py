"""Release 29 (ESWA V10): claim benchmark over all registered and development cases (693), with the four held-out
tests reported apart from the development cases. Output: results_r43/combined.json"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r39_benchmark as B, r40_claims as RC
from scipy.stats import beta
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cp = lambda k, n: [float(beta.ppf(.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.0]


def cases():
    d = json.load(open(f'{ROOT}/results_r40/claims.json'))
    sim = [dict(c, set='heldout1' if c['split'] == 'test' else 'dev_sim') for c in d['cases'] if c['claim'] is not None]
    ctrl = [dict(c, claim=c['link'], set='dev_real') for c in B.control_cases()]
    xes = [dict(c, cluster='xes:' + c['family'], set='heldout2') for c in json.load(open(f'{ROOT}/results_r41/summary.json'))['cases'] if not c.get('sensitivity')]
    h3 = [dict(c, set='heldout3') for c in json.load(open(f'{ROOT}/results_r42/heldout3.json'))['cases']]
    h4 = [dict(c, set='heldout4') for c in json.load(open(f'{ROOT}/results_r43/heldout4.json'))['cases']]
    return sim + ctrl + xes + h3 + h4


def table(cs):
    T = RC.summarise(cs, 'claim')
    for a, r in T.items():
        neg = r['fp'] + r['tn']; r['false_certification_ci'] = cp(r['fp'], neg) if neg else None
    return T


def main():
    cs = cases(); out = {}
    groups = {'heldout1': ['heldout1'], 'heldout2': ['heldout2'], 'heldout3': ['heldout3'], 'heldout4': ['heldout4'], 'heldout_123': ['heldout1', 'heldout2', 'heldout3'], 'heldout_all': ['heldout1', 'heldout2', 'heldout3', 'heldout4'],
              'development': ['dev_sim', 'dev_real'], 'all': ['heldout1', 'heldout2', 'heldout3', 'heldout4', 'dev_sim', 'dev_real'],
              'real_sequences': ['dev_real', 'heldout2', 'heldout3', 'heldout4']}
    for g, sets in groups.items():
        out[g] = table([c for c in cs if c['set'] in sets])
    json.dump(out, open(f'{ROOT}/results_r43/combined.json', 'w'), indent=1, default=float)
    for g, T in out.items():
        print('==', g)
        for a, r in T.items():
            ci = r.get('mcc_ci'); vs = r.get('vs_graphaudit'); fc = r['false_certification_ci']
            print(f"  {a:20s} n {r['n']} pos {r['positives']} TP {r['tp']} FP {r['fp']} prec {r['precision'] or 0:.2f} rec {r['recall'] or 0:.2f} FCR {100*r['false_certification']:.1f} [{100*fc[0]:.1f},{100*fc[1]:.1f}] MCC {r['mcc']:.2f}"
                  + (f" [{ci[0]:.2f},{ci[1]:.2f}]" if ci else '') + (f" McN {vs['graphaudit_only_right']}:{vs['other_only_right']} p={vs['p_mcnemar']:.2g}" if vs else ''))


if __name__ == '__main__':
    main()
