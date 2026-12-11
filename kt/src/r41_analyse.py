"""Release 27: registered analysis of the XES3G5M held-out test (prereg/r41_xes.json). Output results_r41/summary.json."""
import os, sys, json, glob, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r39_benchmark as B
from scipy.stats import beta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = f'{ROOT}/results_r41'
cp = lambda k, n: [float(beta.ppf(.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.0]
LAB = {'plant_strong': ('hierarchy', True), 'plant_matched': ('hierarchy', True)}
NEG = ('forget', 'slopes', 'bkt', 'sym')


def cases():
    out = []
    for fam in list(LAB) + list(NEG):
        runs = [json.load(open(f'{R}/ctl_{fam}_s{s}.json')) for s in range(10) if os.path.exists(f'{R}/ctl_{fam}_s{s}.json')]
        graphs = [('hierarchy', True)] if fam in LAB else [('hierarchy', False), ('transition', False)]
        for i in range(0, len(runs) - 1, 2):
            for g, lab in graphs:
                td, tc = B.tiers(runs[i][g]), B.tiers(runs[i + 1][g])
                out.append(dict(id=f'xes:{fam}:{g}:pair{i // 2}', family=fam, graph=g, claim=lab, sensitivity=(fam == 'plant_matched'),
                                dec={a: bool(td[a] and tc[a]) for a in B.AUDITORS}, single=[B.tiers(r[g]) for r in runs[i:i + 2]]))
    return out


def main():
    cs = cases(); res = {'n': len(cs)}
    main_cs = [c for c in cs if not c['sensitivity']]
    for nm, sub in (('registered', main_cs), ('with_matched', cs)):
        T = {}
        for a in B.AUDITORS:
            tp = sum(c['dec'][a] and c['claim'] for c in sub); fp = sum(c['dec'][a] and not c['claim'] for c in sub)
            fn = sum((not c['dec'][a]) and c['claim'] for c in sub); tn = len(sub) - tp - fp - fn
            T[a] = dict(tp=tp, fp=fp, fn=fn, tn=tn, fcr=fp / (fp + tn), fcr_ci=cp(fp, fp + tn), mcc=B.mcc(tp, fp, fn, tn))
            if a != 'GraphAudit':
                n01, n10, p = B.mcnemar([dict(c, link=c['claim']) for c in sub], 'GraphAudit', a, 'link'); T[a]['mcnemar'] = [n01, n10, p]
        res[nm] = T
    # single-log pass rates per family and graph (tiers)
    sl = {}
    for fam in list(LAB) + list(NEG):
        runs = [json.load(open(f'{R}/ctl_{fam}_s{s}.json')) for s in range(10) if os.path.exists(f'{R}/ctl_{fam}_s{s}.json')]
        for g in ('hierarchy', 'transition'):
            ts = [B.tiers(r[g]) for r in runs]
            sl[f'{fam}:{g}'] = {k: sum(t[k] for t in ts) for k in B.AUDITORS} | {'runs': len(ts)}
    res['single_log'] = sl
    if os.path.exists(f'{R}/real_xes3g5m.json'):
        r = json.load(open(f'{R}/real_xes3g5m.json'))
        res['real'] = {g: {p: {k: r[p][g].get(k) for k in ('p_rew', 'p_seq', 'p_omega_ind', 'p_kappa', 'theta', 'z_rew', 'edges', 'testable')} for p in ('discovery', 'confirmation')}
                       for g in ('hierarchy', 'transition')}
        res['real_meta'] = dict(edges=r['edges'], fitted_lf=r.get('fitted_lf'), fitted_lb=r.get('fitted_lb'),
                                learners={p: r[p]['learners'] for p in ('discovery', 'confirmation')},
                                seconds={p: r[p]['seconds'] for p in ('discovery', 'confirmation')})
        if 'jackknife' in r: res['real_jackknife'] = r['jackknife']
    res['cases'] = [{k: v for k, v in c.items() if k != 'single'} for c in cs]
    json.dump(res, open(f'{R}/summary.json', 'w'), indent=1, default=float)
    for nm in ('registered', 'with_matched'):
        print('==', nm)
        for a, t in res[nm].items(): print(f"  {a:20s} TP {t['tp']} FP {t['fp']} FN {t['fn']} TN {t['tn']} FCR {t['fcr']:.3f} [{t['fcr_ci'][0]:.3f},{t['fcr_ci'][1]:.3f}] MCC {t['mcc']:.2f} {t.get('mcnemar','')}")
    for k, v in sl.items(): print(k, v)
    if 'real' in res: print(json.dumps(res['real'], indent=0)); print(res['real_meta'])


if __name__ == '__main__':
    main()
