"""Release 25 (ESWA V6): decision benchmark rebuilt on the run files of release 24 (kt/results_r38).

Every case is one audit with a discovery log and a held-out confirmation log, and every auditor is judged by the rule
of Algorithm 6 (DEPLOY needs the auditor's tiers to pass on both logs). No new audit is run: the script only reads
per-run results and applies the rules.

Cases
  online   the 55 candidate graphs of the simulated online study (five worlds x 11 graphs), audited on the training
           (discovery) and held-out (confirmation) learners of each world; correct decision from the effect of gating
           on 2,000 fresh learners (consequence label: 95% interval above zero; link label: also above the world's own
           rewired graph, with an unpaired, conservative interval).
  control  corpus-matched controls and negative controls on the real KC sequences of DBE-KT22 and Junyi. Runs s and
           s+1 of a condition form one case (discovery, confirmation). Positive: the planted graph at the strongest
           planted strength. Negative: the planted graph where no prerequisite effect was planted (strength 0, free,
           reoriented relations, BKT without prerequisites, forgetting, learner-specific slopes, symmetric dependence),
           and the transition-built graph of every negative condition: a graph mined from the real KC order, audited
           on answers that carry no prerequisite effect. Matched (intermediate) strengths are excluded: whether such a
           graph should be deployed has no model-free answer.

Auditors (all on the same runs, rewirings and redraws)
  rewired           dependence against degree-preserving rewirings only
  + sequence null   dependence against rewirings and against answers redrawn on the real sequences
  + omega           and orientation omega against the sequence null (the V5 rule)
  + kappa           and orientation kappa against the symmetric-dependence null, without omega
  GraphAudit        dependence and both orientation tests (Algorithm 6)

Output: kt/results_r39/benchmark.json (cases, confusion counts, MCC with cluster-bootstrap intervals, exact McNemar
tests of GraphAudit against every other auditor).
"""
import os, sys, json, glob, re, math, numpy as np

ROOT = os.environ.get('KT_ROOT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
R38 = os.path.join(ROOT, 'results_r38'); OUT = os.path.join(ROOT, 'results_r39'); os.makedirs(OUT, exist_ok=True)
A = 0.05
AUDITORS = ['rewired', '+ sequence null', '+ omega (V5 rule)', '+ kappa only', 'GraphAudit']


def tiers(r):
    rew = r['p_rew'] <= A; dep = rew and r['p_seq'] <= A
    om = r.get('p_omega_ind') is not None and r['p_omega_ind'] <= A; ka = r.get('p_kappa', 1) <= A
    return {'rewired': rew, '+ sequence null': dep, '+ omega (V5 rule)': dep and om, '+ kappa only': dep and ka,
            'GraphAudit': dep and om and ka}


def online_cases():
    S = json.load(open(f'{R38}/summary.json'))
    eff = {(r['world'], r['graph']): r for r in S['online']}
    cases = []
    for (w, g), r in eff.items():
        lo, hi = r['ci']; se = (hi - lo) / (2 * 1.96)
        rw = eff[(w, 'rewired')]; se_r = (rw['ci'][1] - rw['ci'][0]) / (2 * 1.96)
        cons = lo > 0
        link = cons and g != 'rewired' and (r['effect'] - rw['effect'] - 1.96 * math.hypot(se, se_r) > 0)
        disc = json.load(open(f'{R38}/online_audit_{w}_discovery.json'))[g]
        conf = json.load(open(f'{R38}/online_audit_{w}_confirmation.json'))[g]
        td, tc = tiers(disc), tiers(conf)
        dec = {a: bool(td[a] and tc[a]) for a in AUDITORS}
        assert dec['GraphAudit'] == (r['verdict'] == 'DEPLOY'), (w, g)
        cases.append(dict(id=f'online:{w}:{g}', family='online', cluster=w, consequence=bool(cons), link=bool(link),
                          effect=r['effect'], dec=dec))
    return cases


POS = {'dbe_kt22_c2t_a7p44', 'dbe_kt22_c2l_a12', 'dbe_kt22_bkc_gated', 'dbe_kt22_bkt_gated', 'junyi_c2t_a2p13',
       'junyi_cmpc_a6'}
NEG = {'dbe_kt22_c2t_a0', 'junyi_c2t_a0', 'junyi_cmpc_a0', 'dbe_kt22_bkc_free', 'dbe_kt22_bkc_freerev',
       'dbe_kt22_bkc_freernd', 'dbe_kt22_bkt_free'}
NEGCTL = ['bkt', 'forget', 'slopes', 'sym']


def runs(prefix):
    fs = glob.glob(f'{R38}/{prefix}_s*.json')
    return [json.load(open(f)) for f in sorted(fs, key=lambda f: int(re.search(r'_s(\d+)\.json$', f).group(1)))]


def control_cases():
    cases = []
    groups = [(c, f'control_{c}_f{50 if c.startswith("dbe") else 25}', 'planted') for c in sorted(POS | NEG)]
    groups += [(f'neg_{fam}_{b}', f'negctl_{fam}_{b}', 'relations' if b == 'dbe_kt22' else 'map')
               for fam in NEGCTL for b in ('dbe_kt22', 'junyi')]
    for name, prefix, planted in groups:
        R = runs(prefix); pos = name in POS
        for i in range(0, len(R) - 1, 2):
            for g, lab in ((planted, pos), ('transition', False)):
                if g == 'transition' and pos: continue           # truth of a transition graph under a planted effect is unknown
                if g not in R[i]: continue
                td, tc = tiers(R[i][g]), tiers(R[i + 1][g])
                cases.append(dict(id=f'control:{name}:{g}:pair{i // 2}', family='transition' if g == 'transition' else 'control',
                                  cluster=name, consequence=lab, link=lab,
                                  dec={a: bool(td[a] and tc[a]) for a in AUDITORS}))
    return cases


def confusion(cases, a, lab):
    tp = sum(c['dec'][a] and c[lab] for c in cases); fp = sum(c['dec'][a] and not c[lab] for c in cases)
    fn = sum((not c['dec'][a]) and c[lab] for c in cases); tn = len(cases) - tp - fp - fn
    return tp, fp, fn, tn


def mcc(tp, fp, fn, tn):
    d = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / d if d else 0.0


def boot(cases, a, lab, B=2000, seed=0):
    """Cluster bootstrap over worlds/conditions."""
    rng = np.random.default_rng(seed); cl = sorted({c['cluster'] for c in cases})
    by = {k: [c for c in cases if c['cluster'] == k] for k in cl}; out = []
    for _ in range(B):
        s = [c for k in rng.choice(cl, len(cl)) for c in by[k]]
        out.append(mcc(*confusion(s, a, lab)))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def boot_diff(cases, a, b, lab, B=2000, seed=1):
    rng = np.random.default_rng(seed); cl = sorted({c['cluster'] for c in cases})
    by = {k: [c for c in cases if c['cluster'] == k] for k in cl}; out = []
    for _ in range(B):
        s = [c for k in rng.choice(cl, len(cl)) for c in by[k]]
        out.append(mcc(*confusion(s, a, lab)) - mcc(*confusion(s, b, lab)))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def mcnemar(cases, a, b, lab):
    """Exact two-sided McNemar test on correctness of the two auditors."""
    ok = lambda c, x: c['dec'][x] == c[lab]
    n01 = sum(ok(c, a) and not ok(c, b) for c in cases); n10 = sum(ok(c, b) and not ok(c, a) for c in cases)
    n = n01 + n10
    if n == 0: return n01, n10, 1.0
    k = min(n01, n10); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return n01, n10, min(1.0, 2 * p)


def main():
    cases = online_cases() + control_cases(); res = {'n_cases': len(cases), 'tables': {}}
    for lab in ('consequence', 'link'):
        T = {}
        for sub, cs in (('all', cases), ('online', [c for c in cases if c['family'] == 'online']),
                        ('real sequences', [c for c in cases if c['family'] != 'online'])):
            rows = {}
            for a in AUDITORS:
                tp, fp, fn, tn = confusion(cs, a, lab)
                rows[a] = dict(tp=tp, fp=fp, fn=fn, tn=tn, n=len(cs), positives=tp + fn, mcc=mcc(tp, fp, fn, tn),
                               precision=(tp / (tp + fp) if tp + fp else None), recall=(tp / (tp + fn) if tp + fn else None),
                               fpr=fp / (fp + tn) if fp + tn else None)
                if sub == 'all':
                    rows[a]['mcc_ci'] = boot(cs, a, lab)
                    if a != 'GraphAudit':
                        n01, n10, p = mcnemar(cs, 'GraphAudit', a, lab)
                        rows[a]['vs_graphaudit'] = dict(graphaudit_only_right=n01, other_only_right=n10, p_mcnemar=p,
                                                        mcc_diff_ci=boot_diff(cs, 'GraphAudit', a, lab))
            T[sub] = rows
        res['tables'][lab] = T
    res['by_family'] = {}
    for fam in ('online', 'control', 'transition'):
        cs = [c for c in cases if c['family'] == fam]
        res['by_family'][fam] = {a: dict(zip(('tp', 'fp', 'fn', 'tn'), confusion(cs, a, 'link'))) for a in AUDITORS}
    res['wrong_deployments'] = {a: [c['id'] for c in cases if c['dec'][a] and not c['link']] for a in AUDITORS}
    res['missed'] = {a: [c['id'] for c in cases if (not c['dec'][a]) and c['link']] for a in AUDITORS}
    res['cases'] = cases
    json.dump(res, open(f'{OUT}/benchmark.json', 'w'), indent=1)
    for lab in ('consequence', 'link'):
        print('==', lab)
        for sub, rows in res['tables'][lab].items():
            print('  --', sub)
            for a, r in rows.items():
                ci = r.get('mcc_ci'); vs = r.get('vs_graphaudit')
                print(f"    {a:20s} TP {r['tp']:3d} FP {r['fp']:3d} FN {r['fn']:3d} TN {r['tn']:3d} MCC {r['mcc']:.2f}"
                      + (f" [{ci[0]:.2f},{ci[1]:.2f}]" if ci else '')
                      + (f"  McNemar {vs['graphaudit_only_right']}:{vs['other_only_right']} p={vs['p_mcnemar']:.3g} dMCC {vs['mcc_diff_ci'][0]:+.2f},{vs['mcc_diff_ci'][1]:+.2f}" if vs else ''))
    print('wrong deployments of GraphAudit:', res['wrong_deployments']['GraphAudit'])
    print('missed by GraphAudit:', res['missed']['GraphAudit'])




# ----------------------------------------------------------------------------------------------- extensions
def threshold_sensitivity(cases_fn=None):
    """Re-apply Algorithm 6 with per-test level a in {0.01, 0.05, 0.10} (both logs) on the same cases."""
    global A
    out = {}
    for a in (0.01, 0.05, 0.10):
        A = a; cs = online_cases_nocheck() + control_cases()
        for lab in ('link', 'consequence'):
            tp, fp, fn, tn = confusion(cs, 'GraphAudit', lab)
            out[f'a={a}:{lab}'] = dict(tp=tp, fp=fp, fn=fn, tn=tn, mcc=mcc(tp, fp, fn, tn))
            for au in AUDITORS[:-1]:
                tp, fp, fn, tn = confusion(cs, au, lab); out[f'a={a}:{lab}:{au}'] = dict(tp=tp, fp=fp, fn=fn, tn=tn, mcc=mcc(tp, fp, fn, tn))
    A = 0.05
    return out


def online_cases_nocheck():
    S = json.load(open(f'{R38}/summary.json')); eff = {(r['world'], r['graph']): r for r in S['online']}; cases = []
    for (w, g), r in eff.items():
        lo, hi = r['ci']; se = (hi - lo) / 3.92; rw = eff[(w, 'rewired')]; se_r = (rw['ci'][1] - rw['ci'][0]) / 3.92
        cons = lo > 0; link = cons and g != 'rewired' and (r['effect'] - rw['effect'] - 1.96 * math.hypot(se, se_r) > 0)
        disc = json.load(open(f'{R38}/online_audit_{w}_discovery.json'))[g]; conf = json.load(open(f'{R38}/online_audit_{w}_confirmation.json'))[g]
        td, tc = tiers(disc), tiers(conf)
        cases.append(dict(id=f'online:{w}:{g}', family='online', cluster=w, consequence=bool(cons), link=bool(link), dec={a: bool(td[a] and tc[a]) for a in AUDITORS}))
    return cases


def kst_comparison():
    """POKS and IITA (Section 5.4) against GraphAudit on the audits where all three were run (three subsamples per
    condition, one log each, so every auditor decides from a single log). POKS deploys when the share of the graph's
    links accepted as surmise relations exceeds that of 200 rewirings (p <= 0.05); IITA when the graph fits better than
    100 rewirings (p <= 0.05) and better than its reversal."""
    S = json.load(open(f'{R38}/summary.json')); eff = {(r['world'], r['graph']): r for r in S['online']}
    link = {}
    for (w, g), r in eff.items():
        rw = eff[(w, 'rewired')]; se = (r['ci'][1] - r['ci'][0]) / 3.92; se_r = (rw['ci'][1] - rw['ci'][0]) / 3.92
        link[(w, g)] = bool(r['ci'][0] > 0 and g != 'rewired' and r['effect'] - rw['effect'] - 1.96 * math.hypot(se, se_r) > 0)
    rows = []
    for f in sorted(glob.glob(f'{R38}/baseline_*.json')):
        nm = os.path.basename(f)[9:-5]; m = re.match(r'(.*)_f(\d+)_s(\d+)$', nm); cond, frac, s = m.group(1), m.group(2), int(m.group(3))
        b = json.load(open(f))
        if cond.startswith('sim_'):
            pw = f'{R38}/power_{cond}_f500_s{s}.json'
            if not os.path.exists(pw): pw = None
            for g in ('true', 'reversed', 'random_orientation', 'transition'):
                if g not in b: continue
                lab = link.get((cond, g)); ga = None
                if pw:
                    r = json.load(open(pw)).get(g)
                    if r is not None and 'p_kappa' in r: ga = tiers(r)['GraphAudit']
                rows.append(dict(case=f'{cond}:{g}:s{s}', label=lab, poks=bool(b[g]['poks_p'] <= 0.05),
                                 iita=bool(b[g]['iita_p'] <= 0.05 and not b[g]['iita_reversed_better']), graphaudit=ga))
        else:
            if cond.startswith('negctl-'):
                fam, base = cond.split('-')[1], cond.split('-')[2]; pr = f'{R38}/negctl_{fam}_{base}_s{s}.json'; pos = False
                planted = 'relations' if base == 'dbe_kt22' else 'map'
            else:
                pr = f'{R38}/control_{cond}_f{frac}_s{s}.json'; pos = cond in POS; planted = 'planted'
                if cond not in POS | NEG: continue
            r = json.load(open(pr)) if os.path.exists(pr) else {}
            for g, lab in ((planted, pos), ('transition', False if not pos else None)):
                if g not in b or lab is None: continue
                ga = tiers(r[g])['GraphAudit'] if g in r else None
                rows.append(dict(case=f'{cond}:{g}:s{s}', label=lab, poks=bool(b[g]['poks_p'] <= 0.05),
                                 iita=bool(b[g]['iita_p'] <= 0.05 and not b[g]['iita_reversed_better']), graphaudit=ga))
    rows = [r for r in rows if r['label'] is not None and r['graphaudit'] is not None]
    summ = {}
    for a in ('poks', 'iita', 'graphaudit'):
        tp = sum(r[a] and r['label'] for r in rows); fp = sum(r[a] and not r['label'] for r in rows)
        fn = sum((not r[a]) and r['label'] for r in rows); tn = len(rows) - tp - fp - fn
        summ[a] = dict(tp=tp, fp=fp, fn=fn, tn=tn, mcc=mcc(tp, fp, fn, tn))
    return dict(rows=rows, summary=summ)




if __name__ == '__main__':
    main()
    res = json.load(open(f'{OUT}/benchmark.json'))
    res['threshold_sensitivity'] = threshold_sensitivity(); res['kst'] = kst_comparison()
    json.dump(res, open(f'{OUT}/benchmark.json', 'w'), indent=1)
