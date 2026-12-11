"""Release 26: claim-level benchmark (pre-registered in prereg/r40_claim_benchmark.json).

Cases: the 55 online-study graphs of release 24 (development worlds, audited before this benchmark was defined) and
the 110 graphs of the ten held-out test worlds (r40_worlds.py), plus the corpus-matched controls of release 25 with
matched strengths included as positives (sensitivity analysis). Labels come from the generator: link precision and
orientation accuracy of each candidate against the world's true graph.

Output: results_r40/claims.json
"""
import os, sys, json, glob, re, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r39_benchmark as B
import r38_online as O, r14_controls as R14, r20_sim as S
from r35_ngselect import load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R38, R40 = f'{ROOT}/results_r38', f'{ROOT}/results_r40'
RULES = B.AUDITORS
DEV = ['sim_dbe', 'sim_dbe_mix', 'sim_pfa_mix', 'sim_pfa_mix0', 'sim_kss']


def claim_label(G, A):
    G = G > 0; A = A > 0; U = A | A.T; n = G.sum()
    if n == 0: return None, None, None
    linked = G & U; prec = linked.sum() / n
    ori = (G & A).sum() / linked.sum() if linked.sum() else 0.0
    if prec >= 0.5 and ori >= 0.75: lab = True
    elif prec < 0.2 or ori <= 0.6: lab = False
    else: lab = None
    return lab, float(prec), float(ori)


def world_graphs(world):
    df = load(world, 1.0, 0); K = int(df.kc.max()) + 1; names = R14.kc_names(df, K)
    tr = df[df.split == 'train'].reset_index(drop=True)
    if world.startswith('test_'):
        import r40_worlds as TW; return TW.candidates(world, names, K, tr), TW.load_world(world)['A']
    return O.candidates(world, names, K, tr), (O.load_world(world)['A'])


def effects(world):
    if world.startswith('test_'):
        f = f'{R40}/loop_orig_{world}.json'
        if not os.path.exists(f): return None
        e = json.load(open(f))['effect']; return {g: (v['mean'], v['ci']) for g, v in e.items()}
    e = json.load(open(f'{R38}/online_loop_{world}.json'))['effect_vs_none']; return {g: (v['mean'], v['ci']) for g, v in e.items()}


def audits(world):
    if world.startswith('test_'):
        fd, fc = f'{R40}/audit_orig_{world}_discovery.json', f'{R40}/audit_orig_{world}_confirmation.json'
    else:
        fd, fc = f'{R38}/online_audit_{world}_discovery.json', f'{R38}/online_audit_{world}_confirmation.json'
    if not (os.path.exists(fd) and os.path.exists(fc)): return None
    return json.load(open(fd)), json.load(open(fc))


def cases_for(world, split):
    au = audits(world)
    if au is None: return []
    G, A = world_graphs(world); eff = effects(world); out = []
    for g, Gg in G.items():
        lab, prec, ori = claim_label(Gg, A)
        td, tc = B.tiers(au[0][g]), B.tiers(au[1][g])
        c = dict(id=f'{split}:{world}:{g}', split=split, cluster=world, graph=g, claim=lab, link_precision=prec,
                 orientation_accuracy=ori, dec={a: bool(td[a] and tc[a]) for a in RULES},
                 single={a: bool(td[a]) for a in RULES})
        if eff and g in eff:
            m, ci = eff[g]; rw = eff['rewired']; se = (ci[1] - ci[0]) / 3.92; se_r = (rw[1][1] - rw[1][0]) / 3.92
            c.update(effect=m, effect_ci=ci, consequence=bool(ci[0] > 0),
                     link=bool(ci[0] > 0 and g != 'rewired' and m - rw[0] - 1.96 * math.hypot(se, se_r) > 0))
        out.append(c)
    return out


def summarise(cases, label='claim'):
    cs = [c for c in cases if c.get(label) is not None]; res = {}
    for a in RULES:
        tp = sum(c['dec'][a] and c[label] for c in cs); fp = sum(c['dec'][a] and not c[label] for c in cs)
        fn = sum((not c['dec'][a]) and c[label] for c in cs); tn = len(cs) - tp - fp - fn
        r = dict(n=len(cs), positives=tp + fn, tp=tp, fp=fp, fn=fn, tn=tn, mcc=B.mcc(tp, fp, fn, tn),
                 precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None,
                 false_certification=fp / (fp + tn) if fp + tn else None)
        cc = [dict(c, link=c[label]) for c in cs]
        if len({c['cluster'] for c in cc}) > 2:
            r['mcc_ci'] = B.boot(cc, a, 'link')
            if a != 'GraphAudit':
                n01, n10, p = B.mcnemar(cc, 'GraphAudit', a, 'link'); r['vs_graphaudit'] = dict(graphaudit_only_right=n01, other_only_right=n10, p_mcnemar=p)
        res[a] = r
    return res


def main():
    dev = [c for w in DEV for c in cases_for(w, 'dev')]
    import r40_worlds as TW
    test = [c for w in TW.TEST_WORLDS for c in cases_for(w, 'test')]
    res = dict(n_dev=len(dev), n_test=len(test), test_worlds_done=sorted({c['cluster'] for c in test}))
    for nm, cs in (('test', test), ('dev', dev), ('all', dev + test)):
        res[nm] = dict(claim=summarise(cs, 'claim'))
        if all('consequence' in c for c in cs) and cs:
            res[nm]['consequence'] = summarise(cs, 'consequence'); res[nm]['link'] = summarise(cs, 'link')
    # agreement between claim truth and consequence
    both = [c for c in dev + test if c.get('claim') is not None and 'consequence' in c]
    res['claim_vs_consequence'] = dict(n=len(both), claim_true_helped=sum(c['claim'] and c['consequence'] for c in both),
                                       claim_true_not_helped=sum(c['claim'] and not c['consequence'] for c in both),
                                       claim_false_helped=sum((not c['claim']) and c['consequence'] for c in both),
                                       claim_false_not_helped=sum((not c['claim']) and not c['consequence'] for c in both))
    res['cases'] = dev + test
    json.dump(res, open(f'{R40}/claims.json', 'w'), indent=1, default=float)
    for nm in ('test', 'dev', 'all'):
        print('==', nm)
        for lab, T in res[nm].items():
            for a, r in T.items():
                ci = r.get('mcc_ci'); vs = r.get('vs_graphaudit')
                print(f"  {lab:11s} {a:20s} n {r['n']:3d} pos {r['positives']:3d} TP {r['tp']:3d} FP {r['fp']:3d} FN {r['fn']:3d} MCC {r['mcc']:.2f}"
                      + (f" [{ci[0]:.2f},{ci[1]:.2f}]" if ci else '') + (f" McN {vs['graphaudit_only_right']}:{vs['other_only_right']} p={vs['p_mcnemar']:.3g}" if vs else ''))
    print(res['claim_vs_consequence'])


if __name__ == '__main__' and len(sys.argv) == 1:
    main()


MATCHED = ['dbe_kt22_c2l_a0p87', 'dbe_kt22_c2t_a0p3', 'junyi_c2t_a0p64', 'junyi_cmpc_a2p22', 'dbe_kt22_bkc_learnonly']


def matched_cases():
    out = []
    for name in MATCHED:
        R = B.runs(f'control_{name}_f{50 if name.startswith("dbe") else 25}')
        for i in range(0, len(R) - 1, 2):
            td, tc = B.tiers(R[i]['planted']), B.tiers(R[i + 1]['planted'])
            out.append(dict(id=f'control:{name}:planted:pair{i // 2}', family='matched', cluster=name, claim=True,
                            dec={a: bool(td[a] and tc[a]) for a in RULES}))
    return out


def combined():
    from scipy.stats import beta
    cp = lambda k, n: [float(beta.ppf(.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.0]
    d = json.load(open(f'{R40}/claims.json'))
    sim = [dict(c, family=c['split']) for c in d['cases'] if c['claim'] is not None]
    ctrl = [dict(c, claim=c['link']) for c in B.control_cases()]
    out = {}
    for nm, cs in (('held_out_test', [c for c in sim if c['family'] == 'test']),
                   ('development', [c for c in sim if c['family'] == 'dev']),
                   ('real_sequences', ctrl),
                   ('all', sim + ctrl),
                   ('all_with_matched', sim + ctrl + matched_cases())):
        T = summarise(cs, 'claim')
        for a, r in T.items():
            neg = r['fp'] + r['tn']; r['false_certification_ci'] = cp(r['fp'], neg) if neg else None
        out[nm] = T
    json.dump(out, open(f'{R40}/claims_combined.json', 'w'), indent=1, default=float)
    for nm, T in out.items():
        print('==', nm)
        for a, r in T.items():
            ci = r.get('mcc_ci'); vs = r.get('vs_graphaudit'); fc = r['false_certification_ci']
            print(f"  {a:20s} n {r['n']:3d} pos {r['positives']:3d} TP {r['tp']:3d} FP {r['fp']:3d} FN {r['fn']:3d} prec {r['precision'] or 0:.2f} rec {r['recall'] or 0:.2f} FCR {r['false_certification']:.3f} [{fc[0]:.3f},{fc[1]:.3f}] MCC {r['mcc']:.2f}"
                  + (f" [{ci[0]:.2f},{ci[1]:.2f}]" if ci else '') + (f" McN {vs['graphaudit_only_right']}:{vs['other_only_right']} p={vs['p_mcnemar']:.3g}" if vs else ''))


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'combined':
    combined()
