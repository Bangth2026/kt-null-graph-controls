"""Release 28 (ESWA V9): third held-out test, pre-registered in prereg/r42_orientation.json.

Question: on real KC sequences of corpora that no orientation test was designed on, does the kappa tier stop
symmetric dependence that the omega tier lets through, and does the rule hold when the dependence has a functional
form other than the one Eq. (4) assumes?

Corpora (real KC sequences, answers redrawn): ASSISTments 2009-10 skill-builder (a09sb, corrected release, 50% of
discovery learners per subsample) and XES3G5M (xes, 25%). Subsamples 20-39 (earlier releases used 0-9). No
orientation test was designed on either corpus.

Graph: 'mined' = the 100 most frequent ordered transitions between distinct KCs among all discovery learners of the
corpus, each pair oriented by its more frequent direction (a graph of the kind a designer mines from practice order).
Its reversal 'reversed' is audited on the same logs.

Families (base logit theta_u + beta_k + gamma x fitted to the real answers of the subsample)
  fwd_share  forward-only effect, share form: lambda_f = 2, lambda_b = 0 on the share of mastered in-neighbours
  fwd_count  forward-only effect, count form: lambda_f = 2 / mean in-degree, on the number of mastered in-neighbours
  sym_share  symmetric dependence, share form: lambda_f = lambda_b = 2
  sym_count  symmetric dependence, count form: lambda_f = lambda_b = 2 / mean degree
Claims: 'mined' on fwd logs is true; 'reversed' on fwd logs and both graphs on sym logs are false.
Subsamples 2i and 2i+1 form one case (discovery, confirmation): 10 cases per family, corpus and graph.

Usage: python r42_heldout3.py run <corpus> <family> <sub>
       python r42_heldout3.py analyse
"""
import os, sys, json, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C, ga_kappa2 as K2, r38_exp as E
import r39_benchmark as B
from r35_ngselect import load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f'{ROOT}/results_r42'; os.makedirs(OUT, exist_ok=True)
FRAC = {'a09sb': 0.5, 'xes': 0.25}
RAW_A09SB = '/home/claude/raw/a09/skill_builder_data_corrected.csv'
FAMILIES = ('fwd_share', 'fwd_count', 'sym_share', 'sym_count')
SUBS = tuple(range(20, 40))
LAM = 2.0


def a09sb():
    f = f'{OUT}/a09sb.parquet'
    if not os.path.exists(f):
        d = pd.read_csv(RAW_A09SB, low_memory=False, encoding='latin-1', usecols=['order_id', 'user_id', 'skill_id', 'correct', 'original'])
        d = d[(d.original == 1) & d.skill_id.notna()].copy(); d['skill_id'] = d.skill_id.astype(str).str.split('_').str[0]
        d = d.sort_values(['user_id', 'order_id']).groupby('user_id', sort=False).head(200)
        n = d.groupby('user_id').size(); d = d[d.user_id.isin(n[n >= 15].index)]
        names = sorted(d.skill_id.unique()); idx = {k: i for i, k in enumerate(names)}
        x = pd.DataFrame(dict(user=d.user_id.values, kc=d.skill_id.map(idx).values, correct=(d.correct.values >= 1).astype(int)))
        x['split'] = x.user.map(C.split_of); x.to_parquet(f)
    return pd.read_parquet(f)


def frames(corpus, frac, sub):
    if corpus == 'a09sb':
        df = a09sb(); K = int(df.kc.max()) + 1; ftr = df[df.split == 'train'].reset_index(drop=True)
        us = np.array(sorted(ftr.user.unique())); keep = set(np.random.default_rng(12345 + sub).choice(us, int(round(frac * len(us))), replace=False))
        return ftr[ftr.user.isin(keep)].reset_index(drop=True), ftr, K
    if corpus == 'junyi':
        df = load('junyi', frac, sub); full = load('junyi', 1.0, 0); K = int(full.kc.max()) + 1
        return df[df.split == 'train'].reset_index(drop=True), full[full.split == 'train'].reset_index(drop=True), K
    if corpus == 'xes':
        df = load('xes3g5m', frac, sub); full = load('xes3g5m', 1.0, 0); K = int(full.kc.max()) + 1
        tr = df[df.split == 'train'].reset_index(drop=True); ftr = full[full.split == 'train'].reset_index(drop=True)
        return tr, ftr, K
    tr, _, _, K = E.corpus(corpus, frac, sub); ftr, _, _, _ = E.corpus(corpus, 1.0, 0)
    return tr, ftr, K


def mined(ftr, K, n=100):
    f = f'{OUT}/mined_{ftr.attrs.get("name", "x")}.npy'
    lg = C.Log(ftr, K); cnt = {}
    for u in range(lg.N):
        s = lg.kc[lg.starts[u]:lg.starts[u + 1]]
        for a, b in zip(s[:-1], s[1:]):
            if a != b: cnt[(a, b)] = cnt.get((a, b), 0) + 1
    und = {}
    for (a, b), v in cnt.items():
        key = (min(a, b), max(a, b)); und[key] = und.get(key, 0) + v
    top = sorted(und, key=lambda k: (-und[k], k))[:n]; A = np.zeros((K, K), np.float32)
    for a, b in top:
        A[a, b] = 1 if cnt.get((a, b), 0) >= cnt.get((b, a), 0) else 0; A[b, a] = 1 - A[a, b]
    return A


def graph(corpus):
    f = f'{OUT}/mined_{corpus}.npy'
    if not os.path.exists(f):
        _, ftr, K = frames(corpus, 1.0, 0); np.save(f, mined(ftr, K))
    return np.load(f)


def make(corpus, family, sub):
    tr, _, K = frames(corpus, FRAC[corpus], sub); lg = C.Log(tr, K); A = graph(corpus)
    x = lg.practice(); u = lg.learner_index(); k = lg.kc.astype(np.int64)
    fit = C.fit_additive(lg); base = fit['theta'][u] + fit['beta'][k] + fit['gamma'] * x
    cnt = family.endswith('count'); din = A.sum(0); dout = A.sum(1)
    dbar = float(np.r_[din[din > 0], dout[dout > 0]].mean())
    lam = LAM / dbar if cnt else LAM
    lf, lb = (lam, 0.0) if family.startswith('fwd') else (lam, lam)
    ip, ii = C.csr(A.T); op, oi = C.csr(A)
    c = K2._redraw(lg.starts, lg.kc, K, base, 0.0, float(lf), float(lb), ip, ii, op, oi, 6200 + sub, cnt)
    return lg.with_answers(np.asarray(c, np.int8)), {'mined': A, 'reversed': A.T.copy()}, dict(lf=lf, lb=lb, mean_degree=dbar)


def cmd_run(corpus, family, sub):
    sub = int(sub); lg, G, prm = make(corpus, family, sub); t = time.time()
    r = E.full_audit(lg, G, D=100, Dk=60, seed=sub)
    for g, A in G.items():   # diagnostic only, not part of any registered rule: count-form kappa
        r[g].update({k + '_count': v for k, v in K2.orient_test(lg, A, D=60, seed=sub, progress=False, cnt=True).items()})
    r.update(learners=lg.N, answers=int(len(lg.kc)), seconds=time.time() - t, correct=float(lg.c.mean()), **prm)
    json.dump(r, open(f'{OUT}/h3_{corpus}_{family}_s{sub}.json', 'w'), indent=1, default=float)
    print(corpus, family, sub, 'written', round(time.time() - t), flush=True)


def cmd_analyse():
    from scipy.stats import beta, binomtest
    cp = lambda k, n: [float(beta.ppf(.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.0]
    cases = []
    for corpus in FRAC:
        for fam in FAMILIES:
            for i in range(0, len(SUBS), 2):
                fd, fc = f'{OUT}/h3_{corpus}_{fam}_s{SUBS[i]}.json', f'{OUT}/h3_{corpus}_{fam}_s{SUBS[i + 1]}.json'
                if not (os.path.exists(fd) and os.path.exists(fc)): continue
                rd, rc = json.load(open(fd)), json.load(open(fc))
                for g in ('mined', 'reversed'):
                    td, tc = B.tiers(rd[g]), B.tiers(rc[g])
                    kc = lambda r: r[g]['p_kappa_p_count'] <= 0.05
                    cases.append(dict(id=f'{corpus}:{fam}:{g}:pair{i // 2}', corpus=corpus, family=fam, graph=g, cluster=f'{corpus}:{fam}',
                                      claim=bool(fam.startswith('fwd') and g == 'mined'),
                                      dec={a: bool(td[a] and tc[a]) for a in B.AUDITORS},
                                      kappa_count_both=bool(kc(rd) and kc(rc))))
    out = dict(n=len(cases), rules={})
    for a in B.AUDITORS:
        tp = sum(c['dec'][a] and c['claim'] for c in cases); fp = sum(c['dec'][a] and not c['claim'] for c in cases)
        pos = sum(c['claim'] for c in cases); neg = len(cases) - pos
        sym = [c for c in cases if c['family'].startswith('sym')]
        out['rules'][a] = dict(tp=tp, fp=fp, positives=pos, negatives=neg, recall=tp / pos if pos else None,
                               fcr=fp / neg if neg else None, fcr_ci=cp(fp, neg) if neg else None,
                               fp_symmetric=sum(c['dec'][a] for c in sym), n_symmetric=len(sym),
                               fp_by_family={f: sum(c['dec'][a] and not c['claim'] for c in cases if c['family'] == f) for f in FAMILIES},
                               tp_by_family={f: sum(c['dec'][a] and c['claim'] for c in cases if c['family'] == f) for f in FAMILIES})
    sym = [c for c in cases if c['family'].startswith('sym')]
    n01 = sum(c['dec']['+ omega (V5 rule)'] and not c['dec']['GraphAudit'] for c in sym)
    n10 = sum(c['dec']['GraphAudit'] and not c['dec']['+ omega (V5 rule)'] for c in sym)
    out['H2_mcnemar_symmetric'] = dict(omega_only_certified=n01, graphaudit_only_certified=n10,
                                       p_one_sided=float(binomtest(n01, n01 + n10, 0.5, alternative='greater').pvalue) if n01 + n10 else 1.0)
    out['diagnostic_count_kappa'] = {f: dict(dep_omega_and_count_kappa=sum(c['dec']['+ omega (V5 rule)'] and c['kappa_count_both'] for c in cases if c['family'] == f and not c['claim']),
                                             negatives=sum(1 for c in cases if c['family'] == f and not c['claim'])) for f in FAMILIES}
    out['cases'] = cases
    json.dump(out, open(f'{OUT}/heldout3.json', 'w'), indent=1, default=float)
    for a, r in out['rules'].items():
        print(f"{a:20s} TP {r['tp']}/{r['positives']} FP {r['fp']}/{r['negatives']} FCR CI {r['fcr_ci']} sym FP {r['fp_symmetric']}/{r['n_symmetric']} {r['fp_by_family']} {r['tp_by_family']}")
    print(out['H2_mcnemar_symmetric']); print(out['diagnostic_count_kappa'])


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'run': cmd_run(*a[1:])
    elif a[0] == 'graph': print(int(graph(a[1]).sum()))
    elif a[0] == 'analyse': cmd_analyse()
