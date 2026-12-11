"""Release 29 (ESWA V10): fourth held-out test, pre-registered in prereg/r43_heldout4.json.

Question (reviewer item T2 on V9): in the third test every true claim pointed the way practice ran, so a test that
only reads practice order would also have been right. Does GraphAudit certify true claims whose links run AGAINST
practice order, and does it keep refusing the practice-order graph when that graph's claims are false? And how much
recall is left at the strength of dependence that the real logs actually show?

Corpora (real KC sequences, answers redrawn):
  a09sb   ASSISTments 2009-10 skill builder, the archived frame of release 28 (results_r42/a09sb.parquet), 50%
  xeshf   XES3G5M, public Hugging Face copy (Atomi/XES3G5M_interaction_sequences, train split, first window per
          learner, first KC of each question, 6,000 learners with seed 2026), 25%. The copy used in releases 27-28
          was built from the Google Drive release and cannot be rebuilt in the workspace; this copy is a new log
          of the same corpus, and its mined graph is rebuilt from it.
Subsamples 40-59 (releases 28 used 20-39); subsamples 2i and 2i+1 form one case (discovery, confirmation).

Graph M: the 100 most frequent unordered pairs of distinct consecutive KCs among all discovery learners, each oriented
by its more frequent direction (as release 28). M' = transpose of M (links against practice order).

Families (base logit theta_u + beta_k + gamma x fitted to the real answers of each subsample; forward-only effects)
  against_share   effect along M', share form, lambda_f = 2
  against_count   effect along M', count form, lambda_f = 2 / mean degree
  with_fitted     effect along M, share form, lambda_f = LAMFIT
  against_fitted  effect along M', share form, lambda_f = LAMFIT
LAMFIT = 0.32, the larger share coefficient of Eq. (4) fitted for M on all real discovery answers of XES3G5M
(lambda_f = 0.32, lambda_b = 0.29), used for both corpora because the skill builder shows no dependence along its mined
links (lambda_f = 0.004, lambda_b = -0.044); computed and frozen before registration (`python r43_heldout4.py fitted`).
Claims: the graph along which the effect runs makes a true claim; the other orientation makes a false claim.

Usage: python r43_heldout4.py prep | fitted | run <corpus> <family> <sub> | analyse
"""
import os, sys, json, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C, ga_kappa2 as K2, r38_exp as E
import r39_benchmark as B
import r42_heldout3 as H3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f'{ROOT}/results_r43'; os.makedirs(OUT, exist_ok=True)
HF = '/home/claude/raw/xes'
FRAC = {'a09sb': 0.5, 'xeshf': 0.25}
FAMILIES = ('against_share', 'against_count', 'with_fitted', 'against_fitted')
SUBS = tuple(range(40, 60))
LAM = 2.0
LAMFIT = 0.32


def prep_xeshf():
    """XES3G5M from the public Hugging Face copy, first window of each learner (pyKT form)."""
    import prep
    prep.RNG = np.random.default_rng(2026)
    d = pd.read_parquet(f'{HF}/train.parquet').groupby('uid', sort=False).head(1)
    rows = []
    for uid, cs, rs, sm, rp in zip(d.uid, d.concepts, d.responses, d.selectmasks, d.is_repeat):
        cs = np.asarray(cs); rs = np.asarray(rs); sm = np.asarray(sm); rp = np.asarray(rp)
        k = (sm == 1) & (rp == 0) & (cs >= 0) & (rs >= 0)
        rows.append(pd.DataFrame({'user': uid, 'kc': cs[k], 'correct': rs[k], 'order': np.arange(len(cs))[k]}))
    x = pd.concat(rows); x['correct'] = x.correct.astype(int).clip(0, 1); x = x.sort_values(['user', 'order'], kind='stable')
    n = x.groupby('user').size(); keep = n[n >= prep.MINI].index
    keep = prep.RNG.choice(np.array(keep), prep.MAXU, replace=False) if len(keep) > prep.MAXU else keep
    x = x[x.user.isin(set(keep))].copy(); x = x.groupby('user', sort=False).head(200)
    names = sorted(x.kc.astype(str).unique()); idx = {k: i for i, k in enumerate(names)}
    out = pd.DataFrame(dict(user=x.user.astype(str).values, kc=x.kc.astype(str).map(idx).values, correct=x.correct.values))
    out['split'] = out.user.map(C.split_of); out.to_parquet(f'{OUT}/xeshf.parquet')
    print('xeshf', out.user.nunique(), 'learners', len(out), 'answers', len(names), 'KCs', round(out.correct.mean(), 3))


def frames(corpus, frac, sub):
    if corpus == 'a09sb': return H3.frames('a09sb', frac, sub)
    df = pd.read_parquet(f'{OUT}/xeshf.parquet'); K = int(df.kc.max()) + 1; ftr = df[df.split == 'train'].reset_index(drop=True)
    if frac >= 1.0: return ftr, ftr, K
    us = np.array(sorted(ftr.user.unique())); keep = set(np.random.default_rng(12345 + sub).choice(us, int(round(frac * len(us))), replace=False))
    return ftr[ftr.user.isin(keep)].reset_index(drop=True), ftr, K


def graph(corpus):
    if corpus == 'a09sb': return H3.graph('a09sb')
    f = f'{OUT}/mined_xeshf.npy'
    if not os.path.exists(f):
        _, ftr, K = frames(corpus, 1.0, 0); np.save(f, H3.mined(ftr, K))
    return np.load(f)


def cmd_fitted():
    out = {}
    for corpus in FRAC:
        _, ftr, K = frames(corpus, 1.0, 0); lg = C.Log(ftr, K); A = graph(corpus)
        f = K2.fit(lg, A, progress=False)
        out[corpus] = dict(lf=float(f['lf']), lb=float(f['lb']), lam_fit=float(max(f['lf'], f['lb'], 0.0)),
                           learners=int(lg.N), answers=int(len(lg.kc)), K=int(K), edges=int(A.sum()), correct=float(lg.c.mean()))
        print(corpus, out[corpus], flush=True)
    json.dump(out, open(f'{OUT}/fitted.json', 'w'), indent=1)


def make(corpus, family, sub):
    tr, _, K = frames(corpus, FRAC[corpus], sub); lg = C.Log(tr, K); M = graph(corpus); Mt = M.T.copy()
    x = lg.practice(); u = lg.learner_index(); k = lg.kc.astype(np.int64)
    fit = C.fit_additive(lg); base = fit['theta'][u] + fit['beta'][k] + fit['gamma'] * x
    lamfit = LAMFIT
    P = M if family == 'with_fitted' else Mt            # graph along which the effect runs
    cnt = family.endswith('count'); din = P.sum(0); dout = P.sum(1)
    dbar = float(np.r_[din[din > 0], dout[dout > 0]].mean())
    lam = lamfit if family.endswith('fitted') else (LAM / dbar if cnt else LAM)
    ip, ii = C.csr(P.T); op, oi = C.csr(P)
    c = K2._redraw(lg.starts, lg.kc, K, base, 0.0, float(lam), 0.0, ip, ii, op, oi, 7300 + sub, cnt)
    return lg.with_answers(np.asarray(c, np.int8)), {'mined': M, 'reversed': Mt}, dict(lf=lam, lb=0.0, mean_degree=dbar,
                                                                                    true_graph='mined' if P is M else 'reversed')


def cmd_run(corpus, family, sub):
    sub = int(sub); lg, G, prm = make(corpus, family, sub); t = time.time()
    r = E.full_audit(lg, G, D=100, Dk=60, seed=sub)
    r.update(learners=lg.N, answers=int(len(lg.kc)), seconds=time.time() - t, correct=float(lg.c.mean()), **prm)
    json.dump(r, open(f'{OUT}/h4_{corpus}_{family}_s{sub}.json', 'w'), indent=1, default=float)
    print(corpus, family, sub, 'written', round(time.time() - t), flush=True)


def cmd_analyse():
    from scipy.stats import beta, binomtest
    cp = lambda k, n: [float(beta.ppf(.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.0]
    cases = []
    for corpus in FRAC:
        for fam in FAMILIES:
            for i in range(0, len(SUBS), 2):
                fd, fc = f'{OUT}/h4_{corpus}_{fam}_s{SUBS[i]}.json', f'{OUT}/h4_{corpus}_{fam}_s{SUBS[i + 1]}.json'
                if not (os.path.exists(fd) and os.path.exists(fc)): continue
                rd, rc = json.load(open(fd)), json.load(open(fc))
                for g in ('mined', 'reversed'):
                    td, tc = B.tiers(rd[g]), B.tiers(rc[g])
                    cases.append(dict(id=f'{corpus}:{fam}:{g}:pair{i // 2}', corpus=corpus, family=fam, graph=g, cluster=f'{corpus}:{fam}',
                                      claim=bool(g == rd['true_graph']), with_practice=bool(g == 'mined'),
                                      dec={a: bool(td[a] and tc[a]) for a in B.AUDITORS},
                                      single={a: bool(td[a]) for a in B.AUDITORS}))
    out = dict(n=len(cases), rules={})
    for a in B.AUDITORS:
        tp = sum(c['dec'][a] and c['claim'] for c in cases); fp = sum(c['dec'][a] and not c['claim'] for c in cases)
        pos = sum(c['claim'] for c in cases); neg = len(cases) - pos
        out['rules'][a] = dict(tp=tp, fp=fp, positives=pos, negatives=neg, recall=tp / pos if pos else None,
                               fcr=fp / neg if neg else None, fcr_ci=cp(fp, neg) if neg else None,
                               tp_by_family={f: sum(c['dec'][a] and c['claim'] for c in cases if c['family'] == f) for f in FAMILIES},
                               fp_by_family={f: sum(c['dec'][a] and not c['claim'] for c in cases if c['family'] == f) for f in FAMILIES},
                               tp_by_corpus={k: sum(c['dec'][a] and c['claim'] for c in cases if c['corpus'] == k) for k in FRAC})
    strong = [c for c in cases if c['family'] in ('against_share', 'against_count')]
    out['H5_strong_against_tp'] = sum(c['dec']['GraphAudit'] and c['claim'] for c in strong)
    out['H5_strong_against_n'] = sum(c['claim'] for c in strong)
    # practice-order reader: certifies the mined graph whenever it carries dependence (a rule that orients by practice)
    out['practice_reader'] = dict(tp=sum(c['claim'] and c['with_practice'] for c in cases),
                                  fp=sum((not c['claim']) and c['with_practice'] for c in cases))
    n01 = sum(c['dec']['+ omega (V5 rule)'] and not c['dec']['GraphAudit'] and not c['claim'] for c in cases)
    n10 = sum(c['dec']['GraphAudit'] and not c['dec']['+ omega (V5 rule)'] and not c['claim'] for c in cases)
    out['mcnemar_false_omega_vs_ga'] = dict(omega_only=n01, ga_only=n10,
                                            p_one_sided=float(binomtest(n01, n01 + n10, 0.5, alternative='greater').pvalue) if n01 + n10 else 1.0)
    out['cases'] = cases
    json.dump(out, open(f'{OUT}/heldout4.json', 'w'), indent=1, default=float)
    for a, r in out['rules'].items():
        print(f"{a:20s} TP {r['tp']}/{r['positives']} FP {r['fp']}/{r['negatives']} CI {[round(v, 3) for v in r['fcr_ci']]} TP {r['tp_by_family']} FP {r['fp_by_family']}")
    print('H5', out['H5_strong_against_tp'], '/', out['H5_strong_against_n'], 'practice reader', out['practice_reader'], out['mcnemar_false_omega_vs_ga'])


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'prep': prep_xeshf()
    elif a[0] == 'fitted': cmd_fitted()
    elif a[0] == 'run': cmd_run(*a[1:])
    elif a[0] == 'analyse': cmd_analyse()
