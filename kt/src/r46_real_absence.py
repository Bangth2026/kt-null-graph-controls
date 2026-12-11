"""Release 31 (ESWA V12): Algorithm 6 on real answers (exploratory; not pre-registered).

The fifth held-out test evaluated Algorithm 6 in simulated worlds only, and on the nine real structures it changed no
verdict. This script asks what Algorithm 6 does on real learner answers, using two logs that are in the release:

  a09sb   ASSISTments 2009-10 skill builder, archived frame (results_r42/a09sb.parquet), 1,719 discovery learners
  xeshf   XES3G5M, public Hugging Face copy (Atomi/XES3G5M_interaction_sequences, train split, SHA-256 0be9cb7fed2951ac...cba817485d),
          rebuilt exactly as for the fourth held-out test, about 4,200 discovery learners

Graphs (no answers are redrawn; every answer is the learner's own):
  mined      M, the 100 most frequent consecutive KC pairs, oriented by practice (as in the third and fourth tests)
  reversed   M transposed
  rw01-rw20  20 degree-preserving rewirings of M. By Definition 1 their dependence is zero in expectation; a single
             rewiring keeps some links of M by chance, so its own theta is spread around zero with the SD of the
             rewired null (reported), which gives a label that does not come from the jackknife.

Pilots: disjoint subsamples of 500 discovery learners (3 for a09sb, 8 for xeshf). For each pilot the reference is
Algorithm 6's estimate on the remaining discovery learners of the same log (fresh learners, independent of the pilot).

Usage: python r46_real_absence.py prep | run <corpus> | analyse
"""
import os, sys, json, time, numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f'{ROOT}/results_r46'; os.makedirs(OUT, exist_ok=True)
HF = os.environ.get('XES_HF', '/home/claude/raw/xes')
TMIN, ALPHA, POWER, NSTAR, PILOT = 0.01, 0.05, 0.8, 205, 500
NPILOT = {'a09sb': 3, 'xeshf': 8}
NRW = 20


def prep_xeshf():
    """Identical to r43_heldout4.prep_xeshf (copied to avoid its torch import)."""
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
    print('xeshf', out.user.nunique(), 'learners', len(out), 'answers', len(names), 'KCs')


def load(corpus):
    f = f'{ROOT}/results_r42/a09sb.parquet' if corpus == 'a09sb' else f'{OUT}/xeshf.parquet'
    df = pd.read_parquet(f); K = int(df.kc.max()) + 1
    ftr = df[df.split == 'train'].reset_index(drop=True)
    M = np.load(f'{ROOT}/results_r42/mined_a09sb.npy' if corpus == 'a09sb' else f'{ROOT}/results_r43/mined_xeshf.npy')
    return ftr, K, M.astype(np.float32)


def graphs(M):
    G = {'mined': M, 'reversed': M.T.copy()}
    for j in range(1, NRW + 1):
        G[f'rw{j:02d}'] = C.rewire(M, seed=9100 + j).astype(np.float32)
    return G


def decide(log, G, seed):
    a = C.audit(log, G, M=500, D=0, sym=False, seed=seed)
    jk = C.jackknife(log, G, groups=20, M=200, seed=seed)
    za, zp = norm.ppf(1 - ALPHA), norm.ppf(POWER); n = int(log.N); out = {}
    for g in G:
        th, se = float(a[g]['theta']), float(jk[g]['theta']['se']); U = th + za * se
        res = 'dependence' if a[g]['p_rew'] <= ALPHA else ('absent' if U < TMIN else 'undecided')
        out[g] = dict(theta=th, se=se, upper=U, p_rew=float(a[g]['p_rew']), null_sd=float(a[g]['S_null_sd']), outcome=res,
                      calibrated='dependence' if a[g]['p_rew'] <= ALPHA else ('absent' if n >= NSTAR else 'undecided'),
                      n_hat=int(np.ceil(n * ((za + zp) * se / TMIN) ** 2)), learners=n)
    return out


def run(corpus):
    ftr, K, M = load(corpus); G = graphs(M)
    overlap = {g: float((A * M).sum() / M.sum()) for g, A in G.items()}
    us = np.array(sorted(ftr.user.unique())); rng = np.random.default_rng(4600)
    perm = rng.permutation(us); R = dict(corpus=corpus, learners=int(len(us)), K=K, overlap_with_mined=overlap)
    t = time.time(); R['full'] = decide(C.Log(ftr, K), G, seed=0); print(corpus, 'full', round(time.time() - t), flush=True)
    R['pilots'] = []
    for p in range(NPILOT[corpus]):
        pu = set(perm[p * PILOT:(p + 1) * PILOT])
        pil = ftr[ftr.user.isin(pu)].reset_index(drop=True); rest = ftr[~ftr.user.isin(pu)].reset_index(drop=True)
        t = time.time()
        R['pilots'].append(dict(pilot=decide(C.Log(pil, K), G, seed=100 + p), reference=decide(C.Log(rest, K), G, seed=200 + p)))
        print(corpus, 'pilot', p, round(time.time() - t), flush=True)
    json.dump(R, open(f'{OUT}/real_absence_{corpus}.json', 'w'), indent=1, default=float)


def analyse():
    rows = []
    for corpus in NPILOT:
        R = json.load(open(f'{OUT}/real_absence_{corpus}.json'))
        for p, P in enumerate(R['pilots']):
            for g, v in P['pilot'].items():
                rf = P['reference'][g]; lo, hi = rf['theta'] - 1.96 * rf['se'], rf['theta'] + 1.96 * rf['se']
                cls = 'DEP+' if lo > TMIN else ('DEP-' if hi < TMIN else 'ambiguous')
                fl = R['full'][g]
                rows.append(dict(corpus=corpus, pilot=p, graph=g, kind=g if g in ('mined', 'reversed') else 'rewired',
                                 overlap=R['overlap_with_mined'][g], cls=cls, ref_theta=rf['theta'], ref_se=rf['se'],
                                 ref_null_sd=rf['null_sd'], outcome=v['outcome'], calibrated=v['calibrated'], n_hat=v['n_hat'],
                                 pilot_theta=v['theta'], pilot_se=v['se'], full_outcome=fl['outcome'], full_theta=fl['theta'],
                                 full_se=fl['se'], full_n_hat=fl['n_hat'], full_null_sd=fl['null_sd']))
    df = pd.DataFrame(rows); df.to_csv(f'{OUT}/real_absence_cases.csv', index=False)
    S = {}
    for corpus, d in df.groupby('corpus'):
        s = {}
        for kind, e in d.groupby('kind'):
            s[kind] = dict(cases=int(len(e)), classes=e.cls.value_counts().to_dict(),
                           alg6=e.outcome.value_counts().to_dict(), calibrated=e.calibrated.value_counts().to_dict(),
                           alg6_rejected_by_class=e[e.outcome == 'absent'].cls.value_counts().to_dict(),
                           calibrated_rejected_by_class=e[e.calibrated == 'absent'].cls.value_counts().to_dict(),
                           n_hat_median_undecided=float(e[e.outcome == 'undecided'].n_hat.median()) if (e.outcome == 'undecided').any() else None)
        f = d.drop_duplicates('graph')
        s['full_log'] = {k: e.full_outcome.value_counts().to_dict() for k, e in f.groupby('kind')}
        s['full_theta_points'] = {g: [round(100 * r.full_theta, 2), round(100 * r.full_se, 2), int(r.full_n_hat)] for r in f.itertuples() for g in [r.graph] if r.kind != 'rewired'}
        rw = f[f.kind == 'rewired']
        s['rewired_full'] = dict(theta_mean_points=float(100 * rw.full_theta.mean()), theta_sd_points=float(100 * rw.full_theta.std()),
                                 null_sd_points=float(100 * rw.full_null_sd.median()), overlap_median=float(rw.overlap.median()),
                                 n_hat_median=float(rw.full_n_hat.median()))
        S[corpus] = s
    uns = df.cls != 'DEP-'
    S['pooled'] = dict(cases=int(len(df)), alg6_rejected=int((df.outcome == 'absent').sum()), alg6_unsupported=int(((df.outcome == 'absent') & uns).sum()),
                       alg6_wrong_DEP_plus=int(((df.outcome == 'absent') & (df.cls == 'DEP+')).sum()),
                       calibrated_rejected=int((df.calibrated == 'absent').sum()), calibrated_unsupported=int(((df.calibrated == 'absent') & uns).sum()),
                       calibrated_wrong_DEP_plus=int(((df.calibrated == 'absent') & (df.cls == 'DEP+')).sum()),
                       classes=df.cls.value_counts().to_dict())
    from scipy.stats import binomtest
    a6 = (df.outcome == 'absent') & uns; cal = (df.calibrated == 'absent') & uns
    b, c = int((cal & ~a6).sum()), int((a6 & ~cal).sum())
    S['pooled']['mcnemar'] = dict(calib_only=b, alg6_only=c, p_one_sided=float(binomtest(b, b + c, .5, alternative='greater').pvalue) if b + c else None)
    json.dump(S, open(f'{OUT}/real_absence.json', 'w'), indent=1, default=float); print(json.dumps(S, indent=1, default=float))


if __name__ == '__main__':
    a = sys.argv[1:]
    {'prep': prep_xeshf, 'run': lambda: run(a[1]), 'analyse': analyse}[a[0]]()
