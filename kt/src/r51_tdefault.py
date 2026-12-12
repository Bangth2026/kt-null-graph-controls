"""Release 36 (ESWA V17): jackknife-SE inflation on real pilot logs and t quantiles as the default rejection boundary.

Not registered; no registered decision of a held-out test is overwritten (the registered rules stay in r45_absence.py and
r49_seqaudit.py and every registered table is reproduced by them). This script answers one question: is the normal
quantile safe for REJECTED on real logs, or should the t quantile be the default?

  python r51_tdefault.py inflation   # SE / spread of theta_hat over disjoint pilots: real logs (S15) and simulated worlds (5th test)
  python r51_tdefault.py levels      # level of REJECTED (Algorithms 6 and 7) at theta_min for normal and t quantiles, SE inflation 1.0-1.5
  python r51_tdefault.py recheck     # every registered rejection re-decided with t quantiles (5th test, 6th test, S15 pilots)
  KT_ROOT=<rebuilt worlds> python r51_tdefault.py continue   # 6th test: the one rejection the t default postpones, continued as the protocol prescribes
Outputs results_r51/*.json.
"""
import os, sys, json, glob, numpy as np, pandas as pd
from scipy.stats import norm, t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{ROOT}/results_r51'; os.makedirs(OUT, exist_ok=True)
TMIN, ALPHA, GROUPS = 0.01, 0.05, 20


def _pooled(df, key):
    """sqrt(mean SE^2 / mean var(theta_hat)) over graphs: ratio of the jackknife SE to the spread of theta_hat across
    disjoint pilots. Pooling variances avoids the upward bias of a median of per-graph ratios from few pilots."""
    G = df.groupby(key).agg(v=('pilot_theta', lambda x: x.var(ddof=1)), s2=('pilot_se', lambda x: (x ** 2).mean()))
    return float(np.sqrt(G.s2.mean() / G.v.mean()))


def _median_ratio(df, key):
    G = df.groupby(key).agg(sd=('pilot_theta', lambda x: x.std(ddof=1)), se=('pilot_se', 'median'))
    return float((G.se / G.sd).median())


def inflation(B=5000, seed=0):
    rng = np.random.default_rng(seed); res = {}
    real = pd.read_csv(f'{ROOT}/results_r46/real_absence_cases.csv')
    for corpus, d in real.groupby('corpus'):
        pilots = sorted(d.pilot.unique()); graphs = sorted(d.graph.unique()); r = _pooled(d, 'graph')
        bg = []  # bootstrap over graphs
        for _ in range(B):
            gs = rng.choice(graphs, len(graphs)); bg.append(_pooled(pd.concat([d[d.graph == g].assign(graph=f'{g}#{i}') for i, g in enumerate(gs)]), 'graph'))
        lo = [_pooled(d[d.pilot != q], 'graph') for q in pilots] if len(pilots) > 2 else []  # delete-one-pilot range
        res[corpus] = dict(pilots=len(pilots), graphs=len(graphs), learners_per_pilot=500, pooled_ratio=r,
                           ci95_graph_bootstrap=[float(x) for x in np.percentile(bg, [2.5, 97.5])],
                           delete_one_pilot_range=[float(min(lo)), float(max(lo))] if lo else None,
                           median_of_per_graph_ratios=_median_ratio(d, 'graph'))
    both = real.assign(key=real.corpus + '/' + real.graph)
    res['real_pooled_both'] = _pooled(both, 'key')
    h5 = pd.read_csv(f'{ROOT}/results_r45/heldout5_cases.csv').assign(key=lambda x: x.world + '/' + x.graph)
    res['simulated_fifth_test'] = dict(graphs=int(h5.key.nunique()), pilots_per_graph=3, pooled_ratio=_pooled(h5, 'key'),
                                       median_of_per_graph_ratios=_median_ratio(h5, 'key'))
    # bias of the median of per-graph ratios when each SD has 2 degrees of freedom (3 pilots) and SE is exact
    s = np.sqrt(rng.chisquare(2, 200000) / 2); res['median_ratio_bias_3_pilots_if_true_ratio_1'] = float(np.median(1 / s))
    json.dump(res, open(f'{OUT}/inflation.json', 'w'), indent=1); print(json.dumps(res, indent=1)); return res


def alg6_level(f, q):
    """Pr(REJECTED | theta = theta_min) for Algorithm 6 when SE^2 = f^2 sd^2 chi2_19 / 19: Pr(Z < -q f sqrt(W))."""
    w = np.linspace(1e-6, 8, 40001); dens = 19 * __import__('scipy.stats', fromlist=['chi2']).chi2.pdf(19 * w, 19)
    return float(np.trapezoid(norm.cdf(-q * f * np.sqrt(w)) * dens, w))


def levels(reps=20000, seed=5):
    import r50_levels as L
    L.init(); rng = np.random.default_rng(seed); C = L.cases(); res = {'alg6': {}, 'alg7': {}}
    z, t19 = norm.ppf(1 - ALPHA), tdist.ppf(1 - ALPHA, GROUPS - 1)
    for f in (0.93, 1.0, 1.1, 1.2, 1.27, 1.5):
        res['alg6'][f'{f}'] = {'normal': alg6_level(f, z), 't19': alg6_level(f, t19)}
        row = {}
        for lab, kw in (('normal', {}), ('t19k', dict(tcorr=True))):
            r = [float((L.simulate(c['se_u'], c['nsd_u'], TMIN, reps, rng, sd_true=c['se_u'] / f, **kw)[0] == 2).mean()) for c in C]
            row[lab] = {'mean': float(np.mean(r)), 'min': float(np.min(r)), 'max': float(np.max(r))}
        res['alg7'][f'{f}'] = row; print(f, res['alg6'][f'{f}'], row, flush=True)
    json.dump(res, open(f'{OUT}/levels.json', 'w'), indent=1); return res


def recheck():
    t19 = tdist.ppf(1 - ALPHA, GROUPS - 1); res = {}
    h5 = pd.read_csv(f'{ROOT}/results_r45/heldout5_cases.csv')
    ch = []
    for _, r in h5.iterrows():
        if r.pilot_outcome == 'absent' and not (r.pilot_theta + t19 * r.pilot_se < TMIN): ch.append(f'{r.world}/{r.graph}/p{r.pilot} pilot')
    fol = 0
    for fn in sorted(glob.glob(f'{ROOT}/results_r45/follow_*.json')):
        R = json.load(open(fn))
        for g, s in R.items():
            if isinstance(s, dict) and s.get('outcome') == 'absent':
                fol += 1
                if not (s['theta'] + t19 * s['se'] < TMIN): ch.append(f'{os.path.basename(fn)}/{g} follow-up')
    res['fifth_test'] = dict(pilot_rejections=int((h5.pilot_outcome == 'absent').sum()), followup_rejections_checked=fol, changed=ch)
    real = pd.read_csv(f'{ROOT}/results_r46/real_absence_cases.csv')
    res['real_answers_S15'] = dict(pilot_rejections=int((real.outcome == 'absent').sum()),
                                   full_log_rejections=int((real.full_outcome == 'absent').sum()))
    q = t19; z = norm.ppf(1 - ALPHA); zt = real.outcome == 'absent'; tt = zt & (real.pilot_theta + q * real.pilot_se < TMIN)
    fl = real.drop_duplicates(['corpus', 'graph']); fz = fl.full_outcome == 'absent'
    res['real_answers_S15'].update(pilot_rejections_t=int(tt.sum()), by_corpus_normal=real[zt].groupby('corpus').size().to_dict(),
                                   by_corpus_t=real[tt].groupby('corpus').size().to_dict(),
                                   full_log_rejections_rewirings_normal=int(fz.sum()), full_log_rejections_rewirings_t=int((fz & (fl.full_theta + q * fl.full_se < TMIN)).sum()),
                                   moved_pilots=real[zt & ~tt][['corpus', 'pilot', 'graph', 'cls']].to_dict('records'))
    # Eq. (6) with the t boundary: Pr(theta_hat + q SE < theta_min) with SE^2 = sigma^2 chi2_19/19, sigma = full-log SE of S15
    from scipy.stats import chi2
    w = np.linspace(1e-6, 8, 40001); dens = 19 * chi2.pdf(19 * w, 19); eq6 = {}
    r47 = json.load(open(f'{ROOT}/results_r47/reject_prob.json'))
    for g, se in r47['se_points'].items():
        eq6[g] = {f'{th:.2f}': {'normal_eq6': float(norm.cdf((1 - th) / se - z)),
                                't_exact': float(np.trapezoid(norm.cdf((1 - th) / se - q * np.sqrt(w)) * dens, w))} for th in (0, .25, .5, .75, 1, 1.2)}
    res['eq6_t'] = eq6
    six, n = [], 0
    for fn in sorted(glob.glob(f'{ROOT}/results_r49/h6_*.json')):
        R = json.load(open(fn))
        for g in ('true', 'reversed', 'rewired'):
            for s in R[g]['seq']:
                if s['decision'] == 'absent':
                    n += 1; ct = float(tdist.ppf(norm.cdf(s['c']), (GROUPS - 1) * s['look']))
                    if s['zR'] <= ct: six.append(dict(file=os.path.basename(fn), graph=g, look=s['look'], zR=s['zR'], c=s['c'], c_t=ct))
    res['sixth_test'] = dict(rejections=n, postponed=six)
    json.dump(res, open(f'{OUT}/recheck.json', 'w'), indent=1, default=float); print(json.dumps(res, indent=1, default=float)); return res


def cont():
    """Continue the sixth-test case whose look-1 rejection the t default postpones, exactly as r49_heldout6.run would
    have: stage-2 log big_log(w, next_n, 49000 + 10 w + p), stage-3 log seed 50000 + 10 w + p if needed."""
    import ga_core as C, r45_heldout5 as H, r45_absence as AB, r49_seqaudit as SA, r50_levels as L
    rc = json.load(open(f'{OUT}/recheck.json'))['sixth_test']['postponed']; out = []
    for c in rc:
        w = c['file'][3:].rsplit('_p', 1)[0]; p = int(c['file'].rsplit('_p', 1)[1].split('.')[0]); wi = H.WORLDS.index(w); g = c['graph']
        G = H.graphs(w); arch = json.load(open(f'{ROOT}/results_r49/{c["file"]}'))[g]
        d1, K = H.make_log(w, 500, 48000 + 10 * wi + p); r1 = AB.decide(C.Log(d1, K), {g: G[g]}, seed=p)[g]
        st = [{k: r1[k] for k in ('theta', 'se', 'p_rew', 'null_sd', 'n_hat', 'learners')}]
        repro = abs(st[0]['theta'] - arch['stages'][0]['theta']) < 1e-12 and abs(st[0]['se'] - arch['stages'][0]['se']) < 1e-12
        looks = [L.look_t(st, 500)]; N = 500
        for k, base in ((2, 49000), (3, 50000)):
            if looks[-1]['decision'] != 'continue': break
            n = looks[-1]['next_n']; d, K = H.big_log(w, n, base + 10 * wi + p)
            r = AB.decide(C.Log(d, K), {g: G[g]}, seed=p)[g]; st.append({q: r[q] for q in ('theta', 'se', 'p_rew', 'null_sd', 'n_hat', 'learners')})
            N += n; looks.append(L.look_t(st, N))
        h6 = pd.read_csv(f'{ROOT}/results_r49/heldout6_cases.csv')
        row = h6[(h6.world == w) & (h6.pilot == p) & (h6.graph == g)].iloc[0]
        out.append(dict(case=f'{w}/p{p}/{g}', reference_class=row.cls, ref_theta=float(row.ref_theta), pilot_reproduced=bool(repro),
                        stages=st, looks=looks, final=looks[-1]['decision'], learners=N))
        print(json.dumps(out[-1], indent=1, default=float), flush=True)
    json.dump(out, open(f'{OUT}/continued.json', 'w'), indent=1, default=float); return out


if __name__ == '__main__':
    {'inflation': inflation, 'levels': levels, 'recheck': recheck, 'continue': cont}[sys.argv[1]]()
