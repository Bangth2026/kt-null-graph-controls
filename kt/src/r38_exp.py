"""Release 24 (ESWA revision V4): every experiment of the revised article. Results in kt/results_r38/.

Subcommands (one job each; see jobs_r38*.txt):
  power <world> <frac> <sub>       Q1: tiers for the true, reversed, randomly oriented and transition-built graphs of a
                                   simulated world on a subsample of the training learners (D = 100 redraws, 500 rewirings)
  control <corpus> <frac> <sub>    Q2: tiers for the planted and the transition-built graph of a corpus-matched control
  negctl <family> <base> <sub>     Q2: new negative controls (no prerequisite effect) drawn from model families unlike
                                   Eq. (3): forget, slopes, bkt, sym (symmetric dependence between linked KCs)
  real <corpus>                    Q4: discovery (training learners) and confirmation (held-out learners), D = 200,
                                   jackknife intervals of theta_hat and omega_hat
  sens <corpus> <variant>          sensitivity of the real audits to the definitions of Algorithm 1
  baseline <corpus|world> [frac sub]  POKS and IITA graph-level auditors against the same rewirings
  nstar <corpus> <frac> <sub> <lam>   ASSISTments: power of the dependence tier for the transition-built graph planted
                                   with strength lam (the fitted forward coefficient, 'match', or twice it)
"""
import os, sys, json, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C
from r35_ngselect import load, transition_support
import r14_controls as R14, r20_controls as R20
OUT = C.OUT


def jdump(obj, name):
    json.dump(obj, open(f'{OUT}/{name}.json', 'w'), indent=1, default=float); print(name, 'written', flush=True)


# ----------------------------------------------------------------------------------------------- corpora
def sim_graphs(world, names, K, tr):
    Gt = R20.named_graph(f'{R20.DATA}/{world}_true.json', names) if not world.startswith('kss') else None
    return {'true': Gt, 'reversed': Gt.T.copy(), 'random_orientation': R20.named_graph(f'{R20.DATA}/sim_dbe_mixrnd_true.json', names),
            'transition': (transition_support(tr, K) > 0).astype(np.float32)}


def assist_frame(tag):
    from r35_seqnull import load_assist
    tr, K, _ = load_assist(tag, -1)
    names = None
    return tr, K


def a09sb_frame():
    d = pd.read_parquet('/home/claude/raw/a09sb/a09sb.parquet'); rows = []
    for u, s, g in zip(d.user_id, d.skill_ids, d.grades):
        for i, (a, b) in enumerate(zip(s, g)): rows.append((u, i, str(a).split('_')[0].split(',')[0], int(b)))
    x = pd.DataFrame(rows, columns=['user', 'order', 'kc_name', 'correct'])
    n = x.groupby('user').size(); x = x[x.user.isin(n[n >= 15].index)].groupby('user').head(200)
    names = sorted(x.kc_name.unique()); idx = {k: i for i, k in enumerate(names)}
    x['kc'] = x.kc_name.map(idx); return x[['user', 'kc', 'correct']].reset_index(drop=True), len(names)


def corpus(name, frac=1.0, sub=0):
    """Return training log, held-out log, graphs (dict of K x K arrays) and K."""
    if name in ('a09', 'a12', 'a09sb'):
        if name == 'a09sb': df, K = a09sb_frame()
        else: df, K = assist_frame(name)
        df['split'] = df.user.map(C.split_of); tr = df[df.split == 'train'].reset_index(drop=True); ho = df[df.split != 'train'].reset_index(drop=True)
        if frac < 1.0:
            us = np.array(sorted(tr.user.unique())); keep = set(np.random.default_rng(12345 + sub).choice(us, int(round(frac * len(us))), replace=False))
            tr = tr[tr.user.isin(keep)].reset_index(drop=True)
        gpath = f'{OUT}/graph_{name}_train.npy'
        if not os.path.exists(gpath):
            full = df[df.split == 'train'].reset_index(drop=True)
            np.save(gpath, (transition_support(full, K) > 0).astype(np.float32))
        return tr, ho, {'transition': np.load(gpath)}, K
    df = load(name, frac, sub); full = df if frac == 1.0 else load(name, 1.0, 0)
    K = int(full.kc.max()) + 1; names = R14.kc_names(full, K)
    tr = df[df.split == 'train'].reset_index(drop=True); ho = df[df.split != 'train'].reset_index(drop=True)
    full_tr = full[full.split == 'train'].reset_index(drop=True)
    if name.startswith('sim_'):
        G = sim_graphs(name, names, K, full_tr)
    else:
        G = {'transition': (transition_support(full_tr, K) > 0).astype(np.float32)}
        if name == 'junyi': G['map'] = R14.junyi_map(names)
        elif name == 'dbe_kt22':
            class A_: cond = 'expert_emb'; data = name
            G['relations'] = R20.authored(A_, df, K)
        elif name.startswith('junyi_'): G['planted'] = R14.junyi_map(names)
        elif name.startswith('dbe_kt22_'): G['planted'] = R20.named_graph(f'{R20.DATA}/{name}_true.json', names)
    return tr, ho, G, K


# ----------------------------------------------------------------------------------------------- one audit
def full_audit(log, graphs, D=100, Dk=100, M=500, seed=0, stats_kw=None, orient=True):
    r = C.audit(log, graphs, M=M, D=D, sym=False, seed=seed, stats_kw=stats_kw)
    if orient and Dk:
        for g, G in graphs.items():
            r[g].update(C.orient_test(log, G, D=Dk, seed=seed))
    return r


def flags(r, a=0.05):
    dep = r['p_rew'] <= a and r['p_seq'] <= a
    ori = (r.get('p_omega_ind') is not None and r['p_omega_ind'] <= a) and r.get('p_kappa', 1) <= a
    return dict(rew=bool(r['p_rew'] <= a), dep=bool(dep), omega=bool(r.get('p_omega_ind') is not None and r['p_omega_ind'] <= a),
                kappa=bool(r.get('p_kappa', 1) <= a), orient=bool(ori), both=bool(dep and ori))


# ----------------------------------------------------------------------------------------------- Q1, Q2
def cmd_power(world, frac, sub, Dk=40):
    tr, _, G, K = corpus(world, frac, sub); t = time.time()
    r = full_audit(C.Log(tr, K), G, seed=sub, D=60, Dk=(Dk if frac >= 0.5 else 0)); r['learners'] = int(tr.user.nunique()); r['seconds'] = time.time() - t
    jdump(r, f'power_{world}_f{int(round(frac * 1000))}_s{sub}')


def cmd_control(name, frac, sub, Dk=60):
    tr, _, G, K = corpus(name, frac, sub); t = time.time()
    r = full_audit(C.Log(tr, K), G, seed=sub, Dk=Dk); r['learners'] = int(tr.user.nunique()); r['seconds'] = time.time() - t
    jdump(r, f'control_{name}_f{int(round(frac * 100))}_s{sub}')


# ----------------------------------------------------------------------------------------------- new negative controls
@__import__('numba').njit(cache=True)
def _gen_forget(starts, kc, K, base, gam, decay, seed):
    """logit = base + gam * log(1 + effective practice); effective practice decays by `decay` per answer on other KCs."""
    np.random.seed(seed); out = np.zeros(len(kc), np.int8); eff = np.zeros(K); last = np.zeros(K, np.int64)
    for u in range(len(starts) - 1):
        for k in range(K): eff[k] = 0.0; last[k] = 0
        step = 0
        for t in range(starts[u], starts[u + 1]):
            k = kc[t]; e = eff[k] * decay ** (step - last[k])
            p = 1.0 / (1.0 + np.exp(-(base[t] + gam * np.log1p(e))))
            out[t] = 1 if np.random.random() < p else 0
            eff[k] = e + 1.0; last[k] = step; step += 1
    return out


@__import__('numba').njit(cache=True)
def _gen_bkt(starts, kc, K, prm, init_shift, seed):
    """Independent BKT per KC (no cross-KC term); learner-specific initial-knowledge shift on the logit scale."""
    np.random.seed(seed); out = np.zeros(len(kc), np.int8); L = np.zeros(K, np.bool_)
    for u in range(len(starts) - 1):
        sh = init_shift[u]
        for k in range(K):
            p0 = prm[k, 0]; lg = np.log(p0 / (1 - p0)) + sh; L[k] = np.random.random() < 1 / (1 + np.exp(-lg))
        for t in range(starts[u], starts[u + 1]):
            k = kc[t]; sl = prm[k, 2]; gu = prm[k, 3]
            pc = (1 - sl) if L[k] else gu
            out[t] = 1 if np.random.random() < pc else 0
            if not L[k] and np.random.random() < prm[k, 1]: L[k] = True
    return out


def make_negctl(family, base, sub):
    """Draw a log on the real KC sequences of `base` (dbe_kt22 at 50% or junyi at 25% of training learners, subsample
    `sub`) from a model without any prerequisite effect. Returns training log (redrawn) and the graphs to audit."""
    frac = 0.5 if base == 'dbe_kt22' else 0.25
    tr, _, G, K = corpus(base, frac, sub); lg = C.Log(tr, K); rng = np.random.default_rng(4000 + sub)
    x = lg.practice(); fit = C.fit_additive(lg); u = lg.learner_index(); k = lg.kc.astype(np.int64)
    base_eta = fit['theta'][u] + fit['beta'][k]
    if family == 'forget':
        c = _gen_forget(lg.starts, lg.kc, K, base_eta, max(fit['gamma'], 0.3) * 1.5, 0.9, 6000 + sub)
    elif family == 'slopes':
        gu = rng.normal(max(fit['gamma'], 0.3), 0.6, lg.N)
        p = 1 / (1 + np.exp(-(base_eta + gu[u] * x))); c = (rng.random(len(p)) < p).astype(np.int8)
    elif family == 'bkt':
        prm = C.fit_bkt(lg); sh = rng.normal(0, 1.0, lg.N); c = _gen_bkt(lg.starts, lg.kc, K, prm, sh, 6000 + sub)
    elif family == 'sym':
        Gp = G['relations'] if base == 'dbe_kt22' else G['map']
        m = C.sym_null_model(lg, Gp, x); lam = max(m['lam'], 1.0)
        c = C._redraw_sym(lg.starts, lg.kc, K, m['base'], lam, m['ptr'], m['idx'], 6000 + sub)
    else:
        raise ValueError(family)
    return lg.with_answers(np.asarray(c, np.int8)), G


def cmd_negctl(family, base, sub):
    lg, G = make_negctl(family, base, sub); t = time.time()
    r = full_audit(lg, G, seed=sub, Dk=60); r['learners'] = lg.N; r['seconds'] = time.time() - t; r['correct'] = float(lg.c.mean())
    jdump(r, f'negctl_{family}_{base}_s{sub}')


# ----------------------------------------------------------------------------------------------- Q4
def cmd_real(name, D=200, Dk=200):
    tr, ho, G, K = corpus(name); out = dict(corpus=name, K=K)
    for part, df in (('discovery', tr), ('confirmation', ho)):
        t = time.time(); lg = C.Log(df, K)
        out[part] = full_audit(lg, G, D=D, Dk=Dk); out[part]['learners'] = lg.N; out[part]['answers'] = int(len(lg.kc)); out[part]['seconds'] = time.time() - t
        print(name, part, round(time.time() - t), flush=True)
    out['jackknife'] = C.jackknife(C.Log(tr, K), G)
    jdump(out, f'real_{name}')


SENS = {'base': {}, 'two': dict(mode='two'), 'bkt': dict(mode='bkt'), 'split': dict(split=True),
        'grid5x4': dict(nb_acc=5), 'grid20x6': dict(nb_acc=20, vol_edges=(2, 5, 10, 20, 50)), 'w10': {}, 'w20': {}}


def cmd_sens(name, variant, D=60):
    tr, _, G, K = corpus(name); lg = C.Log(tr, K); kw = dict(SENS[variant])
    if variant == 'bkt': kw['bkt'] = C.fit_bkt(lg)
    mw = 10.0 if variant == 'w10' else (20.0 if variant == 'w20' else 5.0)
    r = C.audit(lg, G, M=500, D=D, sym=False, stats_kw=kw, min_w=mw)
    jdump(dict(corpus=name, variant=variant, res=r), f'sens_{name}_{variant}')


# ----------------------------------------------------------------------------------------------- baselines
def learner_kc_matrix(log):
    """Learner x KC final mastery (majority rule) with NaN for KCs never attempted."""
    M = np.full((log.N, log.K), np.nan); u = log.learner_index()
    df = pd.DataFrame(dict(u=u, k=log.kc, c=log.c)); g = df.groupby(['u', 'k']).c.agg(['sum', 'count'])
    s = g['sum'].values; n = g['count'].values; iu = g.index.get_level_values(0).values; ik = g.index.get_level_values(1).values
    M[iu, ik] = (s >= n - s).astype(float); return M


def pair_counts(M):
    O = ~np.isnan(M); X = np.nan_to_num(M)
    n11 = X.T @ X; n1_ = X.T @ O; n_1 = O.T @ X; nob = O.T.astype(float) @ O
    return n11, n1_, n_1, nob   # n1_[a,b] = learners with a solved and b observed


def poks_scores(M, pc=0.5, ac=0.10):
    """POKS (Desmarais et al. 2006) for every ordered pair a->b read as 'a is a prerequisite of b': the surmise
    'b solved => a solved' holds if P(a | b) > pc and P(not b | not a) > pc (binomial tests at ac) and a, b interact
    (chi-square at ac). Returns a K x K 0/1 acceptance matrix."""
    from scipy.stats import binom, chi2
    n11, n1_, n_1, nob = pair_counts(M)
    nb = n_1; na0 = nob - n1_          # b solved (a observed); a failed (b observed)
    n00 = nob - n1_ - n_1 + n11        # a failed and b failed
    p1 = binom.sf(n11 - 1, np.maximum(nb, 1), pc)          # P(X >= n11), X ~ Bin(nb, pc)
    p2 = binom.sf(n00 - 1, np.maximum(na0, 1), pc)
    n10 = n1_ - n11; n01 = n_1 - n11
    with np.errstate(all='ignore'):
        e = lambda r, c: r * c / np.maximum(nob, 1)
        chi = sum((o - e(r, c)) ** 2 / np.maximum(e(r, c), 1e-9) for o, r, c in
                  ((n11, n1_, n_1), (n10, n1_, nob - n_1), (n01, nob - n1_, n_1), (n00, nob - n1_, nob - n_1)))
    acc = (p1 < ac) & (p2 < ac) & (chi2.sf(chi, 1) < ac) & (nob >= 10)
    np.fill_diagonal(acc, False); return acc.astype(float), (n11 / np.maximum(nb, 1))


def iita_diff(M, Q):
    """Corrected IITA fit (Sargin & Uenlue 2009) of the quasi-order Q (Q[a,b] = 1: a is a prerequisite of b, i.e.
    solving b implies solving a; reflexive-transitive closure taken) with pairwise-complete counts. Smaller is better."""
    import scipy.sparse.csgraph as cg
    K = len(Q); R = cg.shortest_path((Q > 0).astype(float), unweighted=True) < np.inf
    np.fill_diagonal(R, True)
    O = ~np.isnan(M); X = np.nan_to_num(M)
    nob = O.T.astype(float) @ O; b = ((1 - X) * O).T @ X        # b[a,c]: a failed, c solved (counterexample to a <= c)
    with np.errstate(all='ignore'):
        pa = (X * O).sum(0) / np.maximum(O.sum(0), 1)
        off = ~np.eye(K, dtype=bool); inQ = R & off
        num = (b / np.maximum(pa[None, :] * nob, 1e-9))[inQ & (nob > 0)]
        gam = float(num.mean()) if num.size else 0.0
        t = np.where(inQ, gam * pa[None, :] * nob,
                     np.where(R.T & off, (pa[None, :] - pa[:, None] + gam * pa[:, None]) * nob, (1 - pa[:, None]) * pa[None, :] * nob))
        m = off & (nob > 0)
        return float(((b - t)[m] ** 2 / np.maximum(nob[m], 1)).mean())


def baseline_scores(log, graphs, M=200, seed=0):
    X = learner_kc_matrix(log); acc, _ = poks_scores(X); res = {}
    for g, G in graphs.items():
        Hs = C.rewirings(G, M, 7000 + seed)
        po = acc.ravel()[np.flatnonzero(G.ravel() > 0)].mean(); pn = np.array([acc.ravel()[h].mean() for h in Hs])
        K = len(G)
        def iq(idx):
            Q = np.zeros(K * K); Q[idx] = 1; return -iita_diff(X, Q.reshape(K, K))
        io = iq(np.flatnonzero(G.ravel() > 0)); inull = np.array([iq(h) for h in Hs[:100]])
        res[g] = dict(poks_share=float(po), poks_z=float((po - pn.mean()) / pn.std(ddof=1)), poks_p=C.mc_p(po, pn),
                      iita_fit=float(io), iita_z=float((io - inull.mean()) / inull.std(ddof=1)), iita_p=C.mc_p(io, inull),
                      iita_reversed_better=bool(iq(np.flatnonzero(G.T.ravel() > 0)) > io))
    return res


def cmd_baseline(name, frac=1.0, sub=0):
    if name.startswith('negctl:'):
        _, fam, base = name.split(':'); lg, G = make_negctl(fam, base, sub)
    else:
        tr, _, G, K = corpus(name, frac, sub); lg = C.Log(tr, K)
    r = baseline_scores(lg, G, seed=sub); r['learners'] = lg.N
    jdump(r, f'baseline_{name.replace(":", "-")}_f{int(round(frac * 100))}_s{sub}')


# ----------------------------------------------------------------------------------------------- n* for ASSISTments
def cmd_nstar(name, frac, sub, lamtag):
    """Plant the transition-built graph with forward strength lam (fitted 'match' coefficient of the real log, or 2x)
    on the real sequences of a random `frac` of the training learners; audit the dependence tier."""
    tr, _, G, K = corpus(name, frac, sub); lg = C.Log(tr, K); Gt = G['true'] if 'true' in G else G['transition']
    fpath = f'{OUT}/nstar_fit_{name}.json'
    if not os.path.exists(fpath):
        trf, _, _, _ = corpus(name, 1.0, 0); f = C.fit_dir(C.Log(trf, K), Gt)
        if name.startswith('sim_'): f['lf'] = max(f['lf'], 1.0)
        json.dump(dict(lf=f['lf'], lb=f['lb']), open(fpath, 'w'))
    lf = json.load(open(fpath))['lf']; lam = {'match': lf, 'double': 2 * lf, 'zero': 0.0}[lamtag]
    x = lg.practice(); fit = C.fit_additive(lg); u = lg.learner_index(); k = lg.kc.astype(np.int64)
    base = fit['theta'][u] + fit['beta'][k] + fit['gamma'] * x
    (ip, op), (ii, oi) = C.nbr_lists_multi(Gt)
    c = C._redraw_inout(lg.starts, lg.kc, K, base, float(lam), 0.0, ip, ii, op, oi, 8000 + sub)
    r = C.audit(lg.with_answers(c), {'planted': Gt}, M=500, D=100, sym=False, seed=sub)
    r['lam'] = lam; r['learners'] = lg.N
    jdump(r, f'nstar_{name}_{lamtag}_f{int(round(frac * 100))}_s{sub}')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'power': cmd_power(a[1], float(a[2]), int(a[3]))
    elif a[0] == 'control': cmd_control(a[1], float(a[2]), int(a[3]))
    elif a[0] == 'negctl': cmd_negctl(a[1], a[2], int(a[3]))
    elif a[0] == 'real': cmd_real(a[1])
    elif a[0] == 'sens': cmd_sens(a[1], a[2])
    elif a[0] == 'baseline': cmd_baseline(a[1], float(a[2]) if len(a) > 2 else 1.0, int(a[3]) if len(a) > 3 else 0)
    elif a[0] == 'nstar': cmd_nstar(a[1], float(a[2]), int(a[3]), a[4])


def cmd_sampler():
    """Old accept-only sampler (V3) against the symmetric chain (V4): z of every real graph and of the true graphs of
    the simulated worlds, and the mean edge overlap of a draw with G."""
    out = {}
    for name in ('dbe_kt22', 'junyi', 'a09', 'a09sb', 'a12', 'sim_dbe', 'sim_dbe_mix', 'sim_pfa_mix', 'sim_pfa_mix0'):
        tr, _, G, K = corpus(name); lg = C.Log(tr, K)
        if name.startswith('sim_'): G = {'true': G['true']}
        new = C.audit(lg, G, M=500, D=0, sym=False); old = C.audit(lg, G, M=500, D=0, sym=False, old_rewire=True)
        for g, A in G.items():
            E_ = set(np.flatnonzero(A.ravel() > 0))
            ov_new = np.mean([len(E_ & set(h)) / len(E_) for h in C.rewirings(A, 50)])
            ov_old = np.mean([len(E_ & set(h)) / len(E_) for h in C.rewirings(A, 50, old=True)])
            out[f'{name}:{g}'] = dict(z_new=new[g]['z_rew'], z_old=old[g]['z_rew'], p_new=new[g]['p_rew'], p_old=old[g]['p_rew'],
                                     sd_new=new[g]['S_null_sd'], sd_old=old[g]['S_null_sd'], overlap_new=ov_new, overlap_old=ov_old)
            print(name, g, out[f'{name}:{g}'], flush=True)
    jdump(out, 'sampler')


if __name__ == '__main__' and sys.argv[1] == 'sampler':
    cmd_sampler()
