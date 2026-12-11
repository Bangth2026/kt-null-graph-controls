"""GraphAudit 2 (release 24): core of the audit used in the ESWA revision (V4).

What changed against release 21/22 (r35_*.py, r36_online.py), in answer to the review of V3:
  * Algorithm 1 is compiled (numba) and has switches for the sensitivity analysis: definition of mastery
    ('majority' = attempted and successes >= failures, as before; 'two' = last two answers correct; 'bkt' = BKT
    posterior >= 0.95 with per-KC parameters fitted by grid search), the comparison group (all answers without mastery,
    as before, or only answers given after A was attempted and not mastered), the stratification grid and the minimum
    Mantel-Haenszel weight.
  * Degree-preserving rewiring: a symmetric Markov chain (a proposal that is not valid leaves the graph unchanged and
    counts as a step) with double-edge swaps and reversals of directed 3-cycles, on oriented graphs (no loops, no
    2-cycles). Every proposal and its inverse have the same probability, so the chain's stationary law is uniform on the
    class of oriented graphs with the in- and out-degrees of G that the moves reach from G (Roberts & Coolen 2012 show
    that counting only accepted swaps is biased). 20|E| proposals per draw.
  * Every test returns a Monte Carlo p-value (1 + #{null >= observed}) / (1 + D): D = 500 rewirings, D = 200 redrawn
    logs. No normal reference.
  * Orientation is tested against a SYMMETRIC-DEPENDENCE null: answers are redrawn sequentially from
        logit P(c) = theta_u + beta_k + gamma log(1 + n_uk) + lambda * share of k's neighbours in the undirected graph
                     that are mastered (state recomputed from the redrawn answers),
    with lambda fitted to the log. Linked KCs then depend on each other with the same strength in both directions, so
    the null contains dependence without orientation (the alternative explanation 'similar KCs'), plus everything the
    KC sequences produce.
  * Effect sizes: theta_hat = S(G) - mean S(H) and omega_hat in probability points, with grouped-jackknife intervals
    over learners (20 groups).
"""
import os, sys, json, hashlib, numpy as np, pandas as pd
from numba import njit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f'{ROOT}/results_r38'; os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------------------------------------- data
class Log:
    """Answers sorted by learner then time: kc (int32), c (int8), starts (learner boundaries), users (ids)."""
    def __init__(self, df, K):
        df = df.reset_index(drop=True)
        u = df.user.values
        brk = np.r_[True, u[1:] != u[:-1]]
        self.starts = np.r_[np.flatnonzero(brk), len(df)].astype(np.int64)
        self.users = u[brk]
        self.kc = df.kc.values.astype(np.int32); self.c = df.correct.values.astype(np.int8); self.K = int(K)
        self.N = len(self.users)

    def subset(self, mask_users):
        """Log restricted to the learners with mask_users True (boolean array over self.users)."""
        new = Log.__new__(Log); idx = np.flatnonzero(mask_users)
        lens = np.diff(self.starts)[idx]; new.starts = np.r_[0, np.cumsum(lens)].astype(np.int64)
        sel = np.concatenate([np.arange(self.starts[i], self.starts[i + 1]) for i in idx]) if len(idx) else np.zeros(0, int)
        new.kc = self.kc[sel]; new.c = self.c[sel]; new.users = self.users[idx]; new.K = self.K; new.N = len(idx)
        return new

    def with_answers(self, c):
        new = Log.__new__(Log); new.__dict__.update(self.__dict__); new.c = c.astype(np.int8); return new

    def practice(self):
        """log(1 + earlier attempts of the learner on the same KC) for every answer."""
        return _practice(self.starts, self.kc, self.K)

    def learner_index(self):
        return np.repeat(np.arange(self.N), np.diff(self.starts))


@njit(cache=True)
def _practice(starts, kc, K):
    x = np.zeros(len(kc))
    cnt = np.zeros(K, np.int64)
    for u in range(len(starts) - 1):
        for t in range(starts[u], starts[u + 1]):
            cnt[kc[t]] = 0
        for t in range(starts[u], starts[u + 1]):
            x[t] = np.log1p(cnt[kc[t]]); cnt[kc[t]] += 1
    return x


def split_of(u):
    h = int(hashlib.md5(str(u).encode()).hexdigest(), 16) % 100
    return 'train' if h < 70 else ('valid' if h < 80 else 'test')


# ----------------------------------------------------------------------------------------------- Algorithm 1
MODES = {'majority': 0, 'two': 1, 'bkt': 2}


@njit(cache=True)
def _counts(starts, kc, c, K, nb_acc, vol_edges, mode, bkt, thr, split, first):
    nv = len(vol_edges) + 1; S = nb_acc * nv
    n = np.zeros((S, K), np.float64); y = np.zeros((S, K), np.float64)
    n1 = np.zeros((S, K, K), np.float32); y1 = np.zeros((S, K, K), np.float32)
    na = np.zeros((S, K, K), np.float32) if split else np.zeros((1, 1, 1), np.float32)
    ya = np.zeros((S, K, K), np.float32) if split else np.zeros((1, 1, 1), np.float32)
    succ = np.zeros(K, np.int64); fail = np.zeros(K, np.int64); l1 = np.zeros(K, np.int64); l2 = np.zeros(K, np.int64)
    pl = np.zeros(K); m = np.zeros(K, np.bool_); att = np.zeros(K, np.bool_)
    for u in range(len(starts) - 1):
        for k in range(K):
            succ[k] = 0; fail[k] = 0; l1[k] = -1; l2[k] = -1; m[k] = False; att[k] = False; pl[k] = bkt[k, 0]
        ok = 0; tot = 0
        for t in range(starts[u], starts[u + 1]):
            k = kc[t]; ci = c[t]
            acc = (ok + 1.0) / (tot + 2.0)
            ia = int(acc * nb_acc)
            if ia > nb_acc - 1: ia = nb_acc - 1
            iv = 0
            while iv < len(vol_edges) and tot >= vol_edges[iv]: iv += 1
            s = ia * nv + iv
            cnt = not (first and att[k])
            if cnt:
                n[s, k] += 1; y[s, k] += ci
            for a in range(K):
                if cnt and a != k:
                    if m[a]:
                        n1[s, a, k] += 1; y1[s, a, k] += ci
                    if split and att[a]:
                        na[s, a, k] += 1; ya[s, a, k] += ci
            # update the state of k
            if ci == 1: succ[k] += 1
            else: fail[k] += 1
            att[k] = True; l2[k] = l1[k]; l1[k] = ci
            if mode == 0:
                m[k] = succ[k] >= fail[k]
            elif mode == 1:
                m[k] = (l1[k] == 1) and (l2[k] == 1)
            else:
                pL = pl[k]; sl = bkt[k, 2]; gu = bkt[k, 3]; tr = bkt[k, 1]
                if ci == 1: post = pL * (1 - sl) / (pL * (1 - sl) + (1 - pL) * gu)
                else: post = pL * sl / (pL * sl + (1 - pL) * (1 - gu))
                pl[k] = post + (1 - post) * tr
                m[k] = pl[k] >= thr
            ok += ci; tot += 1
    return n, y, n1, y1, na, ya


def edge_stats(log, nb_acc=10, vol_edges=(3, 10, 30), mode='majority', split=False, bkt=None, thr=0.95, first=False):
    """T (K x K, nan where undefined) and W (sum of MH weights). split=True compares answers with A mastered against
    answers with A attempted but not mastered (never-attempted A excluded)."""
    K = log.K
    if bkt is None: bkt = np.tile(np.array([0.3, 0.1, 0.1, 0.2]), (K, 1))
    n, y, n1, y1, na, ya = _counts(log.starts, log.kc, log.c, K, int(nb_acc), np.asarray(vol_edges, np.int64),
                                   MODES[mode], np.asarray(bkt, float), float(thr), bool(split), bool(first))
    return _tw(n, y, n1, y1, na, ya, split)


@njit(cache=True)
def _tw(n, y, n1, y1, na, ya, split):
    S, K = n.shape
    T = np.full((K, K), np.nan); W = np.zeros((K, K))
    for a in range(K):
        for b in range(K):
            if a == b: continue
            sw = 0.0; swd = 0.0
            for s in range(S):
                m1 = n1[s, a, b]; q1 = y1[s, a, b]
                if split:
                    m0 = na[s, a, b] - m1; q0 = ya[s, a, b] - q1
                else:
                    m0 = n[s, b] - m1; q0 = y[s, b] - q1
                if m1 > 0 and m0 > 0:
                    w = m1 * m0 / (m1 + m0)
                    sw += w; swd += w * (q1 / m1 - q0 / m0)
            W[a, b] = sw
            if sw > 0: T[a, b] = swd / sw
    return T, W


def fit_bkt(log, grid=None):
    """Per-KC BKT parameters (pL0, pT, slip, guess) by grid search on the log's answers (likelihood of the forward pass)."""
    if grid is None:
        L0 = np.array([0.1, 0.3, 0.5, 0.7]); TT = np.array([0.02, 0.05, 0.1, 0.2, 0.35]); SS = np.array([0.05, 0.1, 0.2, 0.3]); GG = np.array([0.1, 0.2, 0.3, 0.4])
        grid = np.array([(a, b, c, d) for a in L0 for b in TT for c in SS for d in GG])
    return _fit_bkt(log.starts, log.kc, log.c, log.K, grid)


@njit(cache=True)
def _fit_bkt(starts, kc, c, K, grid):
    G = len(grid); ll = np.zeros((K, G)); pl = np.zeros((K, G))
    for u in range(len(starts) - 1):
        for k in range(K):
            for g in range(G): pl[k, g] = -1.0
        for t in range(starts[u], starts[u + 1]):
            k = kc[t]; ci = c[t]
            for g in range(G):
                if pl[k, g] < 0: pl[k, g] = grid[g, 0]
                pL = pl[k, g]; tr = grid[g, 1]; sl = grid[g, 2]; gu = grid[g, 3]
                pc = pL * (1 - sl) + (1 - pL) * gu
                if ci == 1:
                    ll[k, g] += np.log(pc); post = pL * (1 - sl) / pc
                else:
                    ll[k, g] += np.log(1 - pc); post = pL * sl / (1 - pc)
                pl[k, g] = post + (1 - post) * tr
    out = np.zeros((K, 4))
    for k in range(K):
        out[k] = grid[np.argmax(ll[k])]
    return out


# ----------------------------------------------------------------------------------------------- rewiring
@njit(cache=True)
def _rewire(src0, dst0, K, seed, steps, p_tri):
    np.random.seed(seed)
    E = len(src0); src = src0.copy(); dst = dst0.copy()
    A = np.zeros((K, K), np.bool_)
    for i in range(E): A[src[i], dst[i]] = True
    for _ in range(steps):
        if np.random.random() < p_tri:
            i = np.random.randint(E); a = src[i]; b = dst[i]; cc = np.random.randint(K)
            if cc == a or cc == b: continue
            if A[b, cc] and A[cc, a]:
                # reverse the 3-cycle a->b->c->a into a->c->b->a
                A[a, b] = False; A[b, cc] = False; A[cc, a] = False
                A[a, cc] = True; A[cc, b] = True; A[b, a] = True
                for j in range(E):
                    if src[j] == a and dst[j] == b: src[j] = b; dst[j] = a
                    elif src[j] == b and dst[j] == cc: src[j] = cc; dst[j] = b
                    elif src[j] == cc and dst[j] == a: src[j] = a; dst[j] = cc
        else:
            i = np.random.randint(E); j = np.random.randint(E)
            if i == j: continue
            a = src[i]; b = dst[i]; cc = src[j]; d = dst[j]
            if a == d or cc == b or a == cc or b == d: continue
            if A[a, d] or A[cc, b] or A[d, a] or A[b, cc]: continue
            A[a, b] = False; A[cc, d] = False; A[a, d] = True; A[cc, b] = True
            dst[i] = d; dst[j] = b
    return A


def rewire(G, seed, per_edge=20, p_tri=0.1):
    """Degree-preserving random oriented graph from G (symmetric chain, see module docstring)."""
    s, d = np.nonzero(G > 0)
    if len(s) < 2: return (G > 0).copy()
    return _rewire(s.astype(np.int64), d.astype(np.int64), G.shape[0], int(seed), int(per_edge * len(s)), float(p_tri))


def rewire_old(G, seed):
    from r5_controls import rewire as r
    return r(G, seed)[0] > 0


def rewirings(G, M=500, seed=7000, old=False, exact=False):
    """M rewirings of G as arrays of flat edge indices (row * K + col).
    exact=True (release 28): parallel construction of Besag & Clifford (1989). The chain is reversible, so running it
    from G to a hidden state H* and then M times from H* makes G, H_1..H_M exchangeable under the null and the rank
    p-value exact. Default False reproduces every audit of releases 24-27."""
    if exact and not old:
        Hs = rewire(G, seed - 1)
        return [np.flatnonzero(rewire(Hs, seed + r).ravel()) for r in range(M)]
    return [np.flatnonzero((rewire_old(G, seed + r) if old else rewire(G, seed + r)).ravel()) for r in range(M)]


# ----------------------------------------------------------------------------------------------- statistics
def residualize(T):
    off = ~np.eye(len(T), dtype=bool) & ~np.isnan(T); Tm = np.where(off, T, np.nan)
    with np.errstate(all='ignore'):
        return Tm - np.nanmean(Tm, 1, keepdims=True) - np.nanmean(Tm, 0, keepdims=True) + np.nanmean(Tm)


def graph_scores(G, T, W, Hs, min_w=5.0, resid=True):
    """S(G), S(H_i) over the testable edges (W >= min_w)."""
    Rz = residualize(T) if resid else np.where(np.eye(len(T), dtype=bool), np.nan, T)
    Rz = np.where(W >= min_w, Rz, np.nan).ravel()
    g = Rz[np.flatnonzero((G > 0).ravel())]; g = g[~np.isnan(g)]
    obs = float(g.mean()) if len(g) else np.nan
    nv = np.empty(len(Hs))
    for i, H in enumerate(Hs):
        v = Rz[H]; v = v[~np.isnan(v)]; nv[i] = v.mean() if len(v) else np.nan
    return obs, nv, int(len(g))


def dir_stat(G, T, W, min_w=5.0):
    a, b = np.nonzero(G > 0)
    ok = (W[a, b] >= min_w) & (W[b, a] >= min_w) & ~np.isnan(T[a, b]) & ~np.isnan(T[b, a])
    d = (T[a, b] - T[b, a])[ok]
    return (float(d.mean()) if ok.sum() >= 3 else np.nan), int(ok.sum()), d


def mc_p(obs, null):
    null = np.asarray(null, float); null = null[~np.isnan(null)]
    return float((1 + (null >= obs).sum()) / (1 + len(null)))


# ----------------------------------------------------------------------------------------------- nulls
def fit_additive(log, x=None, f=None, iters=40, lam=1.0):
    """logit P = theta_u + beta_k + gamma x (+ lambda f). Alternating Newton steps with a unit ridge on theta, beta."""
    u = log.learner_index(); k = log.kc.astype(np.int64); y = log.c.astype(float); nu, nk = log.N, log.K
    if x is None: x = log.practice()
    th = np.zeros(nu); be = np.zeros(nk); ga = 0.0; la = 0.0
    eta = lambda: th[u] + be[k] + ga * x + (la * f if f is not None else 0.0)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-eta())); th += (np.bincount(u, y - p, nu) - lam * th) / (np.bincount(u, p * (1 - p), nu) + lam)
        p = 1 / (1 + np.exp(-eta())); be += (np.bincount(k, y - p, nk) - lam * be) / (np.bincount(k, p * (1 - p), nk) + lam)
        p = 1 / (1 + np.exp(-eta())); ga += float(((y - p) * x).sum() / ((p * (1 - p) * x * x).sum() + 1e-9))
        if f is not None:
            p = 1 / (1 + np.exp(-eta())); la += float(((y - p) * f).sum() / ((p * (1 - p) * f * f).sum() + 1e-9))
    return dict(p=1 / (1 + np.exp(-eta())), theta=th, beta=be, gamma=ga, lam=la)


@njit(cache=True)
def _nbr_share(starts, kc, c, K, nbr_ptr, nbr_idx):
    """Share of k's undirected neighbours mastered (majority rule) before each answer."""
    f = np.zeros(len(kc)); succ = np.zeros(K, np.int64); fail = np.zeros(K, np.int64)
    for u in range(len(starts) - 1):
        for k in range(K): succ[k] = 0; fail[k] = 0
        for t in range(starts[u], starts[u + 1]):
            k = kc[t]; d = nbr_ptr[k + 1] - nbr_ptr[k]
            if d > 0:
                s = 0
                for j in range(nbr_ptr[k], nbr_ptr[k + 1]):
                    a = nbr_idx[j]
                    if succ[a] + fail[a] > 0 and succ[a] >= fail[a]: s += 1
                f[t] = s / d
            if c[t] == 1: succ[k] += 1
            else: fail[k] += 1
    return f


@njit(cache=True)
def _redraw_sym(starts, kc, K, base, lam, nbr_ptr, nbr_idx, seed):
    """Sequential redraw from logit = base + lam * (share of undirected neighbours mastered, on redrawn answers)."""
    np.random.seed(seed)
    out = np.zeros(len(kc), np.int8); succ = np.zeros(K, np.int64); fail = np.zeros(K, np.int64)
    for u in range(len(starts) - 1):
        for k in range(K): succ[k] = 0; fail[k] = 0
        for t in range(starts[u], starts[u + 1]):
            k = kc[t]; d = nbr_ptr[k + 1] - nbr_ptr[k]; f = 0.0
            if d > 0:
                s = 0
                for j in range(nbr_ptr[k], nbr_ptr[k + 1]):
                    a = nbr_idx[j]
                    if succ[a] + fail[a] > 0 and succ[a] >= fail[a]: s += 1
                f = s / d
            p = 1.0 / (1.0 + np.exp(-(base[t] + lam * f)))
            ci = 1 if np.random.random() < p else 0
            out[t] = ci
            if ci == 1: succ[k] += 1
            else: fail[k] += 1
    return out


def nbr_lists(G):
    U = (G > 0) | (G > 0).T; np.fill_diagonal(U, False); K = len(U)
    ptr = np.r_[0, np.cumsum(U.sum(1))].astype(np.int64); idx = np.concatenate([np.flatnonzero(U[k]) for k in range(K)]).astype(np.int64) if U.any() else np.zeros(0, np.int64)
    return ptr, idx


def sym_null_model(log, G, x=None):
    ptr, idx = nbr_lists(G); f = _nbr_share(log.starts, log.kc, log.c, log.K, ptr, idx)
    fit = fit_additive(log, x=x, f=f)
    u = log.learner_index(); k = log.kc.astype(np.int64); x = log.practice() if x is None else x
    base = fit['theta'][u] + fit['beta'][k] + fit['gamma'] * x
    return dict(base=base, lam=fit['lam'], ptr=ptr, idx=idx)


def redraw_sym(log, model, seed):
    return log.with_answers(_redraw_sym(log.starts, log.kc, log.K, model['base'], model['lam'], model['ptr'], model['idx'], int(seed)))


# ----------------------------------------------------------------------------------------------- the audit
def audit(log, graphs, M=500, D=200, Dsym=200, seed=0, stats_kw=None, min_w=5.0, sym=True, old_rewire=False, keep_null=False):
    """Three observational tests per graph on one log. Returns per graph: z and Monte Carlo p against M rewirings,
    theta_hat; p_seq and Z_seq against D logs redrawn from Eq. (3); orientation omega_hat, p_omega against D logs
    redrawn from Eq. (3) (independence) and, if sym, p_sym against Dsym logs redrawn from the symmetric-dependence
    model fitted for that graph."""
    kw = stats_kw or {}
    T, W = edge_stats(log, **kw)
    Hs = {g: rewirings(G, M, 7000 + seed, old_rewire) for g, G in graphs.items()}
    res = {}
    for g, G in graphs.items():
        obs, nv, nt = graph_scores(G, T, W, Hs[g], min_w)
        om, npairs, _ = dir_stat(G, T, W, min_w)
        res[g] = dict(edges=int((G > 0).sum()), testable=nt, S=obs, S_null_mean=float(np.nanmean(nv)), S_null_sd=float(np.nanstd(nv, ddof=1)),
                      theta=float(obs - np.nanmean(nv)), z_rew=float((obs - np.nanmean(nv)) / np.nanstd(nv, ddof=1)), p_rew=mc_p(obs, nv),
                      omega=om, dir_pairs=npairs)
    if D:
        fit = fit_additive(log); rng = np.random.default_rng(500 + seed)
        dn = {g: [] for g in graphs}; on = {g: [] for g in graphs}
        for _ in range(D):
            l2 = log.with_answers((rng.random(len(fit['p'])) < fit['p']).astype(np.int8)); T2, W2 = edge_stats(l2, **kw)
            for g, G in graphs.items():
                o2, n2, _ = graph_scores(G, T2, W2, Hs[g][:200], min_w)
                dn[g].append(o2 - np.nanmean(n2)); on[g].append(dir_stat(G, T2, W2, min_w)[0])
        for g in graphs:
            r = res[g]; a = np.array(dn[g]); b = np.array(on[g], float)
            r.update(gamma=fit['gamma'], theta_seq_null_mean=float(a.mean()), z_seq=float((r['theta'] - a.mean()) / a.std(ddof=1)),
                     p_seq=mc_p(r['theta'], a), z_rew_redrawn=float(a.mean() / r['S_null_sd']),
                     omega_ind_null_mean=float(np.nanmean(b)), z_omega_ind=float((r['omega'] - np.nanmean(b)) / np.nanstd(b, ddof=1)) if r['dir_pairs'] >= 3 else None,
                     p_omega_ind=mc_p(r['omega'], b) if r['dir_pairs'] >= 3 else None)
            if keep_null: r['null_theta'] = a.tolist(); r['null_omega_ind'] = b.tolist()
    if sym and Dsym:
        x = log.practice()
        for g, G in graphs.items():
            r = res[g]
            if r['dir_pairs'] < 3: r.update(p_sym=None, z_omega_sym=None, lam=None); continue
            mod = sym_null_model(log, G, x); b = []
            for j in range(Dsym):
                l2 = redraw_sym(log, mod, 9000 + 1000 * seed + j); T2, W2 = edge_stats(l2, **kw); b.append(dir_stat(G, T2, W2, min_w)[0])
            b = np.array(b, float)
            r.update(lam=mod['lam'], omega_sym_null_mean=float(np.nanmean(b)), z_omega_sym=float((r['omega'] - np.nanmean(b)) / np.nanstd(b, ddof=1)),
                     p_sym=mc_p(r['omega'], b))
            if keep_null: r['null_omega_sym'] = b.tolist()
    return res


def jackknife(log, graphs, Hs=None, groups=20, stats_kw=None, min_w=5.0, M=200, seed=0):
    """Grouped jackknife (learners hashed into `groups` groups) for theta_hat and omega_hat: estimate, SE, 95% interval."""
    kw = stats_kw or {}
    if Hs is None: Hs = {g: rewirings(G, M, 7000 + seed) for g, G in graphs.items()}
    gid = np.array([int(hashlib.md5(('jk' + str(u)).encode()).hexdigest(), 16) % groups for u in log.users])
    def est(lg):
        T, W = edge_stats(lg, **kw); out = {}
        for g, G in graphs.items():
            o, nv, _ = graph_scores(G, T, W, Hs[g], min_w); out[g] = (o - np.nanmean(nv), dir_stat(G, T, W, min_w)[0])
        return out
    full = est(log); reps = [est(log.subset(gid != j)) for j in range(groups)]
    res = {}
    for g in graphs:
        for i, nm in enumerate(('theta', 'omega')):
            v = np.array([r[g][i] for r in reps], float); m = v.mean()
            se = float(np.sqrt((groups - 1) / groups * ((v - m) ** 2).sum()))
            res.setdefault(g, {})[nm] = dict(est=float(full[g][i]), se=se, ci=[float(full[g][i] - 1.96 * se), float(full[g][i] + 1.96 * se)])
    return res


def clopper_pearson(k, n, a=0.05):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1)); hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return [lo, hi]


def tiers(r, alpha=0.05):
    """Pass flags of one audit result (one graph, one log)."""
    dep = (r['p_rew'] <= alpha) and (r.get('p_seq') is not None and r['p_seq'] <= alpha)
    ori = r.get('p_sym') is not None and r['p_sym'] <= alpha
    return dict(rew=r['p_rew'] <= alpha, dep=bool(dep), orient=bool(ori), both=bool(dep and ori))


def verdict(disc, conf, n_train, n_star, causal_ci=None, alpha=0.05):
    """Algorithm 6 (V4). disc/conf: audit results of one graph on the training (discovery) and held-out (confirmation)
    learners. DEPLOY needs dependence (rewired and sequence null) and orientation (symmetric null) on both, and a positive
    causal interval when randomised data exist."""
    d, c = tiers(disc, alpha), (tiers(conf, alpha) if conf is not None else None)
    dep_sup = d['dep'] and c is not None and c['dep']
    ori = d['orient'] and c is not None and c['orient']
    if dep_sup and ori and (causal_ci is None or causal_ci[0] > 0):
        return 'DEPLOY', ('interventional' if causal_ci is not None else 'observational')
    if dep_sup and ori: return 'TEST-ONLINE', 'causal null'
    if dep_sup: return 'TEST-ONLINE', 'undirected'
    if d['dep']: return 'TEST-ONLINE', 'not confirmed'
    if d['rew']: return 'TEST-ONLINE', 'sequences'
    if n_train >= n_star: return 'DO-NOT-DEPLOY', ''
    return 'COLLECT-DATA', ''


# ----------------------------------------------------------------------------------------------- orientation (V4)
@njit(cache=True)
def _inout_share(starts, kc, c, K, in_ptr, in_idx, out_ptr, out_idx):
    """Before each answer on k: share of k's in-neighbours (sources of edges into k) and of its out-neighbours mastered
    (majority rule)."""
    fi = np.zeros(len(kc)); fo = np.zeros(len(kc)); succ = np.zeros(K, np.int64); fail = np.zeros(K, np.int64)
    for u in range(len(starts) - 1):
        for k in range(K): succ[k] = 0; fail[k] = 0
        for t in range(starts[u], starts[u + 1]):
            k = kc[t]
            d = in_ptr[k + 1] - in_ptr[k]
            if d > 0:
                s = 0
                for j in range(in_ptr[k], in_ptr[k + 1]):
                    a = in_idx[j]
                    if succ[a] + fail[a] > 0 and succ[a] >= fail[a]: s += 1
                fi[t] = s / d
            d = out_ptr[k + 1] - out_ptr[k]
            if d > 0:
                s = 0
                for j in range(out_ptr[k], out_ptr[k + 1]):
                    a = out_idx[j]
                    if succ[a] + fail[a] > 0 and succ[a] >= fail[a]: s += 1
                fo[t] = s / d
            if c[t] == 1: succ[k] += 1
            else: fail[k] += 1
    return fi, fo


def csr(G):
    K = len(G); B = G > 0
    ptr = np.r_[0, np.cumsum(B.sum(1))].astype(np.int64)
    idx = np.concatenate([np.flatnonzero(B[k]) for k in range(K)]).astype(np.int64) if B.any() else np.zeros(0, np.int64)
    return ptr, idx


def fit_dir(log, G, x=None, iters=30, lam=1.0, warm=None):
    """logit P = theta_u + beta_k + gamma x + lf * (share of in-neighbours mastered) + lb * (share of out-neighbours
    mastered). Returns lf, lb and the fitted pieces."""
    ip, ii = csr(G.T); op, oi = csr(G)
    fi, fo = _inout_share(log.starts, log.kc, log.c, log.K, ip, ii, op, oi)
    u = log.learner_index(); k = log.kc.astype(np.int64); y = log.c.astype(float); nu, nk = log.N, log.K
    if x is None: x = log.practice()
    th, be, ga, lf, lb = (np.zeros(nu), np.zeros(nk), 0.0, 0.0, 0.0) if warm is None else (warm['theta'].copy(), warm['beta'].copy(), warm['gamma'], warm['lf'], warm['lb'])
    for _ in range(iters):
        eta = th[u] + be[k] + ga * x + lf * fi + lb * fo; p = 1 / (1 + np.exp(-eta))
        th += (np.bincount(u, y - p, nu) - lam * th) / (np.bincount(u, p * (1 - p), nu) + lam)
        eta = th[u] + be[k] + ga * x + lf * fi + lb * fo; p = 1 / (1 + np.exp(-eta))
        be += (np.bincount(k, y - p, nk) - lam * be) / (np.bincount(k, p * (1 - p), nk) + lam)
        eta = th[u] + be[k] + ga * x + lf * fi + lb * fo; p = 1 / (1 + np.exp(-eta)); w = p * (1 - p)
        X = np.stack([x, fi, fo], 1); g = X.T @ (y - p); H = (X * w[:, None]).T @ X + 1e-6 * np.eye(3)
        step = np.linalg.solve(H, g); ga += step[0]; lf += step[1]; lb += step[2]
    return dict(theta=th, beta=be, gamma=ga, lf=lf, lb=lb, fi=fi, fo=fo)


def orient_test(log, G, D=200, seed=0, iters=30, refit_iters=6):
    """Orientation tier (V4): kappa = lf - lb from the joint model above. Null: symmetric dependence of the same total
    strength (lf = lb = (lf + lb)/2, all other parameters as fitted), answers redrawn sequentially on the real KC
    sequences and the model refitted on each redraw. Returns kappa, the null mean, z and the Monte Carlo p."""
    x = log.practice(); fit = fit_dir(log, G, x, iters)
    kap = fit['lf'] - fit['lb']; ls = 0.5 * (fit['lf'] + fit['lb'])
    u = log.learner_index(); k = log.kc.astype(np.int64)
    base = fit['theta'][u] + fit['beta'][k] + fit['gamma'] * x
    ptr, idx = nbr_lists_multi(G)
    null = []
    for j in range(D):
        c2 = _redraw_inout(log.starts, log.kc, log.K, base, ls, ls, ptr[0], idx[0], ptr[1], idx[1], 9000 + 1000 * seed + j)
        f2 = fit_dir(log.with_answers(c2), G, x, refit_iters, warm=fit)
        null.append(f2['lf'] - f2['lb'])
    null = np.array(null)
    return dict(kappa=float(kap), lf=float(fit['lf']), lb=float(fit['lb']), kappa_null_mean=float(null.mean()), kappa_null_sd=float(null.std(ddof=1)),
                z_kappa=float((kap - null.mean()) / null.std(ddof=1)), p_kappa=mc_p(kap, null))


def nbr_lists_multi(G):
    ip, ii = csr(G.T); op, oi = csr(G); return (ip, op), (ii, oi)


@njit(cache=True)
def _redraw_inout(starts, kc, K, base, lf, lb, in_ptr, in_idx, out_ptr, out_idx, seed):
    np.random.seed(seed)
    out = np.zeros(len(kc), np.int8); succ = np.zeros(K, np.int64); fail = np.zeros(K, np.int64)
    for u in range(len(starts) - 1):
        for k in range(K): succ[k] = 0; fail[k] = 0
        for t in range(starts[u], starts[u + 1]):
            k = kc[t]; fi = 0.0; fo = 0.0
            d = in_ptr[k + 1] - in_ptr[k]
            if d > 0:
                s = 0
                for j in range(in_ptr[k], in_ptr[k + 1]):
                    a = in_idx[j]
                    if succ[a] + fail[a] > 0 and succ[a] >= fail[a]: s += 1
                fi = s / d
            d = out_ptr[k + 1] - out_ptr[k]
            if d > 0:
                s = 0
                for j in range(out_ptr[k], out_ptr[k + 1]):
                    a = out_idx[j]
                    if succ[a] + fail[a] > 0 and succ[a] >= fail[a]: s += 1
                fo = s / d
            p = 1.0 / (1.0 + np.exp(-(base[t] + lf * fi + lb * fo)))
            ci = 1 if np.random.random() < p else 0
            out[t] = ci
            if ci == 1: succ[k] += 1
            else: fail[k] += 1
    return out


@njit(cache=True)
def _fit_dir_nb(u, k, x, fi, fo, y, nu, nk, th, be, prm, sweeps, lam):
    """Compiled version of fit_dir's alternating Newton sweeps (theta_u, beta_k, then (gamma, lf, lb) jointly)."""
    N = len(y)
    g1 = np.zeros(nu); h1 = np.zeros(nu); g2 = np.zeros(nk); h2 = np.zeros(nk)
    for _ in range(sweeps):
        for i in range(nu): g1[i] = 0.0; h1[i] = 0.0
        for t in range(N):
            e = th[u[t]] + be[k[t]] + prm[0] * x[t] + prm[1] * fi[t] + prm[2] * fo[t]; p = 1.0 / (1.0 + np.exp(-e))
            g1[u[t]] += y[t] - p; h1[u[t]] += p * (1 - p)
        for i in range(nu): th[i] += (g1[i] - lam * th[i]) / (h1[i] + lam)
        for i in range(nk): g2[i] = 0.0; h2[i] = 0.0
        for t in range(N):
            e = th[u[t]] + be[k[t]] + prm[0] * x[t] + prm[1] * fi[t] + prm[2] * fo[t]; p = 1.0 / (1.0 + np.exp(-e))
            g2[k[t]] += y[t] - p; h2[k[t]] += p * (1 - p)
        for i in range(nk): be[i] += (g2[i] - lam * be[i]) / (h2[i] + lam)
        G = np.zeros(3); H = np.zeros((3, 3))
        for t in range(N):
            e = th[u[t]] + be[k[t]] + prm[0] * x[t] + prm[1] * fi[t] + prm[2] * fo[t]; p = 1.0 / (1.0 + np.exp(-e)); w = p * (1 - p)
            v0 = x[t]; v1 = fi[t]; v2 = fo[t]; r = y[t] - p
            G[0] += v0 * r; G[1] += v1 * r; G[2] += v2 * r
            H[0, 0] += w * v0 * v0; H[0, 1] += w * v0 * v1; H[0, 2] += w * v0 * v2
            H[1, 1] += w * v1 * v1; H[1, 2] += w * v1 * v2; H[2, 2] += w * v2 * v2
        H[1, 0] = H[0, 1]; H[2, 0] = H[0, 2]; H[2, 1] = H[1, 2]
        for i in range(3): H[i, i] += 1e-6
        prm += np.linalg.solve(H, G)
    return th, be, prm


def fit_dir(log, G, x=None, iters=30, lam=1.0, warm=None):
    """Eq. (4): logit P = theta_u + beta_k + gamma x + lf * s_in + lb * s_out (compiled sweeps)."""
    ip, ii = csr(G.T); op, oi = csr(G)
    fi, fo = _inout_share(log.starts, log.kc, log.c, log.K, ip, ii, op, oi)
    u = log.learner_index().astype(np.int64); k = log.kc.astype(np.int64); y = log.c.astype(float)
    if x is None: x = log.practice()
    if warm is None: th, be, prm = np.zeros(log.N), np.zeros(log.K), np.zeros(3)
    else: th, be, prm = warm['theta'].copy(), warm['beta'].copy(), np.array([warm['gamma'], warm['lf'], warm['lb']])
    th, be, prm = _fit_dir_nb(u, k, x, fi, fo, y, log.N, log.K, th, be, prm, int(iters), float(lam))
    return dict(theta=th, beta=be, gamma=float(prm[0]), lf=float(prm[1]), lb=float(prm[2]), fi=fi, fo=fo)
