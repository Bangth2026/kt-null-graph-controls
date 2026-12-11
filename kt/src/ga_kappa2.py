"""Release 28 (ESWA V9): progress-adjusted orientation test kappa_p.

Diagnosis (r42_diag.py). In Eq. (4) the shares s_in and s_out of mastered neighbours also track how far the learner
has progressed through the curriculum. When the edges of a graph run along or against the practice order, the share
of mastered neighbours rises or falls with progress, and progress predicts correctness beyond theta_u, beta_k and the
practice count x. The symmetric-dependence null keeps lf = lb but does not remove this confound, so kappa can reject
for edges that carry no prerequisite effect at all (randomly added edges in sim-PFA-mix: p_kappa = 0.02 on 25 edges
with no effect).

kappa_p adds one graph-free covariate to Eq. (4) and to every redraw of the null:
    z = share of the K concepts the learner has mastered (majority rule) before the answer,
so that logit P = theta_u + beta_k + gamma x + delta z + lf s_in + lb s_out. The null keeps delta and redraws z
sequentially with the answers, exactly as it does for s_in and s_out.
"""
import numpy as np
from numba import njit
import ga_core as C


@njit(cache=True)
def _shares(starts, kc, c, K, in_ptr, in_idx, out_ptr, out_idx, cnt):
    fi = np.zeros(len(kc)); fo = np.zeros(len(kc)); z = np.zeros(len(kc))
    succ = np.zeros(K, np.int64); fail = np.zeros(K, np.int64)
    for u in range(len(starts) - 1):
        for k in range(K): succ[k] = 0; fail[k] = 0
        nm = 0
        for t in range(starts[u], starts[u + 1]):
            k = kc[t]
            d = in_ptr[k + 1] - in_ptr[k]
            if d > 0:
                s = 0
                for j in range(in_ptr[k], in_ptr[k + 1]):
                    a = in_idx[j]
                    if succ[a] + fail[a] > 0 and succ[a] >= fail[a]: s += 1
                fi[t] = s if cnt else s / d
            d = out_ptr[k + 1] - out_ptr[k]
            if d > 0:
                s = 0
                for j in range(out_ptr[k], out_ptr[k + 1]):
                    a = out_idx[j]
                    if succ[a] + fail[a] > 0 and succ[a] >= fail[a]: s += 1
                fo[t] = s if cnt else s / d
            z[t] = nm / K
            was = succ[k] + fail[k] > 0 and succ[k] >= fail[k]
            if c[t] == 1: succ[k] += 1
            else: fail[k] += 1
            now = succ[k] >= fail[k]
            if now and not was: nm += 1
            elif was and not now: nm -= 1
    return fi, fo, z


@njit(cache=True)
def _fit_nb(u, k, X, y, nu, nk, th, be, prm, sweeps, lam):
    N = len(y); P = X.shape[1]
    g1 = np.zeros(nu); h1 = np.zeros(nu); g2 = np.zeros(nk); h2 = np.zeros(nk)
    for _ in range(sweeps):
        for i in range(nu): g1[i] = 0.0; h1[i] = 0.0
        for t in range(N):
            e = th[u[t]] + be[k[t]]
            for q in range(P): e += prm[q] * X[t, q]
            p = 1.0 / (1.0 + np.exp(-e)); g1[u[t]] += y[t] - p; h1[u[t]] += p * (1 - p)
        for i in range(nu): th[i] += (g1[i] - lam * th[i]) / (h1[i] + lam)
        for i in range(nk): g2[i] = 0.0; h2[i] = 0.0
        for t in range(N):
            e = th[u[t]] + be[k[t]]
            for q in range(P): e += prm[q] * X[t, q]
            p = 1.0 / (1.0 + np.exp(-e)); g2[k[t]] += y[t] - p; h2[k[t]] += p * (1 - p)
        for i in range(nk): be[i] += (g2[i] - lam * be[i]) / (h2[i] + lam)
        G = np.zeros(P); H = np.zeros((P, P))
        for t in range(N):
            e = th[u[t]] + be[k[t]]
            for q in range(P): e += prm[q] * X[t, q]
            p = 1.0 / (1.0 + np.exp(-e)); w = p * (1 - p); r = y[t] - p
            for a in range(P):
                G[a] += X[t, a] * r
                for b in range(P): H[a, b] += w * X[t, a] * X[t, b]
        for i in range(P): H[i, i] += 1e-6
        prm += np.linalg.solve(H, G)
    return th, be, prm


@njit(cache=True)
def _redraw(starts, kc, K, base, delta, lf, lb, in_ptr, in_idx, out_ptr, out_idx, seed, cnt):
    np.random.seed(seed)
    out = np.zeros(len(kc), np.int8); succ = np.zeros(K, np.int64); fail = np.zeros(K, np.int64)
    for u in range(len(starts) - 1):
        for k in range(K): succ[k] = 0; fail[k] = 0
        nm = 0
        for t in range(starts[u], starts[u + 1]):
            k = kc[t]; fi = 0.0; fo = 0.0
            d = in_ptr[k + 1] - in_ptr[k]
            if d > 0:
                s = 0
                for j in range(in_ptr[k], in_ptr[k + 1]):
                    a = in_idx[j]
                    if succ[a] + fail[a] > 0 and succ[a] >= fail[a]: s += 1
                fi = s if cnt else s / d
            d = out_ptr[k + 1] - out_ptr[k]
            if d > 0:
                s = 0
                for j in range(out_ptr[k], out_ptr[k + 1]):
                    a = out_idx[j]
                    if succ[a] + fail[a] > 0 and succ[a] >= fail[a]: s += 1
                fo = s if cnt else s / d
            p = 1.0 / (1.0 + np.exp(-(base[t] + delta * nm / K + lf * fi + lb * fo)))
            ci = 1 if np.random.random() < p else 0
            out[t] = ci
            was = succ[k] + fail[k] > 0 and succ[k] >= fail[k]
            if ci == 1: succ[k] += 1
            else: fail[k] += 1
            now = succ[k] >= fail[k]
            if now and not was: nm += 1
            elif was and not now: nm -= 1
    return out


def fit(log, G, x=None, iters=30, lam=1.0, warm=None, progress=True, cnt=False):
    ip, ii = C.csr(G.T); op, oi = C.csr(G)
    fi, fo, z = _shares(log.starts, log.kc, log.c, log.K, ip, ii, op, oi, cnt)
    if x is None: x = log.practice()
    X = np.stack([x, z, fi, fo], 1) if progress else np.stack([x, fi, fo], 1)
    u = log.learner_index().astype(np.int64); k = log.kc.astype(np.int64); y = log.c.astype(float)
    if warm is None: th, be, prm = np.zeros(log.N), np.zeros(log.K), np.zeros(X.shape[1])
    else: th, be, prm = warm['theta'].copy(), warm['beta'].copy(), warm['prm'].copy()
    th, be, prm = _fit_nb(u, k, np.ascontiguousarray(X), y, log.N, log.K, th, be, prm, int(iters), float(lam))
    out = dict(theta=th, beta=be, prm=prm, gamma=float(prm[0]), lf=float(prm[-2]), lb=float(prm[-1]))
    out['delta'] = float(prm[1]) if progress else 0.0
    return out


def orient_test(log, G, D=200, seed=0, iters=30, refit_iters=6, progress=True, cnt=False):
    """kappa_p = lf - lb with the progress covariate; null: lf = lb = their mean, delta and all else as fitted."""
    x = log.practice(); f = fit(log, G, x, iters, progress=progress, cnt=cnt)
    kap = f['lf'] - f['lb']; ls = 0.5 * (f['lf'] + f['lb'])
    u = log.learner_index(); k = log.kc.astype(np.int64)
    base = f['theta'][u] + f['beta'][k] + f['gamma'] * x
    ip, ii = C.csr(G.T); op, oi = C.csr(G); null = []
    for j in range(D):
        c2 = _redraw(log.starts, log.kc, log.K, base, f['delta'], ls, ls, ip, ii, op, oi, 9000 + 1000 * seed + j, cnt)
        f2 = fit(log.with_answers(c2), G, x, refit_iters, warm=f, progress=progress, cnt=cnt)
        null.append(f2['lf'] - f2['lb'])
    null = np.array(null)
    return dict(kappa_p=float(kap), lf=f['lf'], lb=f['lb'], delta=f['delta'], kappa_p_null_mean=float(null.mean()),
                kappa_p_null_sd=float(null.std(ddof=1)), z_kappa_p=float((kap - null.mean()) / null.std(ddof=1)),
                p_kappa_p=C.mc_p(kap, null))
