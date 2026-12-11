"""Variant of Algorithm 5 with progress covariates (tested, not used; see notes)."""
from ga_core import *
# ----------------------------------------------------------------------------------------------- orientation (V4, final)
@njit(cache=True)
def _features(starts, kc, c, K, in_ptr, in_idx, out_ptr, out_idx):
    """Per answer: s_in, s_out (shares of in-/out-neighbours mastered), s_all (share of all other KCs mastered) and
    log(1 + earlier answers of the learner), all from the answers in `c`."""
    N = len(kc); F = np.zeros((N, 4)); succ = np.zeros(K, np.int64); fail = np.zeros(K, np.int64); m = np.zeros(K, np.bool_)
    for u in range(len(starts) - 1):
        for k in range(K): succ[k] = 0; fail[k] = 0; m[k] = False
        nm = 0; tot = 0
        for t in range(starts[u], starts[u + 1]):
            k = kc[t]
            d = in_ptr[k + 1] - in_ptr[k]
            if d > 0:
                s = 0
                for j in range(in_ptr[k], in_ptr[k + 1]):
                    if m[in_idx[j]]: s += 1
                F[t, 0] = s / d
            d = out_ptr[k + 1] - out_ptr[k]
            if d > 0:
                s = 0
                for j in range(out_ptr[k], out_ptr[k + 1]):
                    if m[out_idx[j]]: s += 1
                F[t, 1] = s / d
            F[t, 2] = (nm - (1 if m[k] else 0)) / (K - 1); F[t, 3] = np.log1p(tot)
            if c[t] == 1: succ[k] += 1
            else: fail[k] += 1
            new = succ[k] >= fail[k]
            if new and not m[k]: nm += 1
            elif m[k] and not new: nm -= 1
            m[k] = new; tot += 1
    return F


@njit(cache=True)
def _fit_glm(u, k, X, y, nu, nk, th, be, prm, sweeps, lam):
    N, P = X.shape
    g1 = np.zeros(nu); h1 = np.zeros(nu); g2 = np.zeros(nk); h2 = np.zeros(nk); eta = np.zeros(N)
    for _ in range(sweeps):
        for t in range(N):
            e = th[u[t]] + be[k[t]]
            for j in range(P): e += prm[j] * X[t, j]
            eta[t] = e
        for i in range(nu): g1[i] = 0.0; h1[i] = 0.0
        for t in range(N):
            p = 1.0 / (1.0 + np.exp(-eta[t])); g1[u[t]] += y[t] - p; h1[u[t]] += p * (1 - p)
        for i in range(nu):
            d = (g1[i] - lam * th[i]) / (h1[i] + lam); th[i] += d
        for t in range(N):
            e = th[u[t]] + be[k[t]]
            for j in range(P): e += prm[j] * X[t, j]
            eta[t] = e
        for i in range(nk): g2[i] = 0.0; h2[i] = 0.0
        for t in range(N):
            p = 1.0 / (1.0 + np.exp(-eta[t])); g2[k[t]] += y[t] - p; h2[k[t]] += p * (1 - p)
        for i in range(nk): be[i] += (g2[i] - lam * be[i]) / (h2[i] + lam)
        G = np.zeros(P); H = np.zeros((P, P))
        for t in range(N):
            e = th[u[t]] + be[k[t]]
            for j in range(P): e += prm[j] * X[t, j]
            p = 1.0 / (1.0 + np.exp(-e)); w = p * (1 - p); r = y[t] - p
            for a in range(P):
                G[a] += X[t, a] * r
                for b in range(a, P): H[a, b] += w * X[t, a] * X[t, b]
        for a in range(P):
            for b in range(a): H[a, b] = H[b, a]
            H[a, a] += 1e-6
        prm += np.linalg.solve(H, G)
    return th, be, prm


@njit(cache=True)
def _redraw_glm(starts, kc, K, base, prm, in_ptr, in_idx, out_ptr, out_idx, seed):
    """Sequential redraw: logit = base + prm[0] * s_in + prm[1] * s_out + prm[2] * s_all + prm[3] * log(1 + tot),
    with every state computed from the redrawn answers (base holds theta_u + beta_k + gamma x)."""
    np.random.seed(seed)
    out = np.zeros(len(kc), np.int8); succ = np.zeros(K, np.int64); fail = np.zeros(K, np.int64); m = np.zeros(K, np.bool_)
    for u in range(len(starts) - 1):
        for k in range(K): succ[k] = 0; fail[k] = 0; m[k] = False
        nm = 0; tot = 0
        for t in range(starts[u], starts[u + 1]):
            k = kc[t]; fi = 0.0; fo = 0.0
            d = in_ptr[k + 1] - in_ptr[k]
            if d > 0:
                s = 0
                for j in range(in_ptr[k], in_ptr[k + 1]):
                    if m[in_idx[j]]: s += 1
                fi = s / d
            d = out_ptr[k + 1] - out_ptr[k]
            if d > 0:
                s = 0
                for j in range(out_ptr[k], out_ptr[k + 1]):
                    if m[out_idx[j]]: s += 1
                fo = s / d
            sa = (nm - (1 if m[k] else 0)) / (K - 1)
            e = base[t] + prm[0] * fi + prm[1] * fo + prm[2] * sa + prm[3] * np.log1p(tot)
            ci = 1 if np.random.random() < 1.0 / (1.0 + np.exp(-e)) else 0
            out[t] = ci
            if ci == 1: succ[k] += 1
            else: fail[k] += 1
            new = succ[k] >= fail[k]
            if new and not m[k]: nm += 1
            elif m[k] and not new: nm -= 1
            m[k] = new; tot += 1
    return out


def fit_eq4(log, G, x=None, iters=30, warm=None):
    """Eq. (4): logit P = theta_u + beta_k + gamma log(1+n_uk) + l_in s_in + l_out s_out + l_all s_all + l_tot log(1+t)."""
    ip, ii = csr(G.T); op, oi = csr(G)
    F = _features(log.starts, log.kc, log.c, log.K, ip, ii, op, oi)
    if x is None: x = log.practice()
    X = np.column_stack([x, F]); u = log.learner_index().astype(np.int64); k = log.kc.astype(np.int64); y = log.c.astype(float)
    if warm is None: th, be, prm = np.zeros(log.N), np.zeros(log.K), np.zeros(5)
    else: th, be, prm = warm['theta'].copy(), warm['beta'].copy(), warm['prm'].copy()
    th, be, prm = _fit_glm(u, k, X, y, log.N, log.K, th, be, prm, int(iters), 1.0)
    return dict(theta=th, beta=be, prm=prm, lf=float(prm[1]), lb=float(prm[2]), gamma=float(prm[0]))


def orient_test(log, G, D=200, seed=0, iters=30, refit_iters=6):
    """Orientation against symmetric dependence (Algorithm 5): kappa = l_in - l_out of Eq. (4); null redraws with
    l_in = l_out = mean, refitted with warm start."""
    x = log.practice(); fit = fit_eq4(log, G, x, iters)
    p = fit['prm']; kap = p[1] - p[2]; ls = 0.5 * (p[1] + p[2])
    u = log.learner_index(); k = log.kc.astype(np.int64)
    base = fit['theta'][u] + fit['beta'][k] + p[0] * x
    ip, ii = csr(G.T); op, oi = csr(G); q = np.array([ls, ls, p[3], p[4]])
    null = []
    for j in range(D):
        c2 = _redraw_glm(log.starts, log.kc, log.K, base, q, ip, ii, op, oi, 9000 + 1000 * seed + j)
        f2 = fit_eq4(log.with_answers(c2), G, x, refit_iters, warm=fit)
        null.append(f2['prm'][1] - f2['prm'][2])
    null = np.array(null)
    return dict(kappa=float(kap), lf=float(p[1]), lb=float(p[2]), l_all=float(p[3]), l_tot=float(p[4]), kappa_null_mean=float(null.mean()),
                kappa_null_sd=float(null.std(ddof=1)), z_kappa=float((kap - null.mean()) / null.std(ddof=1)), p_kappa=mc_p(kap, null))
