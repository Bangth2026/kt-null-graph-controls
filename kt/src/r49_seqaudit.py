"""Release 34 (ESWA V15): Algorithm 7, sequential graph audit (SeqAudit).

A graph that the first look leaves undecided is audited again on fresh learners, up to K = 3 looks. At look k the
stage estimates are pooled over all looks so far, and two statistics are compared with two error-spending boundaries:
  dependence:  U_k = sum_j theta_j / v_j / sum_j 1 / v_j  (v_j: variance of the rewired null at stage j),
               Z^D_k = U_k * sqrt(sum_j 1 / v_j);           DEPENDENCE if Z^D_k > d_k
  absence:     T_k = sum_j theta_j / s_j^2 / sum_j 1 / s_j^2 (s_j: grouped-jackknife SE at stage j),
               S_k = (sum_j 1 / s_j^2)^(-1/2), Z^R_k = (theta_min - T_k) / S_k;   REJECTED if Z^R_k > c_k
Spending (alpha/2, alpha/4, alpha/4) for each boundary; the boundaries solve
  Pr(Z_1 <= b_1, ..., Z_{k-1} <= b_{k-1}, Z_k > b_k) = spend_k
for multivariate normal Z with corr(Z_i, Z_j) = sqrt(I_i / I_j), i < j (independent increments; I = information).
Next stage: after look 1, n_hat_1 further learners (at most 16,000), as Table 10 instructs; after look 2,
max(n_hat_2 - N_2, ceil(N_2 / 2)) further learners (at most 8,000); n_hat_k from Eq. (5) with the pooled S_k. After the last look: COLLECT-DATA (n_hat).
"""
import numpy as np
from scipy.stats import norm, multivariate_normal

ALPHA, THETA_MIN, POWER, K = 0.05, 0.01, 0.8, 3
SPEND = (ALPHA / 2, ALPHA / 4, ALPHA / 4)
CAPS = (None, 16000, 8000)


def _corr(info):
    k = len(info); R = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            R[i, j] = R[j, i] = np.sqrt(info[i] / info[j])
    return R


def boundary(prev_b, info, spend):
    """Boundary b_k for look k = len(info) given earlier boundaries prev_b and information levels info."""
    k = len(info)
    if k == 1:
        return float(norm.ppf(1 - spend))
    R = _corr(info)
    p_prev = multivariate_normal(mean=np.zeros(k - 1), cov=R[:k - 1, :k - 1]).cdf(np.array(prev_b)) if k > 2 else norm.cdf(prev_b[0])
    mvn = multivariate_normal(mean=np.zeros(k), cov=R)
    lo, hi = 0.0, 6.0
    for _ in range(50):
        mid = (lo + hi) / 2
        p = p_prev - mvn.cdf(np.array(list(prev_b) + [mid]))
        lo, hi = (mid, hi) if p > spend else (lo, mid)
    return hi


def pooled(stages):
    """stages: list of dicts with theta, se, null_sd (one per look, disjoint learners)."""
    th = np.array([s['theta'] for s in stages]); se = np.array([s['se'] for s in stages]); v = np.array([s['null_sd'] for s in stages]) ** 2
    wR = 1 / se ** 2; wD = 1 / v
    T = float((wR * th).sum() / wR.sum()); S = float(wR.sum() ** -0.5)
    U = float((wD * th).sum() / wD.sum()); V = float(wD.sum() ** -0.5)
    return T, S, U, V


def look(stages, n_total):
    """Decision of Algorithm 7 after len(stages) looks. Returns dict with decision and, if continuing, the next stage size."""
    k = len(stages); infoR, infoD, cR, cD = [], [], [], []
    for j in range(1, k + 1):
        T, S, U, V = pooled(stages[:j]); infoR.append(S ** -2); infoD.append(V ** -2)
        cR.append(boundary(cR, infoR, SPEND[j - 1])); cD.append(boundary(cD, infoD, SPEND[j - 1]))
    T, S, U, V = pooled(stages)
    zD, zR = U / V, (THETA_MIN - T) / S
    n_hat = int(np.ceil(n_total * ((norm.ppf(1 - ALPHA) + norm.ppf(POWER)) * S / THETA_MIN) ** 2))
    out = dict(look=k, T=T, S=S, U=U, V=V, zD=zD, zR=zR, d=cD[-1], c=cR[-1], n_hat=n_hat, N=n_total)
    if zD > cD[-1]:
        out['decision'] = 'dependence'
    elif zR > cR[-1]:
        out['decision'] = 'absent'
    elif k == K:
        out['decision'] = 'undecided'
    else:
        out['decision'] = 'continue'
        # look 1: collect n_hat further learners (Table 10); look 2: top up to n_hat, at least half of N again
        nxt = max(n_hat, 250) if k == 1 else max(n_hat - n_total, int(np.ceil(n_total / 2)))
        out['next_n'] = int(min(CAPS[k], nxt))
    return out


def level_check(n_sim=200000, seed=1):
    """Monte Carlo: Pr(REJECTED at any look | theta = theta_min) and Pr(DEPENDENCE at any look | theta = 0), with
    stage sizes 500, 4,000, 8,000 and SE proportional to 1/sqrt(n)."""
    rng = np.random.default_rng(seed); n = np.array([500, 4000, 8000]); se = 0.012 * np.sqrt(500 / n); nsd = 0.009 * np.sqrt(500 / n)
    res = {}
    for name, theta in (('reject_at_theta_min', THETA_MIN), ('dependence_at_zero', 0.0)):
        # under H0 of the rewired test the stage statistic varies like the rewired null (sd nsd); otherwise like the jackknife SE
        th = rng.normal(theta, nsd if name.startswith('dependence') else se, size=(n_sim, 3))
        # boundaries are the same for every draw because SEs are fixed
        stages = [dict(theta=0, se=se[j], null_sd=nsd[j]) for j in range(3)]
        cR, cD, iR, iD = [], [], [], []
        for j in range(1, 4):
            T, S, U, V = pooled(stages[:j]); iR.append(S ** -2); iD.append(V ** -2)
            cR.append(boundary(cR, iR, SPEND[j - 1])); cD.append(boundary(cD, iD, SPEND[j - 1]))
        stop = np.zeros(n_sim, bool); hit = np.zeros(n_sim, bool)
        for j in range(1, 4):
            wR = 1 / se[:j] ** 2; wD = 1 / nsd[:j] ** 2
            T = (th[:, :j] * wR).sum(1) / wR.sum(); S = wR.sum() ** -0.5
            U = (th[:, :j] * wD).sum(1) / wD.sum(); V = wD.sum() ** -0.5
            dep = (U / V > cD[j - 1]) & ~stop; rej = ((THETA_MIN - T) / S > cR[j - 1]) & ~stop & ~dep
            hit |= (rej if name.startswith('reject') else dep); stop |= dep | rej
        res[name] = float(hit.mean())
    # the registered two-look protocol (alpha at each look, follow-up log alone)
    th = rng.normal(0.0, nsd[:2], size=(n_sim, 2)); res['registered_dependence_at_zero_two_looks'] = float(((th / nsd[:2]) > norm.ppf(0.95)).any(1).mean())
    th = rng.normal(THETA_MIN, se[:2], size=(n_sim, 2)); res['registered_reject_at_theta_min_two_looks'] = float((th + norm.ppf(0.95) * se[:2] < THETA_MIN).any(1).mean())
    return res


if __name__ == '__main__':
    import json; print(json.dumps(level_check(), indent=1))
