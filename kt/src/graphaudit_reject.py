"""GraphAudit release defaults for the two verdicts on a graph without signal (release 36, ESWA V17).

Algorithm 6 (one log) and one look of Algorithm 7 (sequential audit), with Student-t quantiles for the REJECTED
boundary by default: t with 19 degrees of freedom for a jackknife over 20 learner groups, 19k at look k of Algorithm 7.
The registered rules of the fifth and sixth held-out tests used normal quantiles; they remain in r45_absence.py and
r49_seqaudit.py and reproduce every registered table. quantile='normal' restores them.

Why t: with an unbiased grouped-jackknife SE, the normal boundary rejects a graph at theta_min with probability 0.058
(Algorithm 6) and 0.059 (Algorithm 7, mean over the 90 cases of the sixth test); the t boundary gives 0.050 and 0.049.
On real pilot logs the jackknife SE exceeded the spread of theta_hat across disjoint pilots by a factor of only 1.09-1.13
(results_r51/inflation.json), not the 1.5 measured in the simulated worlds, so the margin the normal boundary relied on
is not there on real data. Re-decided with t, no rejection of the fifth test and no result on real answers changes; one
look-1 rejection of the sixth test (a DEP- rewired graph) moves to look 2, where it is rejected (results_r51/).
The planning formula (Eq. 5) keeps z quantiles, as registered; n_hat is a lower bound in either case.
"""
import os, sys, numpy as np
from scipy.stats import norm, t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
THETA_MIN, ALPHA, POWER, GROUPS = 0.01, 0.05, 0.8, 20


def n_hat(n, se, theta_min=THETA_MIN, alpha=ALPHA, power=POWER):
    return int(np.ceil(n * ((norm.ppf(1 - alpha) + norm.ppf(power)) * se / theta_min) ** 2))


def algorithm6(theta, se, n, p_rew, theta_min=THETA_MIN, alpha=ALPHA, groups=GROUPS, quantile='t'):
    """Verdict of Algorithm 6 from theta_hat, its grouped-jackknife SE, the number n of discovery learners and p_rew."""
    if p_rew <= alpha: return dict(outcome='dependence')
    q = tdist.ppf(1 - alpha, groups - 1) if quantile == 't' else norm.ppf(1 - alpha)
    if theta + q * se < theta_min: return dict(outcome='rejected', qualifier='below theta_min', quantile=float(q))
    return dict(outcome='collect-data', n_hat=n_hat(n, se, theta_min, alpha), quantile=float(q))


def algorithm7_look(stages, n_total, groups=GROUPS, quantile='t'):
    """One look of Algorithm 7. stages: list of dicts with theta, se, null_sd (and learners) for looks 1..k."""
    import r49_seqaudit as SA
    out = SA.look(stages, n_total); k = out['look']
    if quantile != 't': return out
    out['c'] = float(tdist.ppf(norm.cdf(out['c']), (groups - 1) * k))
    if out['decision'] == 'absent' and out['zR'] <= out['c']:
        out['decision'] = 'undecided' if k == SA.K else 'continue'
        if k < SA.K:
            nxt = max(out['n_hat'], 250) if k == 1 else max(out['n_hat'] - n_total, int(np.ceil(n_total / 2)))
            out['next_n'] = int(min(SA.CAPS[k], nxt))
    return out
