"""Release 32 (ESWA V13): probability that Algorithm 6 rejects a graph with dependence theta (main Eq. 6),
Pr(REJECTED | theta) = Phi((theta_min - theta) / SE - z_{1-alpha}), evaluated with the standard errors of the
mined graph M and its reversal on all discovery learners of the ASSISTments skill builder (Supplementary S15)."""
import json, os
from scipy.stats import norm
THETA_MIN, ALPHA = 1.0, 0.05
z = norm.ppf(1 - ALPHA)
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results_r46', 'real_absence_a09sb.json')
full = json.load(open(src))['full']
se = {'M': round(100 * full['mined']['se'], 2), 'reversed M': round(100 * full['reversed']['se'], 2)}   # points
out = {k: {f'{th:.2f}': round(float(norm.cdf((THETA_MIN - th) / s - z)), 3) for th in (0, 0.25, 0.5, 0.75, 1.0, 1.2)}
       for k, s in se.items()}
print(json.dumps(out, indent=1))
json.dump({'theta_min': THETA_MIN, 'alpha': ALPHA, 'se_points': se, 'pr_reject': out},
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results_r47', 'reject_prob.json'), 'w'), indent=1)
