"""Release 34: Monte Carlo level of the two-look rejection rule at the quartiles and maximum of the correlations between
pilot and pooled estimates observed in the fifth test (Supplementary S16, reviewer item Y4)."""
import json, os, numpy as np, pandas as pd
from scipy.stats import norm
import r48_sequential as SQ
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = pd.read_csv(f'{ROOT}/results_r48/sequential_cases.csv'); g = R[(R.alpha1 == 0.025) & R.rho.notna()]
qs = {'min': g.rho.min(), 'q1': g.rho.quantile(.25), 'median': g.rho.median(), 'q3': g.rho.quantile(.75), 'max': g.rho.max()}
rng = np.random.default_rng(7); N = 400000; s1 = 0.012; out = {}
for k, rho in qs.items():
    s2 = rho * s1; sf = (1 / s2 ** 2 - 1 / s1 ** 2) ** -0.5
    t1 = rng.normal(SQ.TH, s1, N); tf = rng.normal(SQ.TH, sf, N); w1, wf = s1 ** -2, sf ** -2
    t2 = (w1 * t1 + wf * tf) / (w1 + wf); c1 = norm.ppf(0.975); c2 = SQ.c2_for(c1, rho)
    out[k] = dict(rho=round(float(rho), 2), c2=round(c2, 3), two_look_rule=round(float(((t1 + c1 * s1 < SQ.TH) | (t2 + c2 * s2 < SQ.TH)).mean()), 4),
                  repeated_fixed_level=round(float(((t1 + 1.645 * s1 < SQ.TH) | (tf + 1.645 * sf < SQ.TH)).mean()), 4))
print(json.dumps(out, indent=1)); json.dump(out, open(f'{ROOT}/results_r49/level_quartiles.json', 'w'), indent=1)
