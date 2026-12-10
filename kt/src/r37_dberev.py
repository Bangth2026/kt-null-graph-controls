"""Release 23: the DBE-KT22 relations audited in the reversed orientation (discovery and confirmation, D = 200), and the
per-relation difference T(A,B) - T(B,A) for the orientation chosen by first encounter."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C, r37_exp as E
tr, ho, G, K = E.corpus('dbe_kt22'); Gr = {'relations_reversed': G['relations'].T.copy()}; out = {}
for part, df in (('discovery', tr), ('confirmation', ho)):
    out[part] = E.full_audit(C.Log(df, K), Gr, D=200, Dk=200)
T, W = C.edge_stats(C.Log(tr, K)); a, b = np.nonzero(G['relations'] > 0)
ok = (W[a, b] >= 5) & (W[b, a] >= 5); d = (T[a, b] - T[b, a])[ok]
out['per_relation_diff'] = dict(n=int(ok.sum()), positive=int((d > 0).sum()), mean=float(d.mean()), quartiles=[float(x) for x in np.percentile(d, [25, 50, 75])])
E.jdump(out, 'real_dbe_kt22_reversed')
