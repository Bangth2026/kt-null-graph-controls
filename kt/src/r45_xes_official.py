"""Release 30: audit of the XES3G5M routes and transition-built graph on the copy rebuilt from the official release by
prep_xes_official.py (Table 4 rows; replication of release 27 on a copy any reader can rebuild).
Usage: python r45_xes_official.py"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C, r38_exp as E, r41_xes as X
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{ROOT}/results_r45'; os.makedirs(OUT, exist_ok=True)
tr, ho, G, K = X.corpus(); out = dict(corpus='xes3g5m (official rebuild)', K=K, edges={g: int(A.sum()) for g, A in G.items()})
for part, df in (('discovery', tr), ('confirmation', ho)):
    t = time.time(); lg = C.Log(df, K); out[part] = E.full_audit(lg, G, D=200, Dk=200)
    out[part]['learners'] = lg.N; out[part]['answers'] = int(len(lg.kc)); out[part]['seconds'] = time.time() - t; print(part, round(time.time() - t), flush=True)
out['jackknife'] = C.jackknife(C.Log(tr, K), G)
json.dump(out, open(f'{OUT}/real_xes_official.json', 'w'), indent=1, default=float); print('done')
