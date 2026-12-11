"""Release 27: a third real corpus, XES3G5M (primary-school mathematics, 18,066 learners; 6,000 sampled), as a
second held-out test of GraphAudit on real KC sequences, pre-registered in prereg/r41_xes.json.

Graphs
  hierarchy   the expert KC routes of XES3G5M: leaf KCs that share a parent in the route tree are linked; each link
              is oriented from the KC that discovery learners meet first (median first-encounter rank), as for the
              DBE-KT22 relations. The routes claim that siblings belong together, not an order.
  transition  built from discovery learners, as for the other corpora.

Commands
  python r41_xes.py real                       audit of both graphs on discovery and confirmation learners
  python r41_xes.py ctl <family> <sub>         one subsample (25% of discovery learners) with answers redrawn on the
                                               real KC sequences; family in {plant_strong, plant_matched, forget,
                                               slopes, bkt, sym}
"""
import os, sys, json, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C, r38_exp as E, r14_controls as R14
from r35_ngselect import load, transition_support

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DATA = f'{ROOT}/data'
OUT = f'{ROOT}/results_r41'; os.makedirs(OUT, exist_ok=True)
STRONG = 2.0


def jdump(o, name):
    json.dump(o, open(f'{OUT}/{name}.json', 'w'), indent=1, default=float); print(name, 'written', flush=True)


def hierarchy(K, tr):
    lp = {int(k): v for k, v in json.load(open(f'{DATA}/xes3g5m_hierarchy.json'))['leaf_parent'].items()}
    first = tr.groupby(['user', 'kc']).order.min().reset_index()
    first['r'] = first.groupby('user').order.rank()
    rank = first.groupby('kc').r.median().reindex(range(K)).fillna(1e9).values
    by = {}
    for k, p in lp.items(): by.setdefault(p, []).append(k)
    A = np.zeros((K, K), np.float32)
    for ks in by.values():
        for i in ks:
            for j in ks:
                if i < j:
                    a, b = (i, j) if (rank[i], i) < (rank[j], j) else (j, i); A[a, b] = 1
    return A


def corpus(frac=1.0, sub=0):
    df = load('xes3g5m', frac, sub); full = df if frac == 1.0 else load('xes3g5m', 1.0, 0)
    K = int(full.kc.max()) + 1
    tr = df[df.split == 'train'].reset_index(drop=True); ho = df[df.split != 'train'].reset_index(drop=True)
    ftr = full[full.split == 'train'].reset_index(drop=True)
    G = {'hierarchy': hierarchy(K, ftr), 'transition': (transition_support(ftr, K) > 0).astype(np.float32)}
    return tr, ho, G, K


def cmd_real(D=200, Dk=200):
    tr, ho, G, K = corpus(); out = dict(corpus='xes3g5m', K=K, edges={g: int(A.sum()) for g, A in G.items()})
    for part, df in (('discovery', tr), ('confirmation', ho)):
        t = time.time(); lg = C.Log(df, K)
        out[part] = E.full_audit(lg, G, D=D, Dk=Dk); out[part]['learners'] = lg.N; out[part]['answers'] = int(len(lg.kc)); out[part]['seconds'] = time.time() - t
        print(part, round(time.time() - t), flush=True)
    full = C.Log(tr, K); fit = C.fit_dir(full, G['hierarchy']); out['fitted_lf'] = fit['lf']; out['fitted_lb'] = fit['lb']
    out['jackknife'] = C.jackknife(full, G)
    jdump(out, 'real_xes3g5m')


def matched_lambda():
    f = f'{OUT}/matched_lambda.json'
    if not os.path.exists(f):
        tr, _, G, K = corpus(); fit = C.fit_dir(C.Log(tr, K), G['hierarchy'])
        json.dump(dict(lf=fit['lf'], lb=fit['lb']), open(f, 'w'))
    return max(json.load(open(f))['lf'], 0.0)


def make_ctl(family, sub):
    tr, _, G, K = corpus(0.25, sub); lg = C.Log(tr, K); rng = np.random.default_rng(4100 + sub)
    x = lg.practice(); u = lg.learner_index(); k = lg.kc.astype(np.int64)
    if family.startswith('plant'):
        lam = STRONG if family == 'plant_strong' else matched_lambda()
        fit = C.fit_additive(lg); base = fit['theta'][u] + fit['beta'][k] + fit['gamma'] * x
        ptr, idx = C.nbr_lists_multi(G['hierarchy'])
        c = C._redraw_inout(lg.starts, lg.kc, K, base, float(lam), 0.0, ptr[0], idx[0], ptr[1], idx[1], 6100 + sub)
        return lg.with_answers(np.asarray(c, np.int8)), G, lam
    fit = C.fit_additive(lg); base_eta = fit['theta'][u] + fit['beta'][k]
    if family == 'forget':
        c = E._gen_forget(lg.starts, lg.kc, K, base_eta, max(fit['gamma'], 0.3) * 1.5, 0.9, 6000 + sub)
    elif family == 'slopes':
        gu = rng.normal(max(fit['gamma'], 0.3), 0.6, lg.N); p = 1 / (1 + np.exp(-(base_eta + gu[u] * x))); c = (rng.random(len(p)) < p).astype(np.int8)
    elif family == 'bkt':
        prm = C.fit_bkt(lg); sh = rng.normal(0, 1.0, lg.N); c = E._gen_bkt(lg.starts, lg.kc, K, prm, sh, 6000 + sub)
    elif family == 'sym':
        m = C.sym_null_model(lg, G['hierarchy'], x); lam = max(m['lam'], 1.0)
        c = C._redraw_sym(lg.starts, lg.kc, K, m['base'], lam, m['ptr'], m['idx'], 6000 + sub)
    else:
        raise ValueError(family)
    return lg.with_answers(np.asarray(c, np.int8)), G, None


def cmd_ctl(family, sub):
    lg, G, lam = make_ctl(family, int(sub)); t = time.time()
    r = E.full_audit(lg, G, seed=int(sub), Dk=60); r['learners'] = lg.N; r['seconds'] = time.time() - t; r['correct'] = float(lg.c.mean()); r['lambda'] = lam
    jdump(r, f'ctl_{family}_s{sub}')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'real': cmd_real()
    elif a[0] == 'ctl': cmd_ctl(a[1], a[2])
    elif a[0] == 'lambda': print(matched_lambda())
