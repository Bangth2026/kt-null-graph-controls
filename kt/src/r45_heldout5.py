"""Release 30 (ESWA V11): fifth held-out test, pre-registered in prereg/r45_heldout5.json (Algorithm 6).

Usage: python r45_heldout5.py reference <w> | pilot <w> <p> | follow <w> <p> | analyse      (w = 0..9, p = 0..2)
"""
import os, sys, json, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C, r40_worlds as TW, r45_absence as AB
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{ROOT}/results_r45'; os.makedirs(OUT, exist_ok=True)
WORLDS = TW.TEST_WORLDS; CAP = 16000; NSTAR = 205; TMIN = AB.THETA_MIN


def graphs(w):
    A = TW.load_world(w)['A'].astype(np.float32)
    return {'true': A, 'reversed': A.T.copy(), 'rewired': C.rewire(A, seed=1).astype(np.float32)}


def make_log(w, n, seed):
    W = TW.load_world(w); L = TW.learners(w, W, n, seed); Q = np.zeros((n, 200), int); Y = np.zeros((n, 200), int)
    for t in range(200):
        ch = L.walk_choice(); Q[:, t] = ch; Y[:, t] = L.step(ch, walk=True)
    return pd.DataFrame({'user': np.repeat([f's{seed}u{u:05d}' for u in range(n)], 200), 'kc': Q.ravel(), 'correct': Y.ravel(),
                         'order': np.tile(np.arange(200), n)}), W['K']


def big_log(w, n, seed):
    """Generated in chunks of 4,000 learners (seed * 100 + chunk) to bound memory."""
    parts = []; K = None
    for c in range((n + 3999) // 4000):
        d, K = make_log(w, min(4000, n - 4000 * c), seed * 100 + c); parts.append(d)
    return pd.concat(parts, ignore_index=True), K


def reference(wi):
    wi = int(wi); w = WORLDS[wi]; t = time.time(); d, K = big_log(w, CAP, 47000 + wi)
    r = AB.decide(C.Log(d, K), graphs(w), seed=wi); r['seconds'] = time.time() - t
    json.dump(r, open(f'{OUT}/ref_{w}.json', 'w'), indent=1, default=float); print('ref', w, round(time.time() - t), flush=True)


def pilot(wi, p):
    wi, p = int(wi), int(p); w = WORLDS[wi]; d, K = make_log(w, 500, 45000 + 10 * wi + p)
    r = AB.decide(C.Log(d, K), graphs(w), seed=p)
    json.dump(r, open(f'{OUT}/pilot_{w}_p{p}.json', 'w'), indent=1, default=float); print('pilot', w, p, {g: (v['outcome'], v['n_hat']) for g, v in r.items()}, flush=True)


def follow(wi, p):
    wi, p = int(wi), int(p); w = WORLDS[wi]; P = json.load(open(f'{OUT}/pilot_{w}_p{p}.json'))
    und = {g: min(v['n_hat'], CAP) for g, v in P.items() if v['outcome'] == 'undecided'}
    if not und: json.dump({}, open(f'{OUT}/follow_{w}_p{p}.json', 'w')); print('follow', w, p, 'none'); return
    d, K = big_log(w, max(und.values()), 46000 + 10 * wi + p); G = graphs(w); users = d.user.unique(); out = {}
    for g, n in und.items():
        sub = d[d.user.isin(set(users[:n]))].reset_index(drop=True)
        out[g] = AB.decide(C.Log(sub, K), {g: G[g]}, seed=p)[g]; out[g]['capped'] = bool(P[g]['n_hat'] > CAP)
    json.dump(out, open(f'{OUT}/follow_{w}_p{p}.json', 'w'), indent=1, default=float); print('follow', w, p, {g: (v['outcome'], v['learners']) for g, v in out.items()}, flush=True)


def analyse():
    rows = []
    for w in WORLDS:
        ref = json.load(open(f'{OUT}/ref_{w}.json'))
        for p in range(3):
            P = json.load(open(f'{OUT}/pilot_{w}_p{p}.json')); F = json.load(open(f'{OUT}/follow_{w}_p{p}.json'))
            for g in ('true', 'reversed', 'rewired'):
                rf = ref[g]; lo, hi = rf['theta'] - 1.96 * rf['se'], rf['theta'] + 1.96 * rf['se']
                cls = 'DEP+' if lo > TMIN else ('DEP-' if hi < TMIN else 'ambiguous')
                pv = P[g]; calib = 'dependence' if pv['p_rew'] <= .05 else ('absent' if pv['learners'] >= NSTAR else 'undecided')
                rows.append(dict(world=w, family=w.split('_')[1], pilot=p, graph=g, ref_theta=rf['theta'], ref_se=rf['se'], cls=cls,
                                 pilot_outcome=pv['outcome'], calib_outcome=calib, n_hat=pv['n_hat'], pilot_theta=pv['theta'], pilot_se=pv['se'],
                                 follow_outcome=F[g]['outcome'] if g in F else None, follow_n=F[g]['learners'] if g in F else None,
                                 capped=F[g]['capped'] if g in F else None))
    df = pd.DataFrame(rows); df.to_csv(f'{OUT}/heldout5_cases.csv', index=False)
    S = {}
    dp = df[df.cls == 'DEP+']
    S['H7_wrong_rejections'] = int((dp.pilot_outcome == 'absent').sum() + (dp.follow_outcome == 'absent').sum())
    S['H7_DEP+_cases'] = dict(pilot=int(len(dp)), follow=int(dp.follow_outcome.notna().sum()))
    S['H7_holds'] = S['H7_wrong_rejections'] <= 1
    uns = df.cls != 'DEP-'
    a6 = (df.pilot_outcome == 'absent') & uns; cal = (df.calib_outcome == 'absent') & uns
    b, c = int((cal & ~a6).sum()), int((a6 & ~cal).sum())
    S['H8'] = dict(unsupported_alg6=int(a6.sum()), unsupported_calibrated=int(cal.sum()), discordant_calib_only=b, discordant_alg6_only=c,
                   p_one_sided=float(binomtest(b, b + c, 0.5, alternative='greater').pvalue) if b + c else None)
    S['H8_holds'] = a6.sum() < cal.sum() and (S['H8']['p_one_sided'] or 1) <= .05
    u = df[(df.pilot_outcome == 'undecided')]; uc = u[~u.capped.astype(bool)]
    S['H9'] = dict(undecided=int(len(u)), with_n_hat_le_cap=int(len(uc)), decided=int(uc.follow_outcome.isin(['dependence', 'absent']).sum()))
    S['H9_holds'] = S['H9']['with_n_hat_le_cap'] > 0 and S['H9']['decided'] >= 0.7 * S['H9']['with_n_hat_le_cap']
    S['pilot_outcomes_by_class'] = {k: v.pilot_outcome.value_counts().to_dict() for k, v in df.groupby('cls')}
    S['calibrated_outcomes_by_class'] = {k: v.calib_outcome.value_counts().to_dict() for k, v in df.groupby('cls')}
    S['follow_outcomes_by_class'] = {k: v.follow_outcome.value_counts().to_dict() for k, v in df[df.follow_outcome.notna()].groupby('cls')}
    S['n_hat_median_by_family'] = {k: float(v[v.pilot_outcome == 'undecided'].n_hat.median()) if (v.pilot_outcome == 'undecided').any() else None for k, v in df.groupby('family')}
    S['capped'] = int(u.capped.astype(bool).sum())
    sp = df.groupby(['world', 'graph']).agg(sd=('pilot_theta', 'std'), se=('pilot_se', 'mean'))
    S['jackknife_se_over_spread_median'] = float((sp.se / sp.sd).median())
    S['ref'] = {w: {g: (round(100 * json.load(open(f'{OUT}/ref_{w}.json'))[g]['theta'], 2), round(100 * json.load(open(f'{OUT}/ref_{w}.json'))[g]['se'], 2)) for g in ('true', 'reversed', 'rewired')} for w in WORLDS}
    json.dump(S, open(f'{OUT}/heldout5.json', 'w'), indent=1, default=float); print(json.dumps(S, indent=1, default=float))


if __name__ == '__main__':
    a = sys.argv[1:]
    {'reference': lambda: reference(a[1]), 'pilot': lambda: pilot(a[1], a[2]), 'follow': lambda: follow(a[1], a[2]), 'analyse': analyse}[a[0]]()
