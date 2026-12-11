"""Release 24: aggregates results_r38/*.json into the numbers and tables of the revised article (writes
results_r38/summary.json and prints markdown tables)."""
import os, sys, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C
from r38_exp import flags
R = C.OUT
J = lambda p: json.load(open(p))
S = {}


def cp(k, n):
    lo, hi = C.clopper_pearson(k, n); return f'{k}/{n} [{100 * lo:.0f}, {100 * hi:.0f}]'


def fl(x):
    return flags(x)


# ------------------------------------------------------------------ Q1 power
def power():
    out = {}
    for w in ('sim_dbe', 'sim_dbe_mix', 'sim_pfa_mix', 'sim_pfa_mix0'):
        for fr in (50, 100, 250, 500):
            fs = sorted(glob.glob(f'{R}/power_{w}_f{fr}_s*.json'))
            if not fs: continue
            rs = [J(f) for f in fs]; n = len(rs); row = dict(n=n, learners=rs[0]['learners'])
            for g in ('true', 'reversed', 'random_orientation', 'transition'):
                F = [fl(r[g]) for r in rs]
                row[g] = {k: sum(f[k] for f in F) for k in ('rew', 'dep', 'omega', 'kappa', 'orient', 'both')}
                row[g]['z_rew'] = [min(r[g]['z_rew'] for r in rs), max(r[g]['z_rew'] for r in rs)]
                row[g]['z_kappa'] = [min(r[g]['z_kappa'] for r in rs), max(r[g]['z_kappa'] for r in rs)]
            out[f'{w}_{fr}'] = row
    S['power'] = out
    print('\n## Power (Q1)')
    for k, r in out.items():
        print(k, r['learners'], 'n', r['n'], ' '.join(f"{g[:4]}: dep {r[g]['dep']} or {r[g]['orient']} both {r[g]['both']}" for g in ('true', 'reversed', 'random_orientation', 'transition')))


# ------------------------------------------------------------------ Q2 controls
NEG = {'dbe_kt22_c2t_a0', 'junyi_c2t_a0', 'junyi_cmpc_a0', 'dbe_kt22_bkc_free', 'dbe_kt22_bkc_freerev', 'dbe_kt22_bkc_freernd', 'dbe_kt22_bkt_free'}


def controls():
    out = {}
    for f in sorted(glob.glob(f'{R}/control_*_s*.json')):
        name = os.path.basename(f).split('control_')[1].rsplit('_f', 1)[0]; r = J(f)
        o = out.setdefault(name, dict(n=0, learners=r['learners'], planted={k: 0 for k in ('rew', 'dep', 'omega', 'kappa', 'orient', 'both')}, transition={k: 0 for k in ('rew', 'dep', 'omega', 'kappa', 'orient', 'both')}, z=[], zs=[], zk=[], zw=[]))
        o['n'] += 1
        for g in ('planted', 'transition'):
            for k, v in fl(r[g]).items(): o[g][k] += int(v)
        o['z'].append(r['planted']['z_rew']); o['zs'].append(r['planted']['z_seq']); o['zk'].append(r['planted']['z_kappa']); o['zw'].append(r['planted'].get('z_omega_ind') or np.nan)
    for f in sorted(glob.glob(f'{R}/negctl_*_s*.json')):
        b = os.path.basename(f)[:-5].split('_'); name = 'neg_' + b[1] + '_' + '_'.join(b[2:-1]); r = J(f)
        g0 = 'relations' if 'dbe' in name else 'map'
        o = out.setdefault(name, dict(n=0, learners=r['learners'], planted={k: 0 for k in ('rew', 'dep', 'omega', 'kappa', 'orient', 'both')}, transition={k: 0 for k in ('rew', 'dep', 'omega', 'kappa', 'orient', 'both')}, z=[], zs=[], zk=[], zw=[]))
        o['n'] += 1
        for g, gg in (('planted', g0), ('transition', 'transition')):
            for k, v in fl(r[gg]).items(): o[g][k] += int(v)
        o['z'].append(r[g0]['z_rew']); o['zs'].append(r[g0]['z_seq']); o['zk'].append(r[g0]['z_kappa']); o['zw'].append(r[g0].get('z_omega_ind') or np.nan)
    S['controls'] = out
    print('\n## Controls (Q2)')
    for k, o in out.items():
        rng = lambda v: f'{np.nanmin(v):.1f} to {np.nanmax(v):.1f}'
        print(f"{k:32s} n={o['n']:2d} z {rng(o['z'])} zs {rng(o['zs'])} zw {rng(o['zw'])} zk {rng(o['zk'])} | planted dep {o['planted']['dep']} omega {o['planted']['omega']} kappa {o['planted']['kappa']} both {o['planted']['both']} | trans dep {o['transition']['dep']} both {o['transition']['both']} omega-only-both {o['transition']['dep'] and 0}")
    # false-pass rates over negative controls
    neg = {k: o for k, o in out.items() if k in NEG or k.startswith('neg_')}
    tot = sum(o['n'] for o in neg.values())
    for tier in ('dep', 'omega', 'kappa', 'both'):
        k1 = sum(o['planted'][tier] for o in neg.values()); k2 = sum(o['transition'][tier] for o in neg.values())
        print('NEG', tier, 'planted', cp(k1, tot), 'transition', cp(k2, tot))
    # old rule (V3: dependence + omega only) vs new (omega and kappa)
    S['neg_total'] = tot


# ------------------------------------------------------------------ Q4 real
def real():
    out = {}
    for f in sorted(glob.glob(f'{R}/real_*.json')):
        r = J(f); c = r['corpus']
        for g in r['discovery']:
            if not isinstance(r['discovery'][g], dict): continue
            d, h = r['discovery'][g], r['confirmation'][g]
            out[f'{c}:{g}'] = dict(disc=d, conf=h, jk=r['jackknife'][g], n_disc=r['discovery']['learners'], n_conf=r['confirmation']['learners'])
    S['real'] = out


# ------------------------------------------------------------------ Q5 online
def online():
    out = {}; rows = []
    for w in ('sim_dbe', 'sim_dbe_mix', 'sim_pfa_mix', 'sim_pfa_mix0', 'sim_kss'):
        p1, p2, p3 = f'{R}/online_audit_{w}_discovery.json', f'{R}/online_audit_{w}_confirmation.json', f'{R}/online_loop_{w}.json'
        if not (os.path.exists(p1) and os.path.exists(p2) and os.path.exists(p3)): continue
        a, b, L = J(p1), J(p2), J(p3)
        for g, e in L['effect_vs_none'].items():
            v, q = C.verdict(adapt(a[g]), adapt(b[g]), a['learners'], 500)
            rows.append(dict(world=w, graph=g, verdict=v, qual=q, effect=e['mean'], ci=e['ci'], disc=fl(a[g]), conf=fl(b[g]),
                             z_rew=a[g]['z_rew'], z_seq=a[g]['z_seq'], z_omega=a[g]['z_omega_ind'], z_kappa=a[g]['z_kappa']))
    S['online'] = rows
    if rows:
        dep = [r for r in rows if r['verdict'] == 'DEPLOY']; harm = [r for r in rows if r['ci'][1] < 0]; help_ = [r for r in rows if r['ci'][0] > 0]
        print('\n## Online (Q5): graphs', len(rows), 'DEPLOY', len(dep), 'helped among DEPLOY', cp(sum(r['ci'][0] > 0 for r in dep), len(dep)),
              'harmful deployed', cp(sum(r['verdict'] == 'DEPLOY' for r in harm), len(harm)), 'helpful deployed', cp(sum(r['verdict'] == 'DEPLOY' for r in help_), len(help_)))
        from scipy.stats import spearmanr
        for key in ('z_kappa', 'z_omega', 'z_rew'):
            x = np.array([r[key] for r in rows], float); y = np.array([r['effect'] for r in rows]); m = ~np.isnan(x)
            print('spearman', key, round(spearmanr(x[m], y[m]).correlation, 2))
        for r in rows: print(f"{r['world']:13s} {r['graph']:18s} {r['verdict']:14s} {r['qual']:14s} {r['effect']:+.2f} [{r['ci'][0]:+.2f},{r['ci'][1]:+.2f}] zr {r['z_rew']:.1f} zs {r['z_seq']:.1f} zw {r['z_omega']:.1f} zk {r['z_kappa']:.1f} conf {[k for k, v in r['conf'].items() if v]}")


def adapt(x):
    """ga_core.verdict reads p_sym for orientation; GraphAudit V4 orientation = omega AND kappa."""
    y = dict(x); f = fl(x); y['p_sym'] = 0.0 if f['orient'] else 1.0; return y


if __name__ == '__main__':
    for fn in (power, controls, real, online):
        try: fn()
        except Exception as e: print('ERR', fn.__name__, e)
    json.dump(S, open(f'{R}/summary.json', 'w'), indent=1, default=float)


def rule_v3(x):
    f = fl(x); return f['dep'] and f['omega']


def online_rules():
    """DEPLOY under three orientation rules: omega only (earlier version), kappa only, omega and kappa (V4)."""
    rows = S.get('online', []); out = {}
    for name, ofn in (('omega', lambda f: f['omega']), ('kappa', lambda f: f['kappa']), ('both', lambda f: f['orient'])):
        dep = [r for r in rows if r['disc']['dep'] and r['conf']['dep'] and ofn(r['disc']) and ofn(r['conf'])]
        harm = [r for r in rows if r['ci'][1] < 0]; help_ = [r for r in rows if r['ci'][0] > 0]
        out[name] = dict(deployed=len(dep), helped=sum(r['ci'][0] > 0 for r in dep), harmful_deployed=sum(r in dep for r in harm), n_harm=len(harm),
                         helpful_deployed=sum(r in dep for r in help_), n_help=len(help_), deployed_graphs=[f"{r['world']}:{r['graph']}" for r in dep])
        print('RULE', name, {k: v for k, v in out[name].items() if k != 'deployed_graphs'}, out[name]['deployed_graphs'])
    S['online_rules'] = out


def misc():
    import pandas as pd
    # baselines
    B = {}
    for f in sorted(glob.glob(f'{R}/baseline_*.json')):
        key = os.path.basename(f)[9:-5].rsplit('_f', 1)[0]; r = J(f)
        for g, x in r.items():
            if not isinstance(x, dict): continue
            b = B.setdefault(f'{key}:{g}', dict(n=0, poks=0, iita=0, poks_z=[], iita_z=[]))
            b['n'] += 1; b['poks'] += x['poks_p'] <= 0.05; b['iita'] += x['iita_p'] <= 0.05; b['poks_z'].append(x['poks_z']); b['iita_z'].append(x['iita_z'])
    S['baselines'] = B
    print('\n## Baselines'); [print(k, v['n'], 'POKS', v['poks'], 'IITA', v['iita'], np.round(np.nanmean(v['poks_z']), 1), np.round(np.nanmean(v['iita_z']), 1)) for k, v in B.items()]
    # sensitivity
    print('\n## Sensitivity'); SE = {}
    for f in sorted(glob.glob(f'{R}/sens_*.json')):
        r = J(f); 
        for g, x in r['res'].items():
            SE[f"{r['corpus']}:{g}:{r['variant']}"] = dict(z=x['z_rew'], p=x['p_rew'], zs=x['z_seq'], ps=x['p_seq'], zw=x.get('z_omega_ind'), pw=x.get('p_omega_ind'))
            print(r['corpus'], g, r['variant'], round(x['z_rew'], 1), round(x['p_rew'], 3), round(x['z_seq'], 1), round(x['p_seq'], 3), round(x.get('z_omega_ind') or 0, 1), round(x.get('p_omega_ind') or 1, 3))
    S['sens'] = SE
    # nstar
    print('\n## n* ASSISTments'); NS = {}
    for f in sorted(glob.glob(f'{R}/nstar_*_match_f*_s*.json')):
        b = os.path.basename(f).split('_'); c = b[1]; fr = b[3]; r = J(f)
        o = NS.setdefault(f'{c}_{fr}', dict(n=0, dep=0, learners=r['learners'], lam=r['lam']))
        o['n'] += 1; o['dep'] += int(r['planted']['p_rew'] <= 0.05 and r['planted']['p_seq'] <= 0.05)
    for k, v in NS.items(): print(k, v)
    S['nstar'] = NS
    for t in ('a09', 'a12'):
        p = f'{R}/causal_{t}.json'
        if os.path.exists(p): S[f'causal_{t}'] = J(p); print(t, {k: S[f'causal_{t}'][k] for k in ('random_sets', 'sets_two_kcs', 'pairs', 'pairs_forward', 'graph_edges', 'edges_covered')}, S[f'causal_{t}']['edge_term'])
    for x in ('sampler', 'purity', 'ngselect_bh_by', 'real_dbe_kt22_reversed'):
        p = f'{R}/{x}.json'
        if os.path.exists(p): S[x] = J(p)


if __name__ == '__main__':
    for fn in (online_rules, misc):
        try: fn()
        except Exception as e: print('ERR', fn.__name__, e)
    json.dump(S, open(f'{R}/summary.json', 'w'), indent=1, default=float)
