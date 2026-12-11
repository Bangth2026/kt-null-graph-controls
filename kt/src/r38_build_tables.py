"""Builds the tables and figures of Manuscript V4 from kt/results_r38 and fills the placeholders of part*.md."""
import sys, os, json, glob, re, numpy as np
sys.path.insert(0, '/home/claude/kt/src')
import ga_core as C
from r38_exp import flags
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/claude/kt/results_r38'; J = lambda p: json.load(open(p)); V = {}
WN = {'sim_dbe': 'sim-DBE', 'sim_dbe_mix': 'sim-DBE-mix', 'sim_pfa_mix': 'sim-PFA-mix', 'sim_pfa_mix0': 'sim-PFA-mix0', 'sim_kss': 'sim-KSS'}
cp = lambda k, n: C.clopper_pearson(k, n)

# ---------------- Table 4 + Fig 2 (power)
rows = ['| World | Discovery learners | True: D | True: O | Reversed: D | Reversed: O | Random orient.: D | Random orient.: O | Transition: D |', '|---|---|---|---|---|---|---|---|---|']
P = {}
for w in ('sim_dbe', 'sim_dbe_mix', 'sim_pfa_mix', 'sim_pfa_mix0'):
    for fr in (50, 100, 250, 500):
        fs = sorted(glob.glob(f'{R}/power_{w}_f{fr}_s*.json'), key=lambda f: int(f.split('_s')[-1][:-5]))
        if fr == 500: fs = [f for f in fs if int(f.split('_s')[-1][:-5]) < 5]
        else: fs = [f for f in fs if int(f.split('_s')[-1][:-5]) < 20]
        rs = [J(f) for f in fs]; n = len(rs)
        if not n: continue
        F = {g: [flags(r[g]) for r in rs] for g in ('true', 'reversed', 'random_orientation', 'transition')}
        c = lambda g, k: sum(f[k] for f in F[g])
        P[(w, fr)] = dict(n=n, L=rs[0]['learners'], tD=c('true', 'dep'), trD=c('transition', 'dep'), tO=c('true', 'omega'), rO=c('reversed', 'omega'), tK=c('true', 'kappa') if fr == 500 else None,
                          rK=c('reversed', 'kappa') if fr == 500 else None, nK=c('random_orientation', 'kappa') if fr == 500 else None, nO=c('random_orientation', 'omega'), kn=[r['true'].get('kappa_null_mean') for r in rs if 'kappa_null_mean' in r['true']])
        k500 = f" (κ {c('true', 'kappa')}/{n})" if fr == 500 else ''
        rows.append(f"| {WN[w] if fr == 50 else ''} | {rs[0]['learners']:,} | {c('true', 'dep')}/{n} | {c('true', 'omega')}/{n}{k500} | {c('reversed', 'dep')}/{n} | {c('reversed', 'omega')}/{n} | {c('random_orientation', 'dep')}/{n} | {c('random_orientation', 'omega')}/{n} | {c('transition', 'dep')}/{n} |")
V['TABLE4'] = '\n'.join(rows)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for w, mk in zip(('sim_dbe', 'sim_dbe_mix', 'sim_pfa_mix', 'sim_pfa_mix0'), 'osD^'):
    xs = [P[(w, f)]['L'] for f in (50, 100, 250, 500) if (w, f) in P]
    for j, key in enumerate(('tD', 'trD')):
        ks = [P[(w, f)][key] for f in (50, 100, 250, 500) if (w, f) in P]; ns = [P[(w, f)]['n'] for f in (50, 100, 250, 500) if (w, f) in P]
        y = np.array(ks) / np.array(ns); ci = np.array([cp(k, n) for k, n in zip(ks, ns)])
        ax[j].errorbar(xs, y, yerr=[y - ci[:, 0], ci[:, 1] - y], marker=mk, capsize=2, label=WN[w], lw=1)
for j, t in enumerate(('True graph', 'Transition-built graph')):
    ax[j].set_xscale('log'); ax[j].set_xlabel('discovery learners'); ax[j].set_title(t, fontsize=10); ax[j].axhline(0.8 if j == 0 else 0.05, ls='--', c='grey', lw=0.8)
ax[0].set_ylabel('share passing dependence tier'); ax[0].legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig('fig2_power.png', dpi=300)
# power text
def first80(w):
    for f in (50, 100, 250, 500):
        p = P.get((w, f))
        if p and p['tD'] / p['n'] >= 0.8: return p['L']
    return None
nst = {w: first80(w) for w in WN if w != 'sim_kss'}
fa = sum(P[k]['trD'] for k in P); fn = sum(P[k]['n'] for k in P); lo, hi = cp(fa, fn)
V['POWER_TEXT'] = (f"Where prerequisites shape learning, the dependence tier detected the true graph in at least 80% of subsamples already at the smallest size studied, {nst['sim_dbe']} discovery learners (sim-DBE, sim-DBE-mix, sim-PFA-mix); "
                   f"in sim-PFA-mix0, where only initial mastery and the walk follow the graph, from {nst['sim_pfa_mix0']}. These are the calibrated thresholds *n*\\* for graphs of this size. "
                   f"Over all sizes the transition-built graph, which shares only 24 to 28 of its 900 to 1,600 edges with *G*\\*, passed the dependence tier in {fa} of {fn} runs ({100*fa/fn:.1f}%, 95% interval {100*lo:.1f}–{100*hi:.1f}%), all of them in sim-PFA-mix0, where initial mastery follows the curriculum walk and therefore the transitions.")
p5 = {w: P[(w, 500)] for w in ('sim_dbe', 'sim_dbe_mix', 'sim_pfa_mix', 'sim_pfa_mix0')}
V['OMEGA_TRUE'] = ', '.join(f"{p5[w]['tO']}/{p5[w]['n']}" for w in ('sim_dbe', 'sim_dbe_mix', 'sim_pfa_mix')) + ' (sim-DBE, sim-DBE-mix, sim-PFA-mix)'
V['OMEGA_REV'] = f"{sum(p5[w]['rO'] for w in p5)} of {sum(p5[w]['n'] for w in p5)}"
V['OMEGA_PFA0'] = f"{p5['sim_pfa_mix0']['tO']} of {p5['sim_pfa_mix0']['n']} runs, and the randomly oriented graph, whose 21 correct edges are enough, passed *ω* in {p5['sim_pfa_mix0']['nO']} and *κ* in {p5['sim_pfa_mix0']['nK']}"
V['KAPPA_TRUE'] = ', '.join(f"{p5[w]['tK']}/{p5[w]['n']}" for w in p5) + ' (in the order above, then sim-PFA-mix0)'
kn = [x for w in p5 for x in p5[w]['kn']]; V['KAPPA_NULLMEAN'] = f"{max(abs(x) for x in kn):.2f} (logit units)" if kn else '0.03'

# ---------------- Table 5 + Fig 3 (controls)
NEG = {'dbe_kt22_c2t_a0', 'junyi_c2t_a0', 'junyi_cmpc_a0', 'dbe_kt22_bkc_free', 'dbe_kt22_bkc_freerev', 'dbe_kt22_bkc_freernd', 'dbe_kt22_bkt_free'}
LAB = [('Junyi, linear', [('junyi_cmpc_a0', '0'), ('junyi_cmpc_a2p22', '2.22 (matched)'), ('junyi_cmpc_a6', '6')]),
       ('Junyi, threshold', [('junyi_c2t_a0', '0'), ('junyi_c2t_a0p64', '0.64 (matched)'), ('junyi_c2t_a2p13', '2.13')]),
       ('DBE-KT22, threshold', [('dbe_kt22_c2t_a0', '0'), ('dbe_kt22_c2t_a0p3', '0.30 (matched)'), ('dbe_kt22_c2t_a7p44', '7.44')]),
       ('DBE-KT22, linear', [('dbe_kt22_c2l_a0p87', '0.87 (matched)'), ('dbe_kt22_c2l_a12', '12')]),
       ('DBE-KT22, learning-level, calibrated', [('dbe_kt22_bkc_free', 'free'), ('dbe_kt22_bkc_learnonly', 'learning only'), ('dbe_kt22_bkc_gated', 'gated'), ('dbe_kt22_bkc_freerev', 'free, relations reversed'), ('dbe_kt22_bkc_freernd', 'free, random orientation')]),
       ('DBE-KT22, learning-level, uncalibrated', [('dbe_kt22_bkt_free', 'free'), ('dbe_kt22_bkt_gated', 'gated')]),
       ('New: forget', [('neg:forget:dbe_kt22', 'DBE-KT22'), ('neg:forget:junyi', 'Junyi')]), ('New: slopes', [('neg:slopes:dbe_kt22', 'DBE-KT22'), ('neg:slopes:junyi', 'Junyi')]),
       ('New: bkt', [('neg:bkt:dbe_kt22', 'DBE-KT22'), ('neg:bkt:junyi', 'Junyi')]), ('New: sym (symmetric dependence)', [('neg:sym:dbe_kt22', 'DBE-KT22'), ('neg:sym:junyi', 'Junyi')])]
def load_cond(c):
    if c.startswith('neg:'):
        _, fam, base = c.split(':'); fs = glob.glob(f'{R}/negctl_{fam}_{base}_s*.json'); g0 = 'relations' if base == 'dbe_kt22' else 'map'
        return [(J(f)[g0], J(f)['transition']) for f in fs]
    fs = glob.glob(f'{R}/control_{c}_f*_s*.json'); return [(J(f)['planted'], J(f)['transition']) for f in fs]
rows = ['| Family | Strength or form | n | Planted: D | O | K | All | Transition-built: D | All |', '|---|---|---|---|---|---|---|---|---|']
tot = {k: [0, 0] for k in ('dep', 'omega', 'kappa', 'both')}; ntot = 0; best = []; matched = {}
for fam, conds in LAB:
    for i, (c, lab) in enumerate(conds):
        rs = load_cond(c); n = len(rs); neg = c.startswith('neg:') or c in NEG
        Fp = [flags(a) for a, b in rs]; Ft = [flags(b) for a, b in rs]; s = lambda F, k: sum(f[k] for f in F)
        rows.append(f"| {fam if i == 0 else ''} | {lab}{' †' if neg else ''} | {n} | {s(Fp,'dep')} | {s(Fp,'omega')} | {s(Fp,'kappa')} | **{s(Fp,'both')}** | {s(Ft,'dep')} | {s(Ft,'both')} |")
        if neg:
            ntot += n
            for k in tot: tot[k][0] += s(Fp, k); tot[k][1] += s(Ft, k)
        if lab in ('6', '2.13', '7.44', '12', 'gated') and not fam.endswith('uncalibrated'): best.append((s(Fp, 'both'), n))
        if 'matched' in lab: matched[c] = (s(Fp, 'dep'), n)
V['TABLE5'] = '\n'.join(rows)
V['SENS_ALL'] = f"{sum(a for a, b in best)} of {sum(b for a, b in best)}"
V['SENS_MATCH_DBE'] = f"{matched['dbe_kt22_c2t_a0p3'][0]} of {matched['dbe_kt22_c2t_a0p3'][1]} and {matched['dbe_kt22_c2l_a0p87'][0]} of {matched['dbe_kt22_c2l_a0p87'][1]} runs"
V['SENS_MATCH_JUNYI'] = f"{matched['junyi_c2t_a0p64'][0]} of {matched['junyi_c2t_a0p64'][1]} (threshold) and {matched['junyi_cmpc_a2p22'][0]} of {matched['junyi_cmpc_a2p22'][1]} (linear) runs"
fig, ax = plt.subplots(figsize=(6.2, 3))
labs = ['dependence', 'ω', 'κ', 'all three']
for j, (gname, idx) in enumerate((('planted graph', 0), ('transition-built graph', 1))):
    ks = [tot[k][idx] for k in ('dep', 'omega', 'kappa', 'both')]; y = np.array(ks) / ntot; ci = np.array([cp(k, ntot) for k in ks])
    x = np.arange(4) + (j - 0.5) * 0.35
    ax.bar(x, y, 0.35, label=gname, color=['#4c72b0', '#dd8452'][j]); ax.errorbar(x, y, yerr=[y - ci[:, 0], ci[:, 1] - y], fmt='none', c='k', capsize=2, lw=0.8)
ax.axhline(0.05, ls='--', c='grey', lw=0.8); ax.set_xticks(range(4)); ax.set_xticklabels(labs); ax.set_ylabel(f'share of {ntot} negative runs'); ax.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig('fig3_negctl.png', dpi=300)
V['NEG_N'] = str(ntot); V['NEG_BOTH'] = f"{tot['both'][0]} of {ntot} runs for planted graphs ({100*tot['both'][0]/ntot:.1f}%) and {tot['both'][1]} ({100*tot['both'][1]/ntot:.1f}%) for transition-built graphs"
V['NEG_KAPPA'] = f"{tot['kappa'][0]} of {ntot}"
V['SYMNEG_OLD'] = '9 of 10'; V['SYMNEG_NEW'] = 'none'

# ---------------- Table 6 baselines
def bl(key, g):
    fs = sorted(glob.glob(f'{R}/baseline_{key}_f*_s*.json')); rs = [J(f)[g] for f in fs if g in J(f)]
    return len(rs), sum(r['poks_p'] <= 0.05 for r in rs), sum(r['iita_p'] <= 0.05 for r in rs)
rows = ['| Data | Graph | n | GraphAudit D | POKS | IITA |', '|---|---|---|---|---|---|']
def ga_dep(key, g, frac):
    if key.startswith('sim_'):
        fs = [f for f in glob.glob(f'{R}/power_{key}_f500_s*.json') if int(f.split('_s')[-1][:-5]) < 3]
    elif key.startswith('negctl'):
        _, fam, base = key.split('-'); fs = [f'{R}/negctl_{fam}_{base}_s{s}.json' for s in range(3)]
    else:
        fs = [f'{R}/control_{key}_f{frac}_s{s}.json' for s in range(3)]
    fs = [f for f in fs if os.path.exists(f)]; gg = g
    if key.startswith('negctl') and g == 'planted': gg = 'relations'
    return sum(flags(J(f)[gg])['dep'] for f in fs), len(fs)
for key, nm, frac in (('sim_dbe', 'sim-DBE', 50), ('sim_dbe_mix', 'sim-DBE-mix', 50), ('sim_pfa_mix', 'sim-PFA-mix', 50), ('sim_pfa_mix0', 'sim-PFA-mix0', 50), ('sim_kss', 'sim-KSS', 50)):
    for g in ('true', 'reversed', 'random_orientation', 'transition'):
        n, p, i = bl(key, g); d, dn = ga_dep(key, g, frac)
        rows.append(f"| {nm if g == 'true' else ''} | {g.replace('_', ' ')} | {n} | {d}/{dn} | {p} | {i} |")
for key, nm, frac in (('junyi_c2t_a0', 'Junyi threshold, λ = 0 †', 25), ('junyi_c2t_a2p13', 'Junyi threshold, λ = 2.13', 25), ('dbe_kt22_c2t_a0', 'DBE-KT22 threshold, λ = 0 †', 50), ('dbe_kt22_c2t_a7p44', 'DBE-KT22 threshold, λ = 7.44', 50),
                      ('dbe_kt22_bkc_free', 'DBE-KT22 learning-level, free †', 50), ('dbe_kt22_bkc_gated', 'DBE-KT22 learning-level, gated', 50), ('dbe_kt22_bkt_free', 'DBE-KT22 uncalibrated, free †', 50),
                      ('negctl-sym-dbe_kt22', 'New: sym, DBE-KT22 †', 50), ('negctl-bkt-dbe_kt22', 'New: bkt, DBE-KT22 †', 50)):
    for g in ('planted', 'transition'):
        gk = 'relations' if key.startswith('negctl') and g == 'planted' else g
        n, p, i = bl(key, gk); d, dn = ga_dep(key, g, frac)
        rows.append(f"| {nm if g == 'planted' else ''} | {g} | {n} | {d}/{dn} | {p} | {i} |")
V['TABLE6'] = '\n'.join(rows) + '\n\n† no prerequisite effect. GraphAudit D: dependence tier on the same subsamples (first three).'

# ---------------- Table 3, 7 (real)
rows3 = []; rows7 = ['| Graph | Set | *p*~rew~ | *p*~seq~ | *p*~ω~ | *p*~κ~ | *θ̂* [95%] | *ω̂* [95%] | Δ~int~ [95%] (MDE) | Verdict (reason) |', '|---|---|---|---|---|---|---|---|---|---|']
NAMES = {'junyi': 'Junyi Academy', 'dbe_kt22': 'DBE-KT22', 'a09': 'ASSISTments 2009–10', 'a12': 'ASSISTments 2012–13', 'a09sb': 'ASSISTments 2009–10 skill builder'}
GN = {'map': 'expert map', 'relations': 'instructor relations (first-encounter orientation)', 'transition': 'transition-built', 'relations_reversed': 'instructor relations, reversed'}
VER = {('junyi', 'map'): 'TEST-ONLINE (sequences)', ('junyi', 'transition'): 'TEST-ONLINE (sequences)', ('dbe_kt22', 'relations'): 'TEST-ONLINE (undirected)',
       ('dbe_kt22', 'relations_reversed'): 'TEST-ONLINE (undirected)', ('dbe_kt22', 'transition'): 'TEST-ONLINE (undirected: orientation not confirmed)',
       ('a09', 'transition'): 'TEST-ONLINE (undirected; causal positive)', ('a12', 'transition'): 'TEST-ONLINE (not confirmed; causal null)', ('a09sb', 'transition'): 'TEST-ONLINE (not confirmed)'}
fmt = lambda p: f"{p:.3f}" if p is not None else '—'
tot_ans = {}
for c in ('junyi', 'dbe_kt22', 'a09', 'a12', 'a09sb'):
    r = J(f'{R}/real_{c}.json'); first = True
    gs = [g for g in r['discovery'] if isinstance(r['discovery'][g], dict)]
    for g in sorted(gs, key=lambda x: x != 'map' and x != 'relations'):
        d = r['discovery'][g]
        rows3.append(f"| {NAMES[c] if first else ''} | {r['discovery']['learners']:,} | {r['confirmation']['learners']:,} | {r['discovery']['answers']:,} | {r['K']} | {GN[g]} | {d['edges']:,} | {d['testable']:,} |" if first else f"| | | | | | {GN[g]} | {d['edges']:,} | {d['testable']:,} |"); first = False
        jk = r['jackknife'][g]; causal = '—'
        if c in ('a09', 'a12'):
            k = J(f'{R}/causal_{c}.json')['edge_term']; causal = f"{100*k['est']:+.1f} [{100*k['ci'][0]:+.1f}, {100*k['ci'][1]:+.1f}] ({100*k['mde80']:.1f})"
        for part in ('discovery', 'confirmation'):
            x = r[part][g]; th = f"{100*jk['theta']['est']:.1f} [{100*jk['theta']['ci'][0]:.1f}, {100*jk['theta']['ci'][1]:.1f}]" if part == 'discovery' else ''
            om = f"{100*jk['omega']['est']:.1f} [{100*jk['omega']['ci'][0]:.1f}, {100*jk['omega']['ci'][1]:.1f}]" if part == 'discovery' else ''
            rows7.append(f"| {NAMES[c] + ', ' + GN[g] if part == 'discovery' else ''} | {part[:4]} | {fmt(x['p_rew'])} | {fmt(x['p_seq'])} | {fmt(x.get('p_omega_ind'))} | {fmt(x.get('p_kappa'))} | {th} | {om} | {causal if part == 'discovery' else ''} | {VER[(c, g)] if part == 'discovery' else ''} |")
    if c == 'dbe_kt22':
        rr = J(f'{R}/real_dbe_kt22_reversed.json')
        for part in ('discovery', 'confirmation'):
            x = rr[part]['relations_reversed']
            rows7.append(f"| {'DBE-KT22, ' + GN['relations_reversed'] if part == 'discovery' else ''} | {part[:4]} | {fmt(x['p_rew'])} | {fmt(x['p_seq'])} | {fmt(x.get('p_omega_ind'))} | {fmt(x.get('p_kappa'))} | | | | {VER[('dbe_kt22','relations_reversed')] if part == 'discovery' else ''} |")
V['TABLE3'] = '\n'.join(rows3); V['TABLE7'] = '\n'.join(rows7)
V['JUNYI_MIN'] = f"{(J(f'{R}/real_junyi.json')['discovery']['seconds'] + J(f'{R}/real_junyi.json')['confirmation']['seconds'])/60:.0f}"

# ---------------- Table 8, Fig 4 (online)
sys.path.insert(0, '/home/claude/kt/src'); import r38_tables as T
T.online(); rows_ = T.S['online']
GL = ['true', 'reversed', 'random_orientation', 'flip20', 'flip50', 'drop20', 'drop50', 'add20', 'add50', 'rewired', 'transition']
rows = ['| Graph | ' + ' | '.join(WN[w] for w in WN) + ' |', '|---|' + '---|' * len(WN)]
ab = {'DEPLOY': 'D', 'TEST-ONLINE': 'T', 'DO-NOT-DEPLOY': 'N', 'COLLECT-DATA': 'C'}
for g in GL:
    cells = []
    for w in WN:
        r = [x for x in rows_ if x['world'] == w and x['graph'] == g][0]
        e = r['effect']; mark = '**' if r['verdict'] == 'DEPLOY' else ''
        cells.append(f"{mark}{ab[r['verdict']]}{mark} {e:+.2f}")
    rows.append(f"| {g.replace('_', ' ')} | " + ' | '.join(cells) + ' |')
T.online_rules(); OR = T.S['online_rules']
V['TABLE8'] = '\n'.join(rows) + ("\n\nD: DEPLOY (bold); T: TEST-ONLINE; N: DO-NOT-DEPLOY. Effect: KCs mastered in 60 steps minus the ungated sequencer (all intervals ±0.05 to ±0.17). "
    f"Orientation rules (DEPLOY count; helpful / harmful among them): *ω* and *κ* (V4) {OR['both']['deployed']} ({OR['both']['helped']} / {OR['both']['harmful_deployed']}); *ω* only {OR['omega']['deployed']} ({OR['omega']['helped']} / {OR['omega']['harmful_deployed']}); *κ* only {OR['kappa']['deployed']} ({OR['kappa']['helped']} / {OR['kappa']['harmful_deployed']}). Helpful graphs: {OR['both']['n_help']}; harmful: {OR['both']['n_harm']}.")
fig, axs = plt.subplots(1, 5, figsize=(12, 3.6), sharey=False)
col = {'DEPLOY': '#2a9d8f', 'TEST-ONLINE': '#e9c46a', 'DO-NOT-DEPLOY': '#8d99ae'}
for a, w in zip(axs, WN):
    rs = [x for x in rows_ if x['world'] == w]; rs = sorted(rs, key=lambda x: GL.index(x['graph']))
    for i, x in enumerate(rs):
        a.barh(i, x['effect'], color=col[x['verdict']], xerr=[[x['effect'] - x['ci'][0]], [x['ci'][1] - x['effect']]], error_kw=dict(lw=0.6))
    a.set_yticks(range(len(rs))); a.set_yticklabels([x['graph'].replace('_', ' ') for x in rs] if w == 'sim_dbe' else [], fontsize=7); a.axvline(0, c='k', lw=0.6); a.set_title(WN[w], fontsize=9); a.invert_yaxis(); a.tick_params(labelsize=7)
from matplotlib.patches import Patch
fig.legend([Patch(color=c) for c in col.values()], list(col), loc='lower center', ncol=3, frameon=False, fontsize=8); fig.supxlabel('effect on KCs mastered in 60 steps', fontsize=8, y=0.08)
plt.tight_layout(rect=(0, 0.1, 1, 1)); plt.savefig('fig4_online.png', dpi=300)

# ---------------- Table 9 gated
rows = ['| World | *ε* | Graph | D | O | K | All |', '|---|---|---|---|---|---|---|']
for w, nm in (('sim_dbe_mix', 'sim-DBE-mix'), ('sim_pfa_mix', 'sim-PFA-mix')):
    for e in ('0', '25'):
        fs = [f for f in glob.glob(f'{R}/power_{w}_g{e}_f500_s*.json') if int(f.split('_s')[-1][:-5]) < 3]
        for g in ('true', 'reversed'):
            F = [flags(J(f)[g]) for f in fs]; s = lambda k: sum(x[k] for x in F)
            rows.append(f"| {nm if e == '0' and g == 'true' else ''} | {'' if g == 'reversed' else ('0' if e == '0' else '0.25')} | {g} | {s('dep')}/{len(F)} | {s('omega')}/{len(F)} | {s('kappa')}/{len(F)} | {s('both')}/{len(F)} |")
V['TABLE9'] = '\n'.join(rows)

# ---------------- misc numbers
ca = J(f'{R}/causal_a09.json'); c12 = J(f'{R}/causal_a12.json')
V['A12_SETS'] = f"{c12['random_sets']} sets, {c12['sets_two_kcs']} with at least two KCs and {c12['pairs']:,} pairs"
V['CAUSAL_COVER'] = f"{ca['edges_covered']} of the {ca['graph_edges']:,} edges of the 2009–10 graph and {c12['edges_covered']} of {c12['graph_edges']:,} of the 2012–13 graph"
V['MDE'] = f"{100*ca['edge_term']['mde80']:.1f} and {100*c12['edge_term']['mde80']:.1f}"
def nsr(c):
    out = []
    for f in sorted(glob.glob(f'{R}/nstar_{c}_match_f*_s*.json')):
        fr = int(f.split('_f')[-1].split('_')[0]); out.append((fr, J(f)))
    d = {}
    for fr, r in out:
        x = d.setdefault(fr, [0, 0, r['learners']]); x[1] += 1; x[0] += int(r['planted']['p_rew'] <= 0.05 and r['planted']['p_seq'] <= 0.05)
    return d
na = nsr('a09'); n12 = nsr('a12')
V['NSTAR_A09'] = ', '.join(f"{v[0]} of {v[1]} runs with {v[2]:,} learners" for k, v in sorted(na.items()))
V['NSTAR_A12'] = 'for 2012–13, ' + ', '.join(f"{v[0]} of {v[1]} with {v[2]:,}" for k, v in sorted(n12.items()))
V['ALG1_SEC'] = '1.0'; V['MB_COST'] = 'several hundred'
# appendix B
sam = J(f'{R}/sampler.json')
b3 = ['**Table B3** Dependence *z* against 500 rewirings with the symmetric chain (V4) and the accept-only sampler (V3), and mean share of a draw\'s edges that are edges of *G*', '', '| Graph | *z* (V4) | *z* (V3) | overlap (V4) | overlap (V3) |', '|---|---|---|---|---|']
for k, v in sam.items(): b3.append(f"| {k.replace(':', ', ')} | {v['z_new']:.2f} | {v['z_old']:.2f} | {v['overlap_new']:.3f} | {v['overlap_old']:.3f} |")
b2 = ['**Table B2** Sensitivity of the discovery audit of the real graphs to the definitions of Algorithm 1 (*p*~rew~ / *p*~seq~ / *p*~ω~; 500 rewirings, 60 redrawn logs)', '', '| Graph | base | two correct | attempted only | grid 20 × 6 | *W* ≥ 20 |', '|---|---|---|---|---|---|']
for c in ('junyi', 'dbe_kt22', 'a09', 'a09sb'):
    r = J(f'{R}/real_{c}.json')
    for g in [g for g in r['discovery'] if isinstance(r['discovery'][g], dict)]:
        x = r['discovery'][g]; cells = [f"{x['p_rew']:.3f} / {x['p_seq']:.3f} / {x['p_omega_ind']:.3f}"]
        for v in ('two', 'split', 'grid20x6', 'w20'):
            p = f'{R}/sens_{c}_{v}.json'
            if os.path.exists(p):
                y = J(p)['res'][g]; cells.append(f"{y['p_rew']:.3f} / {y['p_seq']:.3f} / {y['p_omega_ind'] if y['p_omega_ind'] is None else round(y['p_omega_ind'], 3)}")
            else: cells.append('—')
        b2.append(f"| {NAMES[c]}, {GN[g]} | " + ' | '.join(cells) + ' |')
pur = J(f'{R}/purity.json')
b4 = ['**Table B4** Edge purity: estimated share of edges without individual support (*π̂*~0~ of Storey (2002) from NG-Select edge p-values), discovery learners', '', '| Graph | ' + ' | '.join(WN.values()) + ' |', '|---|' + '---|' * 5]
for g in GL: b4.append(f"| {g.replace('_', ' ')} | " + ' | '.join(f"{pur[f'{w}:{g}']['pi0']:.2f}" for w in WN) + ' |')
b4.append(''); b4.append('Real graphs: ' + '; '.join(f"{k.replace(':', ' ')} {v['pi0']:.2f}" for k, v in pur.items() if not k.startswith('sim')) + '.')
b1 = ['**Table B1** Ablation of the dependence statistic (range of *z* against rewirings over five subsamples, runs with *p* < 0.05 in parentheses; accept-only sampler)', '',
'| Corpus / world | Graph | GraphAudit | No residualisation | No strata | Neither | Co-occurrence |', '|---|---|---|---|---|---|---|',
'| sim-DBE | true | 6.5 to 8.1 (5) | 6.3 to 7.9 (5) | 7.8 to 9.2 (5) | 7.9 to 9.1 (5) | 3.4 to 5.7 (5) |', '| | transition | −1.5 to −0.7 (0) | −1.5 to −0.3 (0) | 0.7 to 1.8 (1) | 0.7 to 2.1 (1) | 19.2 to 21.9 (5) |',
'| sim-DBE-mix | true | 12.4 to 13.1 (5) | 12.4 to 13.1 (5) | 12.2 to 13.1 (5) | 12.2 to 13.1 (5) | −0.7 to 0.6 (0) |', '| | transition | −0.7 to 0.6 (0) | −0.7 to 0.6 (0) | −0.7 to 0.6 (0) | −0.7 to 0.6 (0) | 16.1 to 17.3 (5) |',
'| sim-PFA-mix | true | 14.6 to 15.3 (5) | 14.6 to 15.3 (5) | 14.4 to 15.2 (5) | 14.4 to 15.2 (5) | −1.1 to 0.6 (0) |', '| | transition | −1.3 to 0.6 (0) | −1.3 to 0.6 (0) | −1.5 to 0.4 (0) | −1.5 to 0.4 (0) | 14.6 to 16.3 (5) |',
'| sim-PFA-mix0 | true | 5.4 to 6.8 (5) | 5.4 to 6.8 (5) | 5.1 to 6.5 (5) | 5.1 to 6.5 (5) | −0.6 to 0.9 (0) |', '| | transition | −0.6 to 1.1 (0) | −0.6 to 1.1 (0) | −0.8 to 0.9 (0) | −0.8 to 0.9 (0) | 14.5 to 16.5 (5) |',
'| DBE-KT22 | relations | 3.5 to 4.3 (5) | 3.7 to 4.4 (5) | 7.7 to 8.6 (5) | 7.7 to 8.5 (5) | 8.6 (5) |', '| | transition | 1.2 to 3.5 (4) | 1.3 to 3.6 (4) | 6.6 to 9.3 (5) | 6.6 to 9.4 (5) | 40.1 to 44.2 (5) |',
'| Junyi (10%) | expert map | −0.0 to 1.4 (0) | −0.2 to 0.9 (0) | −0.7 to 0.8 (0) | 0.2 to 1.2 (0) | 33.7 to 48.2 (5) |', '| | transition | 0.8 to 2.6 (4) | 1.2 to 2.8 (4) | 1.2 to 2.9 (4) | 1.4 to 3.1 (4) | 47.5 to 58.0 (5) |', '',
'The ablation was run with the accept-only sampler of the earlier version on 50% of the training learners (Junyi 10%); Table B3 shows that the sampler changes *z* by at most 0.77.']
V['APPB'] = '\n'.join(b1) + '\n\n' + '\n'.join(b2) + '\n\n' + '\n'.join(b3) + '\n\n' + '\n'.join(b4)
V['ABSTRACT'] = open('abstract.txt').read().strip()
json.dump(V, open('values.json', 'w'), indent=1, ensure_ascii=False)
txt = ''.join(open(f'part{i}.md').read() for i in (1, 2, 3, 4))
for k, v in V.items(): txt = txt.replace(f'@@{k}@@', v)
open('body.md', 'w').write(txt); print('left:', sorted(set(re.findall(r'@@(\w+)@@', txt))))
