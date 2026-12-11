"""Release 29: Fig. 4 of the V10 manuscript (claim benchmark) from results_r43/combined.json."""
import os, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(f'{ROOT}/results_r43/combined.json'))
rules = list(d['all'].keys()); labels = ['Rewired only', '+ sequence null', '+ ω', '+ κ', 'GraphAudit']
f = lambda x: np.log1p(np.asarray(x, float))
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw=dict(width_ratios=[1.05, 1]))
cols = {'heldout_all': '#2a7fdf', 'all': '#f07733'}
nneg = {g: d[g]['GraphAudit']['fp'] + d[g]['GraphAudit']['tn'] for g in cols}
names = {'heldout_all': f'Held-out tests ({nneg["heldout_all"]} false claims)', 'all': f'All cases ({nneg["all"]} false claims)'}
for j, g in enumerate(cols):
    for i, r in enumerate(rules):
        R = d[g][r]; y = len(rules) - 1 - i + (0.17 if j == 0 else -0.17)
        p = 100 * R['false_certification']; lo, hi = [100 * v for v in R['false_certification_ci']]
        a.errorbar(f(p), y, xerr=[[f(p) - f(lo)], [f(hi) - f(p)]], fmt='o', color=cols[g], capsize=4, ms=8, lw=2, label=names[g] if i == 0 else None)
ticks = [0, 1, 2, 5, 10, 20, 50, 100]
a.set_xticks(f(ticks)); a.set_xticklabels(ticks); a.axvline(f(5), ls='--', color='0.4')
for t in ticks: a.axvline(f(t), color='0.9', lw=1, zorder=0)
a.set_yticks(range(len(rules))); a.set_yticklabels(labels[::-1]); a.set_xlabel('False-certification rate, % (95% CI)')
a.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
pos = d['all']['GraphAudit']['positives']
for i, r in enumerate(rules):
    tp = d['all'][r]['tp']; y = len(rules) - 1 - i
    b.barh(y, tp, color='#2a7fdf', height=0.55, label='certified' if i == 0 else None)
    b.barh(y, pos - tp, left=tp + 1, color='#f07733', height=0.5, label='missed' if i == 0 else None)
    b.text(tp / 2, y, str(tp), color='white', ha='center', va='center'); b.text(tp + 1 + (pos - tp) / 2, y, str(pos - tp), color='white', ha='center', va='center')
b.set_yticks(range(len(rules))); b.set_yticklabels(labels[::-1]); b.set_xlabel(f'Graphs with true claims (all {pos} cases)')
b.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(f'{ROOT}/results_r43/fig5_benchmark.png', dpi=250); print('ok')
