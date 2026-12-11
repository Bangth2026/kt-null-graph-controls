"""Release 28 (ESWA V9): exact rewired p-values by the parallel construction of Besag and Clifford (1989).

The symmetric chain of Lemma 1 is reversible with respect to the uniform law on D(G). Running it s steps from G to a
hidden state H*, and then s steps from H* independently M times, makes G, H_1, ..., H_M exchangeable under H0, so the
rank p-value is exact for any s and M. This script compares that p-value (and z) with the one used in every audit of
the paper (each H_i drawn by s steps from G) on the real graphs whose corpora ship with the release and on the true
graphs of the simulated worlds, discovery learners.

Usage: python r42_bc.py
"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C, r38_exp as E, r41_xes as X

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{ROOT}/results_r42'
M = 500


def zp(obs, nv):
    z = (obs - nv.mean()) / nv.std(ddof=1); p = (1 + (nv >= obs).sum()) / (1 + len(nv)); return float(z), float(p)


def compare(name, G, log):
    T, W = C.edge_stats(log)[:2]
    s, d = np.nonzero(G > 0); steps = 20 * len(s)
    H_cur = [np.flatnonzero(C.rewire(G, 7000 + r).ravel()) for r in range(M)]
    Hstar = C.rewire(G, 424242)
    H_bc = [np.flatnonzero(C.rewire(Hstar, 7000 + r).ravel()) for r in range(M)]
    o, n1, _ = C.graph_scores(G, T, W, H_cur); z1, p1 = zp(o, n1)
    _, n2, _ = C.graph_scores(G, T, W, H_bc); z2, p2 = zp(o, n2)
    r = dict(graph=name, edges=int(len(s)), z_current=z1, p_current=p1, z_besag_clifford=z2, p_besag_clifford=p2)
    print(r, flush=True); return r


def main():
    out = []
    tr, _, G, K = E.corpus('dbe_kt22'); lg = C.Log(tr, K)
    for g in ('relations', 'transition'): out.append(compare(f'DBE-KT22 {g}', G[g], lg))
    tr, _, G, K = X.corpus(); lg = C.Log(tr, K)
    for g in ('hierarchy', 'transition'): out.append(compare(f'XES3G5M {g}', G[g], lg))
    for w in ('sim_dbe', 'sim_dbe_mix', 'sim_pfa_mix', 'sim_pfa_mix0', 'sim_kss'):
        tr, _, G, K = E.corpus(w) if w != 'sim_kss' else (None, None, None, None)
        if w == 'sim_kss': continue
        out.append(compare(f'{w} true', G['true'], C.Log(tr, K)))
    json.dump(out, open(f'{OUT}/besag_clifford.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
