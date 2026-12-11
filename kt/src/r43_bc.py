"""Release 29: Besag-Clifford exact rewired p-value for the ASSISTments 2009-10 transition-built graph (discovery
learners), same procedure as r42_bc.py. Output appended to results_r43/besag_clifford_a09.json.  Usage: python r43_bc.py"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_core as C, r38_exp as E, r42_bc as BC
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tr, _, G, K = E.corpus('a09')
r = BC.compare('ASSISTments 2009-10 transition', G['transition'], C.Log(tr, K))
json.dump([r], open(f'{ROOT}/results_r43/besag_clifford_a09.json', 'w'), indent=1)
