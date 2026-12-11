"""Release 30: rebuild every simulated world (sim_kss and the ten held-out worlds) from the archived file
graphs_r20/sim_dbe_world.npz, then check that chunk 0 of the KSS logs of release 28 is reproduced exactly.
Usage: KT_ROOT=<dir> python rebuild_worlds.py   (copies graphs_r20/sim_dbe_world.npz and sim_dbe_true.json into $KT_ROOT/data first;
       sim_dbe.parquet only supplies KC names, which a stub with names k0..k58 replaces)
"""
import sys, os, time, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/repo/kt/src')
import r38_online as O, r20_sim as S, r40_worlds as TW, r25_sim as P
W = S.load_world('sim_dbe'); K=W['K']; rng=np.random.default_rng(10)
d=np.sort(rng.integers(0,6,K)); diff=np.zeros(K); diff[W['order']]=d
np.savez_compressed(f'{S.DATA}/sim_kss_world.npz', **{k: W[k] for k in ('A','g','s','l','pi','order','rank')}, kss_diff=diff)
base=W
for seed in TW.SEEDS:
    A=P.matched_graph(base, seed=seed)
    for fam in TW.FAMILIES:
        w=f'test_{fam}_{seed}'; Wd=dict(base); Wd['A']=A; Wd['kss_diff']=diff
        np.savez_compressed(f'{S.DATA}/{w}_world.npz', **{k: Wd[k] for k in ('A','g','s','l','pi','order','rank','kss_diff')})
# verify chunk 0 of r42 (first 400 learners only to save time)
W = TW.load_world('test_kss_3101'); n=400; t=time.time()
L = TW.learners('test_kss_3101', W, 4000, 6161); Q=np.zeros((4000,200),int); Y=np.zeros((4000,200),int)
for s in range(200):
    ch=L.walk_choice(); Q[:,s]=ch; Y[:,s]=L.step(ch, walk=True)
print('gen 4000 secs', round(time.time()-t))
a=pd.read_parquet('/home/claude/repo/kt/results_r42/kss_chunk0.parquet')
print('kc identical', np.array_equal(a.kc.values, Q.ravel()), 'correct identical', np.array_equal(a.correct.values, Y.ravel()))
