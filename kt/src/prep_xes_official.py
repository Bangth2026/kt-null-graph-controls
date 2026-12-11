"""Release 30: deterministic rebuild of XES3G5M from the official release archive (Google Drive file of
github.com/ai4ed/XES3G5M, SHA-256 62d145bd995248f78726a0b6ab69612cf418e3118d0fe01bfe6f4c61b5072f73), for readers who
want to reproduce the audits of the XES3G5M routes without the copy used in releases 27-28, which was built in a
workspace that no longer exists and cannot be rebuilt byte for byte.

Rules: kc_level/train_valid_sequences.csv; first window (first row) of each learner; rows with selectmask = 1 and
is_repeat = 0 (one row per answered question, its first KC); learners with at least 15 answers; 6,000 learners drawn
with numpy default_rng(2026) from the learner identifiers as strings; KCs re-indexed in string order.
The route tree: metadata/questions.json kc_routes; a leaf KC's parent is its route without the last step.

Usage: python prep_xes_official.py <release dir> <out dir>     writes xes3g5m.parquet and xes3g5m_hierarchy.json
"""
import sys, json, hashlib, numpy as np, pandas as pd


def main(src, out):
    d = pd.read_csv(f'{src}/kc_level/train_valid_sequences.csv').groupby('uid', sort=False).head(1); rows = []
    for uid, cs, rs, sm, rp in zip(d.uid, d.concepts, d.responses, d.selectmasks, d.is_repeat):
        cs = np.array(cs.split(','), int); rs = np.array(rs.split(','), int); sm = np.array(sm.split(','), int); rp = np.array(rp.split(','), int)
        k = (sm == 1) & (rp == 0) & (cs >= 0) & (rs >= 0)
        rows.append(pd.DataFrame({'user': str(uid), 'kc': cs[k], 'correct': rs[k], 'order': np.arange(len(cs))[k]}))
    x = pd.concat(rows, ignore_index=True); x['correct'] = x.correct.clip(0, 1); x = x.sort_values(['user', 'order'], kind='stable')
    n = x.groupby('user').size(); keep = n[n >= 15].index
    keep = np.random.default_rng(2026).choice(np.array(keep), 6000, replace=False)
    x = x[x.user.isin(set(keep))].copy(); kcs = sorted(x.kc.astype(str).unique()); kmap = {k: i for i, k in enumerate(kcs)}
    x['kc_name'] = x.kc.astype(str); x['kc'] = x.kc_name.map(kmap)
    x = x[['user', 'kc', 'kc_name', 'correct', 'order']].reset_index(drop=True); x.to_parquet(f'{out}/xes3g5m.parquet')
    m = json.load(open(f'{src}/metadata/kc_routes_map.json')); q = json.load(open(f'{src}/metadata/questions.json'))
    ids = {}
    for i, t in m.items(): ids.setdefault(t, []).append(i)
    lp = {}
    for v in q.values():
        for r in v['kc_routes']:
            s = r.split('----'); parent = '----'.join(s[:-1])
            for cid in ids.get(s[-1], []):
                if cid in kmap: lp.setdefault(kmap[cid], parent)
    json.dump({'leaf_parent': {str(k): p for k, p in sorted(lp.items())}}, open(f'{out}/xes3g5m_hierarchy.json', 'w'), ensure_ascii=False)
    h = hashlib.sha256(open(f'{out}/xes3g5m.parquet', 'rb').read()).hexdigest()
    print('learners', x.user.nunique(), 'answers', len(x), 'KCs', len(kcs), 'leaves with parent', len(lp), 'parents', len(set(lp.values())), 'sha256', h)


if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
