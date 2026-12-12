# GraphAudit (release 21)

Model-free audit of a concept graph against a learner log. Scripts in `kt/src`:

| Script | What it does |
|---|---|
| `r35_ngselect.py` | Algorithm 1 (stratified Mantel–Haenszel edge statistic), Algorithm 2 (graph-level test against degree-preserving rewirings), Algorithm 3 (NG-Select, BH edge filter) |
| `r35_seqnull.py` | Algorithm 2b: sequence-preserving answer null (answers redrawn from an additive logistic model on the real KC sequences) |
| `r35_graphlevel.py` | graph-level test of the transition-built and authored/true graphs per corpus, fraction and subsample (power curves) |
| `r35_planted.py` | audit of corpus-matched controls with planted effects and of orientation variants |
| `r35_ablation.py` | ablation: no stratification, no residualisation, co-occurrence auditor |
| `r35_recovery.py` | edge-level recovery in simulated worlds (NG-Select vs transition support, unstratified gap, stratified statistic) |
| `r35_real.py` | edge-level analysis on Junyi and DBE-KT22 |
| `r35_assist.py` | graph-level test on ASSISTments 2009–10 / 2012–13 with the causal edge term of `r34_robust.py` |
| `r35_tables.py` | builds every table of the article from `results_r35/*.json` |

Results of every run are in `kt/results_r35/`. Typical cost on Junyi (385,766 training answers, 691 KCs): statistic 7.6 s, graph-level test with 500 rewirings 19.6 s, NG-Select 7.5 s, sequence null with 20 redraws about 3 min (one CPU core).

# GraphAudit 2 (release 24, ESWA revision V4)

| Script | What it does |
|---|---|
| `ga_core.py` | compiled Algorithm 1 (with mastery / comparison-group / grid / weight options), symmetric swap-and-triangle rewiring chain (uniform on the reachable class), Monte Carlo p-values, sequence null (Eq. 3), orientation tests ω (vs sequence null) and κ (Eq. 4, vs symmetric-dependence null, Algorithm 5), grouped jackknife, verdict rule |
| `r38_exp.py` | power curves, corpus-matched controls, new negative controls (forget, slopes, bkt, sym), real audits (discovery/confirmation), sensitivity, POKS/IITA baselines, ASSISTments n*, sampler comparison |
| `r38_online.py` | KSS world (EduSim learner), logs under graph gating, online study with 11 candidate graphs per world |
| `r38_causal.py` | causal tier with training-only graphs, SE and MDE |
| `r38_purity.py`, `r38_ngsel.py`, `r38_dberev.py` | edge purity, NG-Select BH vs BY, reversed DBE-KT22 relations |
| `r38_tables.py`, `r38_build_tables.py` | aggregation; tables and figures of Manuscript V4 |
| `ga_eq4_progress.py` | variant of Eq. (4) with progress covariates, tested and not used |

Job lists: `kt/jobs_r38_*.txt` (run with `src/r38_runq.sh` / `src/r38_runq2.sh`). Results: `kt/results_r38/`. Data are rebuilt as in release 12+ (`prep_r20.py dbe`, `prep_junyi_lowmem.py`, simulated worlds, `r27_cmpc.py`, `r26_papfa.py`, `r28_bktgen.py`, `r29_bktcal.py`, `r30_orient_data.py`); the regenerated Junyi linear control has alpha_match = 2.22 (2.27 in release 12).

# Release 25 (ESWA revision V6): decision benchmark on the release-24 audits

| Script | What it does |
|---|---|
| `r39_benchmark.py` | 218 audits with a known correct decision (55 online-study graphs, 94 corpus-matched control cases, 69 transition-built graphs on real KC sequences without a prerequisite effect); five decision rules applied with Algorithm 6 (discovery and confirmation logs); MCC with cluster-bootstrap intervals, exact McNemar tests, per-test level 0.01/0.05/0.10, POKS and IITA on single logs |

No new audit is run: the script reads `kt/results_r38/`. Output: `kt/results_r39/benchmark.json`, `benchmark_stdout.txt`. Run: `python kt/src/r39_benchmark.py`.

# Release 26 (ESWA V7): pre-registered claim benchmark on held-out worlds

| Script | What it does |
|---|---|
| `r40_worlds.py build` | ten held-out worlds (two new true graphs x five learner families), new random streams |
| `r40_repair.py auditorig/looporig <world>` | release-24 audit (discovery, confirmation) and gating effects of the 11 candidates of a test world |
| `r40_repair.py edges/loopgrid <world>` | development of edge-level repair (negative result, Appendix F) |
| `r40_claims.py`, `r40_claims.py combined` | claim-level benchmark: 55 development + 110 held-out + 163 real-sequence cases; `results_r40/claims.json`, `claims_combined.json` |

Pre-registration: `kt/prereg/r40_claim_benchmark.json` (commit fccd6bb, before any test world existed). Data for the test worlds are rebuilt from DBE-KT22 (`prep_r20.py dbe`) and `r20_sim.py`, `r22_sim.py`, `r25_sim.py`, `r33_sim0.py`, `r38_online.py kss`.

# Release 27 (ESWA V8): XES3G5M, second pre-registered held-out test on real KC sequences

| Script | What it does |
|---|---|
| `r41_xes.py real` | audit of the XES3G5M expert routes (sibling graph) and transition-built graph, discovery and confirmation |
| `r41_xes.py ctl <family> <sub>` | real-sequence controls: forward effect (strong, fitted) and four negative families |
| `r41_analyse.py` | registered analysis (`results_r41/summary.json`) |
| `r41_combined.py` | claim benchmark with the 45 XES3G5M cases added (373 cases, `results_r41/combined.json`) |

Pre-registration: `kt/prereg/r41_xes.json` (commit 6cee465, before any XES3G5M audit). Data: XES3G5M official release (github.com/ai4ed/XES3G5M); `data/xes3g5m.parquet` is rebuilt from `kc_level/train_valid_sequences.csv` as described in the pre-registration.

## Release 28 (ESWA V9): third held-out test, orientation diagnostics, KSS power, exact rewired p-values

- Pre-registration `kt/prereg/r42_orientation.json` (commit 93f7ad0), pushed before any registered run.
- `src/r42_heldout3.py`: answers redrawn on the real KC sequences of the ASSISTments 2009-10 skill builder and XES3G5M,
  mined graph of 100 transitions, forward and symmetric dependence in share and count form (160 cases).
  All three hypotheses held: GraphAudit 0/120 false and 40/40 true certifications; omega rule 22/80 symmetric cases
  certified (McNemar 22:0, p = 2.4e-7).
- `src/r42_combined.py`: 533-case benchmark; held-out tests pooled: GraphAudit 1/210 false certifications.
- `src/ga_kappa2.py`: count-form and progress-adjusted kappa (diagnostics only, not part of any rule).
- `src/r42_kss.py`: KSS world with 16,000 fresh learners (power of the dependence tier).
- `src/r42_bc.py` and `ga_core.rewirings(exact=True)`: Besag-Clifford parallel construction; default unchanged.

## Release 29 (ESWA V10): fourth held-out test (links against practice order, fitted strength), causal per-pair robustness

- Pre-registration `kt/prereg/r43_heldout4.json` (commit 50b0edb), pushed before any registered run.
- `src/r43_heldout4.py prep | fitted | run | analyse`: XES3G5M rebuilt from the public Hugging Face copy
  (Atomi/XES3G5M_interaction_sequences; 6,000 learners, 704 KCs); mined graph M of 100 transitions; forward-only
  effects along M' (against practice order; share and count form, lambda_f = 2) and along M or M' at the fitted strength
  0.32. 160 cases. H4: GraphAudit certified 0/80 false claims; H5: 40/40 strong against-practice true claims; H6: 37/40
  at the fitted strength. Output `results_r43/heldout4.json`.
- `src/r43_combined.py`: 693-case benchmark; four held-out tests pooled: GraphAudit 1/290 false certifications.
- `src/r43_causal.py`: per-pair estimates of the ASSISTments 2009-10 causal tier (`results_r43/causal_pairs_a09.csv`)
  and robustness of Delta_int (`results_r43/causal_robust_a09.json`). Needs the public non-skill-builder 2009-10 file.
- `src/r43_bc.py`: Besag-Clifford exact rewired p-value for the ASSISTments 2009-10 transition-built graph.
- `src/r43_fig.py`: Fig. 4 of the manuscript.
- Not run (registered secondary): three further 16,000-learner KSS logs; the KSS world file needs the DBE-KT22 release.

## Release 30 (ESWA V11)

| Script | What it does |
|---|---|
| `r45_absence.py` | Algorithm 6: decisive sample size (REJECTED when theta_hat + 1.645 SE < theta_min, else COLLECT-DATA with n_hat) |
| `r45_heldout5.py pilot/follow/reference/analyse` | fifth held-out test, pre-registered in `prereg/r45_heldout5.json` (commit 0ad3dd2); results in `results_r45/` |
| `r43_kss.py gen/audit/analyse` | the three 16,000-learner KSS logs registered with the fourth test; results in `results_r44/` |
| `rebuild_worlds.py` | rebuilds every simulated world from `graphs_r20/sim_dbe_world.npz`; regenerated KSS chunk 0 equals the archived one |
| `prep_xes_official.py`, `r45_xes_official.py` | XES3G5M rebuilt from the official release archive (SHA-256 62d145bd...5072f73) and the main audit on it (`results_r45/real_xes_official.json`) |

## Release 31 (ESWA V12): re-analysis of the fifth test and Algorithm 6 on real answers

No registered result changes. Both analyses below were added after the fifth held-out test and are not registered.

| Script | What it does |
|---|---|
| `r46_reanalyse5.py` | From `results_r45/heldout5_cases.csv`: theta_min sensitivity (Supplementary S14.2; reproduces Table 9 and every registered n_hat), decisions by generator label, the t(19)-quantile variant of Algorithm 6, and the pilot-reference agreement (S14.5). Output `results_r46/reanalyse5.json` |
| `r46_real_absence.py prep / run a09sb / run xeshf / analyse` | Algorithm 6 on real answers (S15): ASSISTments skill builder (archived frame) and XES3G5M (Hugging Face copy, train split SHA-256 0be9cb7fed2951ac28ecc0410df3fd075489cdddcafeb3f809fcd4cba817485d), mined graph M, its reversal and 20 rewirings, disjoint 500-learner pilots. Output `results_r46/real_absence*.json`, `real_absence_cases.csv`. The XES3G5M frame (`results_r46/xeshf.parquet`) is rebuilt by `prep` and not committed |

## Release 32 (ESWA V13): BLIM state count and probability of rejection

No audit is re-run and no registered result changes.

| Script | What it does |
|---|---|
| `r47_blim_states.py` | Counts the knowledge states BLIM would parametrise for the 50 DBE-KT22 relations: downsets of the partial order they generate on the 59 KCs, each relation oriented from the KC that discovery learners meet first, as in the audit. Needs `data/dbe_kt22.parquet` and `data/dbe_kt22_expert.json` (`prep_r20.py dbe`). Result: 118,340,925,696,000 states (15 components, largest 11 KCs, 6 free KCs); `results_r47/blim_states.json` (main Section 2.3, Supplementary S3) |
| `r47_reject_prob.py` | Main Eq. (6), Pr(REJECTED given theta) = Phi((theta_min - theta)/SE - z_0.95), with the full-log standard errors of the skill-builder mined graph and its reversal from `results_r46/real_absence_a09sb.json`; `results_r47/reject_prob.json` (main Section 6.6, Supplementary S15) |

## Release 33 (ESWA V14): Algorithm 6S, two looks at level alpha (post hoc, not registered)

| Script | What it does |
|---|---|
| `r48_sequential.py` | Algorithm 6S on the released per-case table of the fifth test (`results_r45/heldout5_cases.csv` and the follow-up result files): alpha/2 at the pilot, pooled pilot and follow-up learners at the second look, second bound from the correlation SE_pooled/SE_pilot (Lan-DeMets error spending). Also the level of two looks without adjustment and a Monte Carlo check at theta = theta_min (0.050 for 6S, 0.097 for the registered protocol). Output `results_r48/sequential.json`, `sequential_cases.csv` |
| `r48_followup.py` | The three pilot cases that 6S sends to a second look had no follow-up log. Regenerates their pilots from the rebuilt worlds (identical to the archived estimates), draws follow-up logs as the protocol does (seed 46000 + 10w + p, min(n_hat, 16000) learners) and applies 6S. Needs the worlds rebuilt by `rebuild_worlds.py`. Output `results_r48/followup_withheld.json`; `results_r45` is not touched |

## Release 34 (ESWA V15): Algorithm 7 (sequential audit) and the sixth held-out test

| Script | What it does |
|---|---|
| `r49_seqaudit.py` | Algorithm 7: up to three looks, stages pooled with inverse-variance weights, error-spending boundaries (alpha/2, alpha/4, alpha/4) for DEPENDENCE and for REJECTED (below theta_min), next stage planned from Eq. (5). `level_check()` gives the Monte Carlo levels (0.039 and 0.049; repeated fixed-level rules 0.097 and 0.098). Registered at commit 83efe5d |
| `r49_heldout6.py run <w> <p> / analyse` | Sixth held-out test (prereg/r49_heldout6.json): 90 new pilots, stage logs with seeds 48000-50999, Algorithm 7 against the registered two-look rule on the same logs. Output `results_r49/h6_*.json`, `heldout6_cases.csv`, `heldout6_summary.json`. H10, H11 and H12 held |
| `r49_level_quartiles.py` | Level of the two-look rule at the minimum, quartiles and maximum of the correlations observed in the fifth test (Supplementary S16) |

| `r50_levels.py composition / adaptive / replay / finite / normal` | Release 35 (ESWA V16), simulations only, no registered result changes (Supplementary S18): level of Algorithm 7 alone vs. after a fixed-level first test (0.048 vs 0.071 for DEPENDENCE; 0.039 vs 0.063 for REJECTED after Algorithm 6); levels with stage sizes planned from the data for the 90 cases of the sixth test; registered vs next-boundary planning; jackknife-SE scenarios and t quantiles (`look_t`, release option); normal approximation of the rewired p-value on 319 archived stage audits. Algorithm 5 now takes the mode (single log / sequential) as an input fixed before the pilot is read |

## Release 36 (ESWA V17): jackknife SE on real pilots; t quantile as the default rejection boundary

Not registered; no registered decision is overwritten (`r45_absence.py` and `r49_seqaudit.py` still reproduce every registered table).

| Script | What it does |
|---|---|
| `r51_tdefault.py inflation` | Ratio of the grouped-jackknife SE to the spread of theta_hat across disjoint 500-learner pilots, pooled over graphs: skill builder 1.13 (95% 0.93-1.42), XES3G5M 1.09 (0.97-1.24), fifth held-out test 1.27. The "1.5" of V16 was a median of per-graph ratios over three pilots, biased upward by about 1.2 |
| `r51_tdefault.py levels` | Level of REJECTED at theta_min for Algorithm 6 (exact) and Algorithm 7 (90 cases of the sixth test, 20,000 draws each), normal vs t quantiles, SE/spread 0.93-1.5. Unbiased SE: normal 0.058 / 0.059, t 0.050 / 0.049 |
| `r51_tdefault.py recheck` | Every registered rejection re-decided with t quantiles: fifth test none of 15 + 13 changes; S15 pilots 60 instead of 69 rejections of rewirings, full logs unchanged; sixth test 1 of 29 moves to look 2; Eq. (6) under the t boundary |
| `KT_ROOT=<rebuilt worlds> r51_tdefault.py continue` | The postponed sixth-test case (test_pfa0_3101, pilot 1, rewired, DEP-) continued as the protocol prescribes: pilot reproduced exactly, 598 further learners (seed 49000 + 10w + p), REJECTED at look 2 |
| `graphaudit_reject.py` | Release defaults: `algorithm6(...)` and `algorithm7_look(...)` with t quantiles (19 and 19k degrees of freedom); `quantile='normal'` restores the registered rules |

Outputs: `kt/results_r51/inflation.json`, `levels.json`, `recheck.json`, `continued.json`.

## Release 37 (ESWA V18): calibrating the jackknife SE on the log itself

Not registered; no registered result changes.

| Script | What it does |
|---|---|
| `graphaudit_reject.py` | `se_ratio(theta_hat, se)` estimates the ratio f of the jackknife SE to the spread of theta_hat from disjoint pilots of one log; `algorithm6(..., f=)` and `algorithm7_look(..., f=)` divide the SE by f when f < 1 (never shrink it) |
| `r52_calibrate.py` | Level of REJECTED (Algorithm 6, t boundary) at theta_min with and without calibration, 22 graphs on 3, 5 or 8 pilots, 400,000 draws per cell: f = 0.93 gives 0.062 without and 0.049 with calibration (3 pilots); unchanged for f >= 1.1; cost at f = 1: level 0.044, power 0.61 to 0.58. Eq. (5) with t quantiles: n_hat x 1.085. Output `kt/results_r52/calibration.json` |

Tables 9 and 10 of the article follow the registered normal rules (`r45_absence.py`, `r49_seqaudit.py`); the release default (t quantiles, optional calibration) is `graphaudit_reject.py`, and `r51_tdefault.py recheck` / `continue` re-decide every registered rejection with it.

