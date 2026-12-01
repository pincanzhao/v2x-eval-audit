# Expected results

Every number below is copied from the log of the run that produced the paper's value.
AP values are fractions (multiply by 100 for the paper's percentage points). "Gain" is the
difference in AP points; "relative gain" is (AP with the roadside unit - AP without) / AP without.

Re-training will not give bit-identical numbers: neither training script sets a global random seed.
Two independent runs of the same V2X-ViT configuration on the official V2X-Real protocol gave
40.3 and 39.0 mAP@0.5, so expect differences of the order of one point after re-training.
Evaluating our original checkpoints with this repository reproduces the logged values to within
0.001 AP; see "Verification" in the README.

## Finding 1: V2X-Sim (simulation)

Model: `configs/coalign/v2xsim_baseline_posenoise.yaml` (trained with 0.2 m / 0.2 deg pose noise on
vehicles, roadside pose clean), best-validation checkpoint (epoch 25). Data: validation split
(500 frames), no pose noise at test time, unless stated otherwise.

| Paper item | Paper | Logged AP@0.5 | Logged AP@0.7 | Script |
|---|---|---|---|---|
| Table 1: all agents | 94.8 | 0.948 | 0.848 | `scripts/v2xsim/agent_ablation.py` |
| Table 1: without roadside unit | 94.7 | 0.947 | 0.844 | same |
| Table 1: ego vehicle only | 88.4 | 0.884 | 0.812 | same |
| Objects >= 30 m: all / no RSU / ego only | 0.1 -> 1.2 gain | 0.706 / 0.694 / 0.675 | 0.602 / 0.586 / 0.579 | same |
| Objects < 30 m: all / no RSU / ego only | | 0.976 / 0.976 / 0.907 | 0.880 / 0.877 / 0.842 | same |
| Table 1: one partner corrupted | 94.1 | 0.941 | 0.842 | `scripts/v2xsim/adversarial_partner.py` |
| Table 1: corrupted partner removed (oracle) | 93.9 | 0.939 | 0.839 | same |
| Table 1: trust gate, roadside-anchored | 81.5 | 0.815 | 0.718 | same |
| Table 1: trust gate, ego-anchored | 73.7 | 0.737 | 0.662 | same |

Trust-score AUROC (`scripts/v2xsim/trust_auroc.py`; 200 frames, 450 candidate agents, 200 attackers):

| ego degradation (normalised shift) | 0.00 | 0.10 | 0.25 | 0.50 |
|---|---|---|---|---|
| ego-anchored | 0.685 | 0.678 | 0.651 | 0.654 |
| roadside-anchored | 0.785 | 0.785 | 0.785 | 0.785 |

Visibility analysis (`scripts/v2xsim/visibility_share.py`, geometry only, first 150 validation frames),
medians over frames: roadside-only share of LiDAR-occupied 3D voxels 0.228, of occupied BEV cells
0.253, of ground-truth object footprint cells 0.058 (paper: 23 to 25% and 5.8%).

Figure 1 (`opencood/tools/inference_w_noise.py` after patch 02; TEST split, 2,500 frames;
reference files in `results/v2xsim_pose_sweep/`), AP@0.5:

| pose noise std (m, deg) | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| baseline (pose-noise-trained) | 0.898 | 0.891 | 0.873 | 0.851 | not run | not run |
| with anchored correction (model not released) | 0.906 | 0.899 | 0.881 | 0.860 | 0.838 | 0.821 |

## Finding 2: V2X-Real (real data)

### Section 5.1, ad-hoc protocol (classes merged, 76.8 m window)

Model: `configs/coalign/v2xreal_adhoc_subset.yaml` (trained on the 12 scenes of train1.zip),
best-validation checkpoint (epoch 17). Data: VALIDATION split (717 frames), no pose noise.
Script: `scripts/v2xreal_adhoc/coop_gain.py`.

| | Logged AP@0.5 | Logged AP@0.7 |
|---|---|---|
| all agents | 0.210 | 0.088 |
| without roadside units | 0.201 | 0.088 |
| ego vehicle only | 0.194 | 0.083 |

Paper: "+1.6 AP, from 19.4 to 21.0" (ego only vs all agents).

Official protocol, our V2X-ViT run 1 (`results/v2x-real_official/v2xvit_run1_ap.yaml`), AP@0.5 per
class: vehicle 0.648, pedestrian 0.234, truck 0.327.

### Table 2, roadside-unit gain by partner availability (ad-hoc protocol)

Script: `scripts/v2xreal_adhoc/stratified_gain.py`. Pose noise of 0.2 m / 0.2 deg was applied to all
agents at test time (the model configs' noise_setting; not seeded). AP@0.5:

| Analysis | stratum | frames | AP all agents | AP without RSU | gain | relative gain |
|---|---|---|---|---|---|---|
| val, naive, subset model | partner-poor | 123 | 0.106 | 0.072 | +3.4 | +47% |
| | partner-rich | 185 | 0.232 | 0.230 | +0.2 | +0.9% |
| test, naive, subset model | partner-poor | 172 | 0.396 | 0.337 | +5.9 | +17.5% |
| | partner-rich | 768 | 0.189 | 0.171 | +1.8 | +10.5% |
| test, same scene, subset model | partner-poor | 68 | 0.212 | 0.172 | +4.0 | +23% |
| | partner-rich | 76 | 0.231 | 0.208 | +2.3 | +11% |
| test, naive, fully trained | partner-poor | 174 | 0.575 | 0.537 | +3.8 | +7.1% |
| | partner-rich | 767 | 0.284 | 0.279 | +0.5 | +1.8% |
| test, same scene, fully trained | partner-poor | 68 | 0.333 | 0.295 | +3.8 | +12.9% |
| | partner-rich | 76 | 0.378 | 0.349 | +2.9 | +8.3% |

Ratios (partner-poor / partner-rich), absolute and relative basis: val naive 17x / about 54x;
test naive subset 3.3x / 1.7x; test same-scene subset 1.7x / 2.1x; test naive full 7.6x / 3.9x;
test same-scene full 1.3x / 1.6x. Values are computed from the logged, 3-decimal APs; ratios with a
denominator of a few tenths of a point (17x, 54x) are unstable.

Confound statistics (`scripts/v2xreal_adhoc/confound_stats.py`, validation split): partner-poor 123
frames, partner-rich 185; median per-frame mean object distance 41.9 m vs 29.7 m; median per-frame
share of objects beyond 50 m 0.37 vs 0.11; no validation scene contributes to both strata.

## Finding 3

DAIR-V2X (`scripts/dair/coop_gain.py`; model `configs/coalign/dair_resplit49_baseline_posenoise.yaml`,
best-validation checkpoint epoch 17; held-out split, first 1,201 of 1,387 frames; no pose noise):

| | Logged AP@0.5 | Logged AP@0.7 |
|---|---|---|
| vehicle + roadside unit | 0.756 | 0.578 |
| ego vehicle only | 0.685 | 0.560 |

Official V2X-Real protocol, test split, stratified by partners within 70 m
(`scripts/v2xreal_official/stratified_eval.py`, V2X-ViT run 1, epoch 60):

| stratum | frames | mAP@0.3 | mAP@0.5 | mAP@0.7 |
|---|---|---|---|---|
| 0 partners | 7 | (too few frames) | | |
| 1 partner | 351 | 0.446 | 0.385 | 0.136 |
| 2+ partners | 895 | 0.506 | 0.413 | 0.248 |

## Figures 2 and 3

Figure 2 (official protocol, test split, final epoch 60; `scripts/v2xreal_official/summarize_eval.py
results/v2x-real_official/*_ap.yaml`):

| model | mAP@0.3 | mAP@0.5 | mAP@0.7 | published mAP@0.5 (Xiang et al., 2024) |
|---|---|---|---|---|
| V2X-ViT, run 1 | 48.9 | 40.3 | 21.2 | 35.8 |
| V2X-ViT, run 2 (identical config) | 48.5 | 39.0 | 19.8 | |
| F-Cooper | 45.1 | 37.0 | 18.5 | 29.8 |
| Attention fusion | 45.6 | 36.9 | 17.5 | 33.8 |
| Late fusion | 30.7 | 21.0 | 7.3 | 23.0 |

Figure 3 (`scripts/v2xreal_data/partner_histogram.py`, validation split, 717 frames): agents within
70 m including the ego {1: 195, 2: 239, 3: 113, 4: 170}, i.e. 0/1/2/3 partners in 27.2% / 33.3% /
15.8% / 23.7% of frames; a roadside unit is in range in 43.0% of frames. On the test split the
official-protocol stratification above has 7 of 1,253 frames without a partner.
