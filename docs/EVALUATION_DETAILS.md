# Evaluation details

How each result was produced: model, checkpoint, data split, number of frames and test-time settings.

## Codebases

* **CoAlign-derived pipeline** (V2X-Sim, DAIR-V2X, and V2X-Real under the ad-hoc protocol):
  CoAlign at commit `64d1987`, plus
  * `patches/coalign/01-audit-core.patch`: roadside role flags and `infra_mask`; the roadside unit for
    V2X-Sim (`include_rsu`); a clean roadside pose under pose noise (`noise_setting.infra_clean`);
    a V2X-Real loader; NumPy 2 fixes;
  * `patches/coalign/02-noise-sweep.patch`: pose-noise levels up to 1.0, `infra_clean`, no visualisation.
* **Official V2X-Real code** (official protocol): commit `2b8acd5` plus
  `patches/v2x-real/01-numpy2-compat.patch` (NumPy 2 fixes only).
* Detector: PointPillars encoder with V2X-ViT fusion; F-Cooper, attention fusion and late fusion are
  also trained for Figure 2.

## Training

| Model | Config | Epochs / batch | Pose noise during training | Checkpoint evaluated |
|---|---|---|---|---|
| V2X-Sim baseline | `coalign/v2xsim_baseline_posenoise.yaml` | 60 / 2 | 0.2 m, 0.2 deg on vehicles; roadside pose clean | best validation (epoch 25) |
| DAIR-V2X baseline | `coalign/dair_resplit49_baseline_posenoise.yaml` | 60 / 2 | same | best validation (epoch 17) |
| V2X-Real ad-hoc, subset | `coalign/v2xreal_adhoc_subset.yaml` | 60 / 2 | 0.2 m, 0.2 deg on all agents | best validation (epoch 17) |
| V2X-Real ad-hoc, full | `coalign/v2xreal_adhoc_full.yaml` | 30 / 6 | same | best validation (epoch 17) |
| V2X-Real official, V2X-ViT runs 1 and 2 | `v2x-real/v2xvit_run{1,2}.yaml` | 60 / 2 | none | final (epoch 60) |
| V2X-Real official, F-Cooper / attention / late | `v2x-real/{fcooper,attfuse,late}.yaml` | 60 / 2 | none | final (epoch 60) |

* The subset model is trained on the 12 scenes of `train1.zip` (1,829 frames, 914 iterations per epoch
  at batch size 2); the full models on all 48 training scenes (6,282 frames).
* Neither training script sets a global random seed (`seed: 25` in the configs belongs to
  `wild_setting`). V2X-ViT runs 1 and 2 are two independent runs of an identical config; their
  difference (40.3 vs 39.0 mAP@0.5) is run-to-run variation.
* CoAlign's `load_saved_model` loads the best-validation checkpoint when one exists; the official
  V2X-Real code loads the last epoch.
* The anchored-correction curve of Figure 1 comes from a model that is not part of this release; its
  recorded sweep is in `results/v2xsim_pose_sweep/`.

## Finding 1 (V2X-Sim)

| Result | Model | Split / frames | Test-time pose noise |
|---|---|---|---|
| Table 1 rows 1-3; > 30 m result | baseline | validation, 500 frames | off |
| Table 1 rows 4-6 | baseline | validation, 500 frames | off |
| Trust-score AUROC | baseline | validation, first 200 frames with >= 3 agents and a roadside unit | off |
| Visibility shares | none (geometry) | validation, first 150 frames | n/a |
| Figure 1 | baseline | test, 2,500 frames | swept from 0 to 1.0, `np.random.seed(303)` per level |

* Table 1 and Figure 1 use the same baseline model. Table 1 is evaluated on the validation split and
  Figure 1 on the test split, so their levels (0.948 vs 0.898 at zero noise) are not directly
  comparable. The V2X-Sim validation split is scenes 91, 93, 95, 97 and 99.
* Corrupted partner (Table 1 rows 4-6): the first non-ego, non-roadside agent receives additive
  zero-mean Gaussian noise on its BEV feature map, std = 3 x that agent's own feature std. The trust
  gates down-weight agents by a residual of 1 - best-shift cosine alignment (cost volume, radius 3)
  to the ego or roadside feature map.
* Trust-score AUROC: one vehicle's BEV feature map is shifted by a large SE(2) offset (normalised
  0.25 in x and y), representing a spatially misaligned or spoofed partner; ego degradation is
  simulated by shifting the ego reference map by 0, 0.1, 0.25 and 0.5.
* Visibility shares are medians over frames of LiDAR-occupied space within 32 m of the ego
  (0.4 m 3D voxels: 22.8%; 0.4 m BEV cells: 25.3%) that only the roadside unit observes, and of
  ground-truth object footprint cells in that roadside-only region (5.8%).
* Figure 1: the baseline sweep in the paper used CoAlign's original noise list (0 to 0.6 m).

## Finding 2 (V2X-Real)

| Result | Model | Split / frames | Test-time pose noise |
|---|---|---|---|
| Section 5.1 (19.4 -> 21.0) | ad-hoc subset | validation, 717 frames | off |
| Table 2, validation row | ad-hoc subset | validation | 0.2 m / 0.2 deg, not seeded |
| Table 2, test rows | ad-hoc subset / full | test (14 scenes) | same |
| Table 2, same-scene rows | ad-hoc subset / full | test scene 2023-04-03-18-28-32_22_0 | same |
| Confound statistics | none (yaml) | validation | n/a |

* The ad-hoc configs set `test_dir` to the validation split; `coop_gain.py` evaluates `test_dir`.
* `stratified_gain.py` keeps each config's `noise_setting` (`add_noise: true`), so its evaluations
  include unseeded 0.2 m / 0.2 deg pose noise on every agent, and stratum sizes can vary by a frame
  between runs (123 or 124 partner-poor validation frames). `--no_pose_noise` turns this off.
* Strata: only frames with at least one roadside unit within 70 m. Partner-poor: no other connected
  vehicle within 70 m; partner-rich: at least one.
* Confound statistics: medians over frames of the per-frame mean object distance and of the per-frame
  share of objects beyond 50 m, for objects inside the 76.8 m window of the ego. The validation
  scenes are disjoint between the two strata.

## Finding 3

* DAIR-V2X: held-out split of resplit49 (1,387 frames), first 1,201 frames in file order, no pose noise.
* Official-protocol strata (Section 6.2): partners counted from clean poses within 70 m over the 1,253
  test frames loaded by the official dataset class.
