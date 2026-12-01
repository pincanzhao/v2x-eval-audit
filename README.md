# How Evaluation Choices Change the Measured Benefit of Cooperative Perception

Code to reproduce the results of

> Pincan Zhao, Yili Tang, Xinrui Zhang. **How Evaluation Choices Change the Measured Benefit of
> Cooperative Perception: Evidence from Three V2X Benchmarks.** The 30th International Conference
> of the Hong Kong Society for Transportation Studies (HKSTS 2026), Hong Kong.

The paper is an audit, not a new method. One detector family (PointPillars encoder with V2X-ViT
fusion) is kept fixed while the measurement changes, on one simulated benchmark (V2X-Sim 2.0) and two
real ones (DAIR-V2X-C, V2X-Real). This repository contains everything needed to rebuild the data
splits, train the models and recompute the numbers in the paper:

* **patches** to two upstream codebases (CoAlign and the official V2X-Real code), pinned to the
  commits we used. The upstream code itself is not redistributed (see "Licenses");
* the **exact training configs** of every model, copied from the run folders;
* **data-preparation scripts** and the exact split files (DAIR-V2X) or split manifests (V2X-Sim);
* **evaluation scripts**, one per result, whose defaults reproduce the paper's protocol;
* **reference outputs** and a table of every expected number (`results/EXPECTED.md`);
* the evaluation protocol of each result: model, checkpoint, split, frames and test-time settings
  (`docs/EVALUATION_DETAILS.md`).

## Repository layout

```
patches/coalign/01-audit-core.patch          roadside roles + infra_mask, V2X-Sim roadside unit,
                                              clean roadside pose, V2X-Real loader, NumPy 2 fixes
patches/coalign/02-noise-sweep.patch         pose-noise sweep to 1.0 m with a clean roadside pose
patches/v2x-real/01-numpy2-compat.patch      NumPy 2 fixes for the official V2X-Real code
configs/coalign/*.yaml, configs/v2x-real/*.yaml   training configs (<DATA_ROOT> placeholder)
data_prep/                                   split construction; data_prep/splits/ holds the split files
scripts/                                     evaluation scripts (see the table below)
run/                                         setup, data, training and evaluation drivers
results/                                     expected numbers and reference outputs
environment/                                 pinned package versions, optional OpenCV stub
```

## 1. Environment

Python 3.12, PyTorch 2.11 (CUDA 12.9), spconv 2.3.8, NumPy 2.4. All pinned versions are in
`environment/requirements.txt`. Install PyTorch for your CUDA first, then the rest:

```bash
pip install -r environment/requirements.txt   # use the spconv-cuXXX wheel matching your CUDA
cp run/env.example.sh run/env.sh               # edit the paths, then:
source run/env.sh
bash run/00_setup_upstream.sh                  # clone CoAlign + V2X-Real at pinned commits, patch, build
bash run/01_render_configs.sh                  # write configs with your DATA_ROOT into both checkouts
```

`run/00_setup_upstream.sh` checks out CoAlign `64d1987` and V2X-Real `2b8acd5`, applies the patches
with `git apply` and builds the Cython extension of each. Both codebases contain a package named
`opencood`, so they are selected through `PYTHONPATH` rather than installed. Our environment had no
OpenCV; it is only imported, never called, on the code paths used here, so `environment/cv2_stub`
was placed first on `PYTHONPATH`. Installing `opencv-python-headless` instead is equivalent.

## 2. Data

Obtain the datasets from their providers under their terms:

* **V2X-Sim 2.0** (raw data: `sweeps/` and `v2.0/` database) and CoAlign's info files
  `v2xsim_infos_{train,val,test}.pkl` (linked from the CoAlign README).
* **DAIR-V2X-C** (`cooperative-vehicle-infrastructure`).
* **V2X-Real**, LiDAR-128 release: `train1.zip` to `train4.zip`, `val.zip`, `test.zip`.

Then set the paths in `run/env.sh` and run

```bash
bash run/02_prepare_data.sh
```

which creates

| Folder under `$DATA_ROOT` | Content |
|---|---|
| `v2xsim_resplit/`, `v2xsim_resplit_rsu/` | scene-level re-split of V2X-Sim (train 45 scenes / 4,500 frames, val 5 / 500, test 25 / 2,500), then the roadside unit (agent id 0) added back (`data_prep/v2xsim_add_rsu.py`) |
| `dair_v2x_resplit49/` | scene-level (batch_id) re-split of DAIR-V2X-C: train 46 scenes, val 3, held-out 25 scenes / 1,387 frames. The exact frame lists are shipped; `data_prep/dair_resplit49.py` regenerates them |
| `v2x-real/lidar128/{train,val,test}` | official splits (48 / 6 / 14 scenes) |
| `v2x-real/lidar128/train1_subset` | the 12 scenes of `train1.zip` (1,829 frames), used for the "subset-trained" model |
| `v2x-real/lidar128/test_paired` | the one test scene with both partner-poor and partner-rich frames |

## 3. Training

```bash
bash run/10_train.sh all        # or one model at a time, e.g. bash run/10_train.sh v2xsim_baseline
```

| Name | Codebase | Used for |
|---|---|---|
| `v2xsim_baseline` | CoAlign | Table 1, Section 4 probes, Figure 1 (baseline) |
| `dair_baseline` | CoAlign | Section 6.1 |
| `v2xreal_adhoc_subset` | CoAlign | Section 5.1, Table 2 (subset rows) |
| `v2xreal_adhoc_full` | CoAlign | Table 2 (fully trained rows) |
| `v2xreal_v2xvit_run1`, `v2xreal_v2xvit_run2` | official V2X-Real | Figure 2, Section 6.2 |
| `v2xreal_fcooper`, `v2xreal_attfuse`, `v2xreal_late` | official V2X-Real | Figure 2 |

Each model was trained on a single GPU. Neither training script sets a global random seed, so a
re-trained model will not match ours bit for bit; our two identical V2X-ViT runs differ by 1.3
mAP@0.5.

## 4. Reproducing the results

```bash
bash run/20_evaluate.sh all     # or finding1 | finding2 | finding3 | figures
```

| Paper result | Script (defaults = paper protocol) | Model | Data |
|---|---|---|---|
| Table 1, rows 1-3; >30 m gain (Sec. 4.1) | `scripts/v2xsim/agent_ablation.py` | V2X-Sim baseline | V2X-Sim validation, 500 frames |
| Table 1, rows 4-6 (Sec. 4.3) | `scripts/v2xsim/adversarial_partner.py` | V2X-Sim baseline | V2X-Sim validation |
| Trust-score AUROC (Sec. 4.3) | `scripts/v2xsim/trust_auroc.py` | V2X-Sim baseline | V2X-Sim validation, 200 frames |
| Visibility shares (Sec. 4.1) | `scripts/v2xsim/visibility_share.py` | none | V2X-Sim validation, 150 frames |
| Figure 1 (baseline) | patched `opencood/tools/inference_w_noise.py`, then `scripts/v2xsim/pose_sweep_table.py` | V2X-Sim baseline | V2X-Sim test, 2,500 frames |
| +1.6 under the ad-hoc protocol (Sec. 5.1) | `scripts/v2xreal_adhoc/coop_gain.py` | ad-hoc subset | V2X-Real validation |
| Table 2 (Sec. 5.2) | `scripts/v2xreal_adhoc/stratified_gain.py` | ad-hoc subset / full | V2X-Real val, test, test_paired |
| Confound statistics (Sec. 5.2) | `scripts/v2xreal_adhoc/confound_stats.py` | none | V2X-Real validation |
| +7.1 on DAIR-V2X (Sec. 6.1) | `scripts/dair/coop_gain.py` | DAIR baseline | DAIR held-out, first 1,201 frames |
| Strata on the official protocol (Sec. 6.2) | `scripts/v2xreal_official/stratified_eval.py` | V2X-ViT run 1 | V2X-Real test |
| Figure 2 | official `opencood/tools/inference.py` on the test split, then `scripts/v2xreal_official/summarize_eval.py` | official models | V2X-Real test |
| Figure 3 | `scripts/v2xreal_data/partner_histogram.py` | none | V2X-Real validation |

`results/EXPECTED.md` lists every expected value as recorded in the original run logs, and
`docs/EVALUATION_DETAILS.md` gives the protocol of each result.

The anchored-correction curve of Figure 1 comes from a model that is not part of this release; its
recorded values are in `results/v2xsim_pose_sweep/anchored_correction_AP030507.yaml`.

## Verification

Before release we checked the repository against the original runs: the patches were applied to
clean checkouts of the pinned upstream commits, the configs in `configs/` were rendered for a fresh
data root, and the scripts in `scripts/` were run on our original checkpoints. Results:

| Result | Logged in the original run | Re-run with this repository |
|---|---|---|
| Table 1, AP@0.5: all / no RSU / ego only | 0.948 / 0.947 / 0.884 | 0.948 / 0.947 / 0.884 |
| > 30 m, AP@0.5: all / no RSU / ego only | 0.706 / 0.694 / 0.675 | 0.706 / 0.694 / 0.675 |
| Table 1, AP@0.5: corrupted / ego gate / roadside gate / oracle | 0.941 / 0.737 / 0.815 / 0.939 | 0.941 / 0.736 / 0.814 / 0.939 |
| DAIR-V2X, AP@0.5: full / ego only | 0.756 / 0.685 | 0.756 / 0.685 |
| V2X-Real ad-hoc, AP@0.5: full / no RSU / ego only | 0.210 / 0.201 / 0.194 | 0.210 / 0.201 / 0.195 |
| Visibility shares (3D voxels / BEV cells / object footprints) | 23 to 25% / 5.8% | 0.228 / 0.253 / 0.058 |
| Confound statistics (val) | 123 / 185 frames; 41.9 vs 29.7 m; 0.37 vs 0.11 | identical |
| Figure 3 (val, agents in range 1 / 2 / 3 / 4) | 195 / 239 / 113 / 170 | identical |
| Figure 2 (from `results/v2x-real_official/`) | 40.3 / 39.0 / 37.0 / 36.9 / 21.0 | identical |

Differences of 0.001 AP come from non-deterministic GPU operations (the corrupted-partner test also
draws its noise on the GPU). With the re-run's ego-only value the Section 5.1 gain is 1.5 points
instead of 1.6. The remaining GPU results (trust-score AUROC, Figure 1 sweep, Table 2, Section 6.2
strata) were not re-run for this check; their logged values are listed in `results/EXPECTED.md`.

## Licenses

* The code written for this paper (everything outside `patches/`) is released under the license in
  `LICENSE`.
* CoAlign and the official V2X-Real code are distributed by their authors under their own academic
  licenses. This repository does not contain copies of them. The files in `patches/` modify those
  codebases and are intended to be applied to a copy that you obtain from the original authors and
  use under their terms.
* V2X-Sim, DAIR-V2X and V2X-Real are subject to their providers' terms. No data or checkpoints are
  included.

## Citation

```bibtex
@inproceedings{zhao2026evaluation,
  title     = {How Evaluation Choices Change the Measured Benefit of Cooperative Perception:
               Evidence from Three {V2X} Benchmarks},
  author    = {Zhao, Pincan and Tang, Yili and Zhang, Xinrui},
  booktitle = {The 30th International Conference of the Hong Kong Society for Transportation Studies (HKSTS)},
  address   = {Hong Kong},
  year      = {2026}
}
```

Please also cite CoAlign, V2X-ViT, V2X-Real, V2X-Sim and DAIR-V2X when using this code.
