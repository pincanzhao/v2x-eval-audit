"""Print the Figure 1 table from the outputs of the patched CoAlign noise sweep.

The sweep itself is CoAlign's own tool, patched by patches/coalign/02-noise-sweep.patch:
  python opencood/tools/inference_w_noise.py --model_dir <run dir> --fusion_method intermediate
It evaluates the model on the config's test_dir (V2X-Sim test split, 2,500 frames) with zero-mean
Gaussian pose noise of std 0, 0.2, ..., 1.0 (metres for position, degrees for rotation) added to
every VEHICLE; the roadside unit keeps its exact pose (infra_clean). np.random.seed(303) is reset
before each level. Results are written to <run dir>/AP030507_.yaml.

In the paper the baseline was evaluated up to 0.6 m (CoAlign's original noise list
[0, 0.2, 0.4, 0.6]); with the patch the sweep runs to 1.0 m.
The anchored-correction curve of Figure 1 comes from a model that is not part of this release;
its recorded sweep is in results/v2xsim_pose_sweep/anchored_correction_AP030507.yaml.

Usage: python scripts/v2xsim/pose_sweep_table.py <yaml or run dir> [<yaml or run dir> ...]
Reference outputs: results/v2xsim_pose_sweep/*.yaml
"""
import os
import sys

import yaml

LEVELS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
for arg in sys.argv[1:]:
    p = os.path.join(arg, 'AP030507_.yaml') if os.path.isdir(arg) else arg
    d = yaml.safe_load(open(p))
    print(p)
    print('  pose std :', '  '.join(f'{l:5.1f}' for l in LEVELS[:len(d['ap50'])]))
    for k in ('ap30', 'ap50', 'ap70'):
        print(f'  {k.upper():8s} :', '  '.join(f'{100 * v:5.1f}' for v in d[k]))
