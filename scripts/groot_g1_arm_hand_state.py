"""GR00T N1.6's Unitree G1 setup with absolute arm targets, reading only its arms and hands.

scripts/groot_g1_no_leg_state.py takes the leg readings away from the model. This also takes the
three waist readings away, so the model's state is the 28 arm and hand joints: the joints whose
targets it sets directly. The legs and the waist are moved by the low-level controller (NVIDIA's
lower-body policy drives all 15 of them; the model only sends it a waist goal), so how they read
at a given moment belongs to the controller, not to the task.

Why the waist as well: with GR00T run 2 walking through NVIDIA's controller, the arm moved in 0
and 1 of 8 episodes. Adding a constant offset to the leg readings the model was given, towards
what our controller's standing posture reads, brought the arm's raise back in 3 of 8; offsetting
the legs and the waist, in 6 of 8 (one run of 8 training layouts each; no episode succeeded,
since a constant offset also disturbs the walk).

Imported by scripts/groot_finetune.py (`--modality-config`) before GR00T builds its config. The
actions, the waist goal among them, the camera and the G1 slot of the model stay as in run 2, and
scripts/vla_eval.py can go on sending all seven state groups: GR00T's policy server reads only
the keys saved in the checkpoint's processor_config.json.
"""

import groot_g1_no_leg_state  # noqa: F401  (absolute arm targets, no leg readings)
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

_state = MODALITY_CONFIGS["unitree_g1"]["state"]
_state.modality_keys = [k for k in _state.modality_keys if k != "waist"]
