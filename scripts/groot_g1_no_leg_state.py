"""GR00T N1.6's Unitree G1 setup with absolute arm targets and no leg joint readings (stage 4).

GR00T's `unitree_g1` config feeds the model all 43 measured joint positions, the 12 leg joints
among them. The model never commands the legs: it sends walking commands and the low-level
controller moves them. But it learned from them. Run 2, trained on demonstrations recorded
through our controller, never started its reach when NVIDIA's controller walked the robot to the
same place: NVIDIA's stands about 4 cm lower, its leg joints sit 0.06-0.16 rad from ours, and
giving the model NVIDIA's leg readings alone stopped the reach in every sample, while the camera
image made little difference. The model had tied "ready to reach" to the posture of the controller
it was trained on.

Imported by scripts/groot_finetune.py (`--modality-config`) before GR00T builds its config, this
applies scripts/groot_g1_absolute_arms.py and then takes `left_leg` and `right_leg` out of the
state keys, so the model sees the waist, arms and hands (31 values) and nothing of the legs. The
actions, the camera and the G1 slot of the model (`--tag UNITREE_G1`) stay as in run 2. One side
effect: the remaining readings move 12 places up in the model's state vector, so the first
layer of the pretrained state encoder has to relearn its inputs during fine-tuning.

GR00T saves the state keys in each checkpoint's processor_config.json and its policy server
reads only those keys from an observation, so scripts/vla_eval.py can go on sending all seven
groups: the leg groups are ignored.
"""

import groot_g1_absolute_arms  # noqa: F401  (absolute arm targets, D-054)
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

DROPPED = ("left_leg", "right_leg")

_state = MODALITY_CONFIGS["unitree_g1"]["state"]
_state.modality_keys = [k for k in _state.modality_keys if k not in DROPPED]
