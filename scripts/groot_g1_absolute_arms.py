"""GR00T N1.6's built-in Unitree G1 setup with absolute arm targets (stage 4, D-054).

GR00T's pre-registered `unitree_g1` config predicts both arms relative to their measured
positions at each policy call. In closed loop every call starts from wherever the arms ended
up, so a small error with a consistent direction adds up: run 1's arms drifted 1-1.8 rad from
the expert's pose within 30 s (D-054), and an open-loop test, which starts every prediction from
the recorded state, cannot show it.

Imported by scripts/groot_finetune.py (`--modality-config`) before GR00T builds its config, this
switches both arms to absolute targets and changes nothing else: the same keys and 30-step
horizon, the hands, waist, pelvis height and walking commands as before, and the same G1 slot of
the model (`--tag UNITREE_G1`). GR00T saves the setting in each checkpoint's
processor_config.json, so its policy server decodes the arms the same way without this file.
"""

from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.types import ActionRepresentation

_action = MODALITY_CONFIGS["unitree_g1"]["action"]
for _key in ("left_arm", "right_arm"):
    _action.action_configs[_action.modality_keys.index(_key)].rep = ActionRepresentation.ABSOLUTE
