"""GR00T's policy server with two more endpoints: `seed` for its sampling, `hand` for the reader.

GR00T N1.6 draws every answer from noise (`torch.randn`), and its server has no way to fix that
noise. This starts GR00T's own server script unchanged, after giving its `PolicyServer` one more
endpoint: `seed`, which seeds Python's, NumPy's and PyTorch's generators. The evaluation loop
calls it at the start of every batch of robots (`vla_eval.py --policy-seed`), so a run's
sampling noise is named in its result file and two passes over the same layouts differ in a
known way. The policy then answers the same questions, asked in the same order, the same way.

With PIWBC_HAND_READER naming a file of scripts/hand_reader.py there is a second one, `hand`: it
answers for pictures and the objects their instructions name which hand to use and how far ahead
the object is, from GR00T's own picture features (D-096). It draws no random numbers, so asking it
does not change the policy's answers.

Run with GR00T's own Python from the repository root; every argument goes to GR00T's script
(`GROOT_SERVER` names that script if it is somewhere else):

    third_party/Isaac-GR00T-n1d6/.venv/bin/python scripts/groot_server.py \\
        --model-path logs/groot/<run>/<run>/checkpoint-<step> --embodiment-tag UNITREE_G1 \\
        --host 127.0.0.1 --port 5555
"""

import os
import random
import runpy
import sys
from pathlib import Path

import numpy as np
import torch
from gr00t.policy.server_client import PolicyServer

SERVER = os.environ.get(
    "GROOT_SERVER", "third_party/Isaac-GR00T-n1d6/gr00t/eval/run_gr00t_server.py"
)


def set_seed(seed: int) -> dict:
    """Seed every generator the policy can draw from; answers with the seed it set."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)  # noqa: NPY002  (the global generator is what GR00T may use)
    torch.manual_seed(seed)
    return {"seed": seed}


HAND_READER = os.environ.get("PIWBC_HAND_READER")

_init = PolicyServer.__init__


def _init_with_more(self, *args, **kwargs) -> None:
    _init(self, *args, **kwargs)
    self.register_endpoint("seed", set_seed)
    if HAND_READER:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from pi_wbc.stage3 import hand_reader

        self.register_endpoint("hand", hand_reader.endpoint(self.policy, Path(HAND_READER)))


PolicyServer.__init__ = _init_with_more

if __name__ == "__main__":
    sys.argv[0] = SERVER
    runpy.run_path(SERVER, run_name="__main__")
