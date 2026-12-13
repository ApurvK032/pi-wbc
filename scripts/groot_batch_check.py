"""Does a GR00T policy server answer an observation the same alone and inside a batch? (D-062)

The closed-loop evaluation asks the server about several robots at once. This takes the
observations a `vla_eval.py --dump` run saved for its first policy calls (pictures, joint
readings, each layout's instruction), asks the running server about each robot's observation
alone and about all of them together, `--samples` times each, and compares the two mean answers
with the sampling noise (GR00T draws its actions from noise, so one answer differs from the
next). With no batch effect about 0.3% of the values differ by more than three standard errors.

    uv run python scripts/groot_batch_check.py --dump logs/vla/run-dump/batch-40000.npz \\
        --port 5555 --out logs/vla/batch-check.json
"""

import argparse
import io
from pathlib import Path

import numpy as np

from pi_wbc import provenance
from pi_wbc.stage3 import export as E
from pi_wbc.stage3 import layout as L

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--dump", type=Path, required=True, help="one batch file of a --dump folder")
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=5555)
parser.add_argument("--samples", type=int, default=12)
parser.add_argument("--execute", type=int, default=15, help="steps of each answer compared")
parser.add_argument("--out", type=Path, required=True)
GROUPS = {"arms": slice(0, 14), "forward": slice(32, 33), "sideways": slice(33, 34),
          "turn": slice(34, 35)}  # fmt: skip


def _encode(obj):
    if isinstance(obj, np.ndarray):
        buf = io.BytesIO()
        np.save(buf, obj, allow_pickle=False)
        return {"__ndarray_class__": True, "as_npy": buf.getvalue()}
    return obj


def _decode(obj):
    if isinstance(obj, dict) and "__ndarray_class__" in obj:
        return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
    return obj


def main() -> None:
    import msgpack
    import zmq

    args = parser.parse_args()
    socket = zmq.Context().socket(zmq.REQ)
    socket.connect(f"tcp://{args.host}:{args.port}")
    slices = E.modality()["state"]

    def ask(images, state, texts) -> np.ndarray:
        obs = {
            "video": {"ego_view": images[:, None]},
            "state": {k: state[:, None, s["start"] : s["end"]].astype(np.float32)
                      for k, s in slices.items()},
            "language": {"annotation.human.task_description": [[t] for t in texts]},
        }  # fmt: skip
        request = {"endpoint": "get_action", "data": {"observation": obs, "options": None}}
        socket.send(msgpack.packb(request, default=_encode))
        action = msgpack.unpackb(socket.recv(), object_hook=_decode)[0]
        parts = [np.asarray(action[k], dtype=np.float32) for k in E.ACTION_GROUPS]
        return np.concatenate(parts, axis=-1)[:, : args.execute]

    dump = np.load(args.dump)
    n = dump["state"].shape[1]
    seeds = [int(s) for s in dump["seeds"][:n]]
    texts = [L.sample(s).instruction for s in seeds]
    k = args.samples
    calls, zs = [], []
    for c in range(len(dump["images"])):
        images, state = dump["images"][c], dump["state"][c]
        together = np.stack([ask(images, state, texts) for _ in range(k)])
        alone = np.stack([
            np.concatenate([ask(images[i : i + 1], state[i : i + 1], texts[i : i + 1])
                            for i in range(n)])
            for _ in range(k)
        ])  # fmt: skip
        diff = together.mean(0) - alone.mean(0)
        se = np.sqrt(together.var(0, ddof=1) / k + alone.var(0, ddof=1) / k) + 1e-9
        z = diff / se
        zs.append(z)
        calls.append({
            "frame": int(dump["frame"][c]),
            "groups": {g: {"sampling_sd_alone": float(alone[..., s].std(0).mean()),
                           "mean_abs_difference": float(np.abs(diff[..., s]).mean()),
                           "share_over_3_se": float(np.mean(np.abs(z[..., s]) > 3))}
                       for g, s in GROUPS.items()},
            "mean_abs_z_per_robot": [float(v) for v in np.abs(z).mean(axis=(1, 2))],
        })  # fmt: skip
        print(f"[batch] call at frame {calls[-1]['frame']}: over 3 standard errors in "
              f"{np.mean(np.abs(z) > 3):.4f} of {z.size} values", flush=True)  # fmt: skip
    z = np.stack(zs)
    out = {
        "dump": str(args.dump), "server": f"{args.host}:{args.port}", "samples": k,
        "execute_steps": args.execute, "seeds": seeds,
        "instruction_words": [len(t.split()) for t in texts],
        "values": int(z.size), "share_over_3_se": float(np.mean(np.abs(z) > 3)),
        "mean_abs_z": float(np.abs(z).mean()), "calls": calls,
    }  # fmt: skip
    print(
        f"[batch] all: over 3 standard errors in {out['share_over_3_se']:.4f} of "
        f"{out['values']} values (about 0.003 with no effect); mean |z| {out['mean_abs_z']:.2f}"
    )
    provenance.save_json(args.out, out)


if __name__ == "__main__":
    main()
