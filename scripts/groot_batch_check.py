"""Does a GR00T policy server answer an observation the same alone and inside a batch? (D-062)

The closed-loop evaluation asks the server about several robots at once. This takes the
observations a `vla_eval.py --dump` run saved for its first policy calls (pictures, joint
readings, each layout's instruction), asks the running server about each robot's observation
alone and about all of them together, `--samples` times each, and compares the two mean answers
with the sampling noise (GR00T draws its actions from noise, so one answer differs from the
next). It counts the values whose two means differ by more than three standard errors, among the
values that vary at all (some commands are constant, and count for nothing). Two references say
what that share is without a batch effect: Student's t for these sample sizes, and a control in
which a second set of alone answers takes the batch's place. The steps of one answer move
together, so the share jumps in steps of a whole trajectory; it tests a shift of the mean answer,
not a change of its spread. Only the policy calls whose pictures the dump kept are tested
(`vla_eval.py --dump-images`).

    uv run python scripts/groot_batch_check.py --dump logs/vla/run-dump/batch-40000.npz \\
        --port 5555 --out logs/vla/batch-check.json
"""

import argparse
import io
from pathlib import Path

import numpy as np
from scipy import stats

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

    def alone_answers(images, state) -> np.ndarray:
        return np.stack([
            np.concatenate([ask(images[i : i + 1], state[i : i + 1], texts[i : i + 1])
                            for i in range(n)])
            for _ in range(k)
        ])  # fmt: skip

    def z_of(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Welch's z of two sample sets (k, n, steps, 35), and which values vary at all."""
        se = np.sqrt(a.var(0, ddof=1) / k + b.var(0, ddof=1) / k)
        varies = se > 1e-9
        return np.where(varies, (a.mean(0) - b.mean(0)) / np.where(varies, se, 1.0), 0.0), varies

    calls, zs, cs, vs, cvs = [], [], [], [], []
    for c in range(len(dump["images"])):
        images, state = dump["images"][c], dump["state"][c]
        together = np.stack([ask(images, state, texts) for _ in range(k)])
        alone, again = alone_answers(images, state), alone_answers(images, state)
        (z, varies), (control, control_varies) = z_of(together, alone), z_of(again, alone)
        zs.append(z)
        cs.append(control)
        vs.append(varies)
        cvs.append(control_varies)
        diff = together.mean(0) - alone.mean(0)
        calls.append({
            "frame": int(dump["frame"][c]),
            "values_that_vary": int(varies.sum()),
            "over_3_se": int((np.abs(z) > 3).sum()),
            "control_over_3_se": int((np.abs(control) > 3).sum()),
            "groups": {g: {"sampling_sd_alone": float(alone[..., s].std(0).mean()),
                           "mean_abs_difference": float(np.abs(diff[..., s]).mean()),
                           "over_3_se": int((np.abs(z[..., s]) > 3).sum()),
                           "values_that_vary": int(varies[..., s].sum())}
                       for g, s in GROUPS.items()},
            "mean_abs_z_per_robot": [float(v) for v in np.abs(z).mean(axis=(1, 2))],
        })  # fmt: skip
        print(f"[batch] call at frame {calls[-1]['frame']}: over 3 standard errors in "
              f"{calls[-1]['over_3_se']} of {calls[-1]['values_that_vary']} values that vary "
              f"(control: {calls[-1]['control_over_3_se']})", flush=True)  # fmt: skip
    z, control, varies, control_varies = (np.stack(x) for x in (zs, cs, vs, cvs))
    out = {
        "dump": str(args.dump), "server": f"{args.host}:{args.port}", "samples": k,
        "execute_steps": args.execute, "seeds": seeds,
        "frames": [c["frame"] for c in calls],
        "instruction_words": [len(t.split()) for t in texts],
        "values": int(z.size), "values_that_vary": int(varies.sum()),
        "over_3_se": int((np.abs(z) > 3).sum()),
        "share_over_3_se": float((np.abs(z) > 3).sum() / varies.sum()),
        "control_share_over_3_se": float((np.abs(control) > 3).sum() / control_varies.sum()),
        "student_t_share": float(2 * stats.t.sf(3, df=2 * k - 2)),
        "mean_abs_z": float(np.abs(z[varies]).mean()),
        "control_mean_abs_z": float(np.abs(control[control_varies]).mean()),
        "calls": calls,
    }  # fmt: skip
    print(
        f"[batch] all: over 3 standard errors in {out['share_over_3_se']:.4f} of "
        f"{out['values_that_vary']} values that vary; without a batch effect: "
        f"{out['control_share_over_3_se']:.4f} in the alone-against-alone control, "
        f"{out['student_t_share']:.4f} for Student's t"
    )
    provenance.save_json(args.out, out)


if __name__ == "__main__":
    main()
