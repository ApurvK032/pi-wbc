"""Can GR00T's picture features tell which hand to use? The camera test's classifier (D-094).

Runs in GR00T's environment. Each picture goes through the processor and the backbone of a
fine-tuned GR00T, as at run time. Two sets of patch features are kept:

- `picture`: what the image encoder hands to the language model. This decides the test: it is what
  the picture shows GR00T, before any instruction;
- `backbone`: the same patches after the language model has read the instruction, which is what
  the action head gets. Reported beside it.

For each, three classifiers (pi_wbc.stage3.hand_probe) are trained on the `train` scenes and their
answers averaged. `position` gets only the target's place in the picture, the distance and the
heading. The answers on the two test sets are written out; scripts/hand_gate.py judges them.

    third_party/Isaac-GR00T-n1d6/.venv/bin/python scripts/hand_probe.py --model <checkpoint> \\
        --scenes logs/hand_gate/scenes --pictures logs/hand_gate/pictures --out probe.json.gz
"""

import argparse
import gzip
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pi_wbc.stage3 import hand_probe as P
from pi_wbc.stage3 import hand_scenes as H

SETS = ("train", "pairs", "natural")
KINDS = ("picture", "backbone", "position")
WIDTH = 1024  # numbers kept per patch: the directions in which patches differ most


class Pictures(torch.utils.data.Dataset):
    """A file of scenes with its pictures, each put through GR00T's own processor."""

    def __init__(self, scenes: list[dict], path: Path, prepare):
        self.scenes, self.path, self.prepare, self.zip = scenes, path, prepare, None

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, i: int):
        if self.zip is None:  # one open file per worker
            self.zip = zipfile.ZipFile(self.path)
        s = self.scenes[i]
        data = self.zip.read(f"{s['name']}.jpg")
        return self.prepare(np.asarray(Image.open(io.BytesIO(data))), s["instruction"])


def main_directions(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Mean and principal directions of some patches, and the share of the variance they keep."""
    flat = x.reshape(-1, x.shape[-1]).double()
    mean = flat.mean(dim=0)
    values, vectors = torch.linalg.eigh((flat - mean).T @ (flat - mean) / len(flat))
    keep = vectors[:, -WIDTH:]
    return mean.float(), keep.float(), float(values[-WIDTH:].sum() / values.sum())


def features(policy, scenes, path: Path, kind: str, args, basis=None):
    """(pictures, patches, WIDTH) in half precision, on the GPU, and the directions used. Without
    `basis`, these come from the first batches of this set (the training pictures)."""
    from gr00t.data.types import MessageType, VLAStepData

    from pi_wbc.stage3.export import STATE_GROUPS

    state = {k: np.zeros((1, len(names)), np.float32) for k, names in STATE_GROUPS.items()}

    def prepare(picture, text):
        step = VLAStepData(images={"ego_view": [picture]}, states=state, actions={}, text=text,
                           embodiment=policy.embodiment_tag)  # fmt: skip
        return policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])

    loader = torch.utils.data.DataLoader(
        Pictures(scenes, path, prepare), batch_size=args.batch, num_workers=args.workers,
        collate_fn=policy.collate_fn,
    )  # fmt: skip
    seen = {}
    hook = policy.model.backbone.model.mlp1.register_forward_hook(
        lambda module, given, out: seen.update(picture=out)
    )
    kept, waiting, done, t0 = None, [], 0, time.perf_counter()
    try:
        with torch.no_grad():
            for batch in loader:
                ready, _ = policy.model.prepare_input(dict(batch["inputs"]))
                out = policy.model.backbone(ready)
                mask = out["image_mask"]
                n, patches = len(mask), int(mask[0].sum())
                if not bool((mask.sum(dim=1) == patches).all()):
                    raise ValueError("pictures of one size gave different numbers of patches")
                x = seen["picture"] if kind == "picture" else out["backbone_features"][mask]
                waiting.append(x.reshape(n, patches, -1).float())
                got = sum(len(w) for w in waiting)
                if basis is None and got < 2000 and done + got < len(scenes):
                    continue
                x = torch.cat(waiting)
                waiting = []
                if basis is None:
                    basis = main_directions(x)
                    print(f"[probe] {kind}: {WIDTH} of {x.shape[-1]} directions keep "
                          f"{basis[2]:.2%} of the variance", flush=True)  # fmt: skip
                if kept is None:  # filled in place: two copies might not fit
                    kept = torch.empty((len(scenes), patches, basis[1].shape[1]),
                                       dtype=torch.float16, device=x.device)  # fmt: skip
                kept[done : done + len(x)] = (x - basis[0]) @ basis[1]
                done += len(x)
    finally:
        hook.remove()
    if done != len(scenes) or not all(bool(torch.isfinite(k).all()) for k in kept.split(1024)):
        raise ValueError("a picture is missing, or a feature is no finite number in half precision")
    print(f"[probe] {kind}: {done} pictures of {path.stem}, {tuple(kept.shape[1:])} features each, "
          f"{time.perf_counter() - t0:.0f} s", flush=True)  # fmt: skip
    return kept, basis


def main() -> None:
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy import Gr00tPolicy

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--pictures", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="only the first N of each set")
    parser.add_argument("--finder-steps", type=int, default=6000)
    parser.add_argument("--reader-steps", type=int, default=12000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    policy = Gr00tPolicy(model_path=str(args.model), embodiment_tag=EmbodimentTag.UNITREE_G1,
                         device=args.device, strict=True)  # fmt: skip
    scenes = {}
    for name in SETS:
        text = gzip.decompress((args.scenes / f"{name}.json.gz").read_bytes())
        scenes[name] = json.loads(text)["scenes"][: args.limit]
    learn, postures = scenes["train"], H.load_postures()
    seeds, uv = np.array([s["seed"] for s in learn]), P.places(learn, postures)
    result = {"model": str(args.model), "finder_steps": args.finder_steps,
              "reader_steps": args.reader_steps, "patches": {}, "training": {},
              "answers": {n: {} for n in SETS[1:]}}  # fmt: skip
    for kind in KINDS:
        kept, basis = {}, None
        if kind != "position":
            for n in SETS:  # the training pictures first: the directions are theirs
                path = args.pictures / f"{n}.zip"
                kept[n], basis = features(policy, scenes[n], path, kind, args, basis)
            result["patches"][kind] = list(kept["train"].shape[1:])
        logits, runs = {n: 0.0 for n in SETS[1:]}, []
        for seed in args.seeds:
            if kind == "position":
                model = P.train_position(learn, args.device, seed=seed, steps=args.finder_steps)
                for n in logits:
                    x = torch.tensor(P.position_input(scenes[n]), device=args.device)
                    with torch.no_grad():
                        logits[n] = logits[n] + model(x)[:, 0] / len(args.seeds)
                continue
            finder, log = P.train_finder(kept["train"], uv, seeds, seed=seed,
                                         steps=args.finder_steps)  # fmt: skip
            reader = P.train_reader(learn, postures, log["spread_px"], args.device, seed=seed,
                                    steps=args.reader_steps)  # fmt: skip
            runs.append(log)
            for n in logits:
                logits[n] = logits[n] + P.read(finder, reader, kept[n], scenes[n]) / len(args.seeds)
        for n, x in logits.items():
            names = [s["name"] for s in scenes[n]]
            result["answers"][n][kind] = {
                a: round(b, 4) for a, b in zip(names, x.float().cpu().tolist(), strict=True)
            }
        if runs:
            result["training"][kind] = runs
            off = ", ".join(f"{r['median_px']:.1f}" for r in runs)
            print(f"[probe] {kind}: on layouts kept aside it finds objects, bins and table within "
                  f"{off} px (median)", flush=True)  # fmt: skip
        kept = None
        torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(gzip.compress(json.dumps(result).encode(), mtime=0))
    print(f"[probe] answers in {args.out}")


if __name__ == "__main__":
    main()
