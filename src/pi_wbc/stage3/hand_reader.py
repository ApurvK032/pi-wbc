"""The reader that runs beside GR00T: which hand, and is the target near yet? (D-096)

It sees what GR00T sees and nothing else: the head camera's picture, through GR00T's own image
encoder, and the object its instruction names. Three copies of three small networks, whose
answers are averaged:

- the finder and the hand's reader of the camera test (pi_wbc.stage3.hand_probe, D-095), the finder
  trained also on pictures from further away and without the target;
- a ranger, which works out how far ahead the target is from the places the finder gives.

The image encoder is frozen in every training (GR00T's `tune_visual` off), so one reader serves
all models trained from the same base; `encoder_mark` makes sure of it when the reader is loaded.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from pi_wbc.stage3 import hand_probe as P
from pi_wbc.stage3 import hand_scenes as H
from pi_wbc.stage3 import layout as L

INPUTS = 5 * P.POINTS + len(L.OBJECT_NAMES)
RANGER = 192  # width
WORDS = "put the red can in the black bin"  # some instruction: the image encoder never reads it


def one_hot(targets: list[str]) -> np.ndarray:
    return np.array([[n == t for n in L.OBJECT_NAMES] for t in targets], np.float32)


def encode(policy, pictures: list[np.ndarray]) -> torch.Tensor:
    """What the image encoder hands to the language model: (pictures, patches, width). The same
    path as the camera test's (scripts/hand_probe.py); the text plays no part in it."""
    from gr00t.data.types import MessageType, VLAStepData

    from pi_wbc.stage3.export import STATE_GROUPS

    state = {k: np.zeros((1, len(names)), np.float32) for k, names in STATE_GROUPS.items()}
    ready = []
    for picture in pictures:
        step = VLAStepData(images={"ego_view": [np.asarray(picture)]}, states=state, actions={},
                           text=WORDS, embodiment=policy.embodiment_tag)  # fmt: skip
        content = {"type": MessageType.EPISODE_STEP.value, "content": step}
        ready.append(policy.processor([content]))
    seen = {}
    hook = policy.model.backbone.model.mlp1.register_forward_hook(
        lambda module, given, out: seen.update(picture=out)
    )
    try:
        with torch.no_grad():
            inputs, _ = policy.model.prepare_input(dict(policy.collate_fn(ready)["inputs"]))
            mask = policy.model.backbone(inputs)["image_mask"]
    finally:
        hook.remove()
    patches = mask.sum(dim=1)
    if not bool((patches == patches[0]).all()):
        raise ValueError("pictures of one size gave different numbers of patches")
    return seen["picture"].reshape(len(pictures), int(patches[0]), -1).float()


def encoder_mark(policy) -> str:
    """A hash of the image encoder's weights, at the precision they run in."""
    h = hashlib.sha256()
    eagle = policy.model.backbone.model
    for part in (eagle.vision_model, eagle.mlp1):
        for name, p in part.state_dict().items():
            h.update(name.encode())
            h.update(p.detach().to(torch.bfloat16).float().cpu().numpy().tobytes())
    return h.hexdigest()


def train_ranger(postures: dict, seeds: range, spread_px: float, device, *, seed: int, steps: int,
                 views: int = 4, batch: int = 2048) -> P.Reader:  # fmt: skip
    """From the nine places to the distance ahead (m). It learns from projected layouts, seen from
    anywhere on the way, with the finder's error on the places."""
    torch.manual_seed(seed)
    scenes = [s for v in range(1, views + 1) for s in H.make_walk(seeds, postures, 10 * seed + v)]
    uv, target = P.places(scenes, postures), P.target_of(scenes)
    keep = np.isfinite(uv[np.arange(len(uv)), target.argmax(axis=1), 0])
    there = torch.tensor(np.isfinite(uv[..., 0])[keep], device=device)
    uv = torch.tensor(np.nan_to_num(uv[keep]), dtype=torch.float32, device=device)
    target = torch.tensor(target[keep], device=device)
    ahead = np.array([s["distance"] for s in scenes], np.float32)[keep]
    ahead = torch.tensor(ahead, device=device)
    noise = torch.tensor(spread_px / P.HALF, dtype=torch.float32, device=device)
    model = P.Reader(INPUTS, RANGER).to(device)

    def loss_of(k):
        x = uv[k] + noise * torch.randn_like(uv[k])
        got = model(P.reader_input(x, there[k], target[k]))[:, 0]
        return torch.nn.functional.smooth_l1_loss(got, ahead[k], beta=0.05)

    P._learn(model, len(uv), min(batch, len(uv)), steps, 2e-3, loss_of)
    return model


class HandReader:
    """The trained networks, and the directions their picture features are given in."""

    def __init__(self, mean, directions, finders: list, readers: list, rangers: list, mark: str):
        self.mean, self.directions = mean, directions
        self.finders, self.readers, self.rangers = finders, readers, rangers
        self.mark = mark

    def answer_kept(self, kept: torch.Tensor, targets: list[str]) -> dict[str, np.ndarray]:
        """`left`: over zero for the left hand; `ahead`: metres to the target; `there`: over zero if
        the target is in the picture. `kept`: features in the reader's own directions."""
        target = torch.tensor(one_hot(targets), device=kept.device)
        out = torch.zeros(3, len(kept), device=kept.device)
        with torch.no_grad():
            for finder, reader, ranger in zip(self.finders, self.readers, self.rangers,
                                              strict=True):  # fmt: skip
                uv, there = finder(kept.float())
                x = P.reader_input(uv, there > 0, target)
                here = (there[:, : target.shape[1]] * target).sum(dim=1)
                out += torch.stack([reader(x)[:, 0], ranger(x)[:, 0], here])
        left, ahead, there = (out / len(self.finders)).float().cpu().numpy()
        return {"left": left, "ahead": ahead, "there": there}

    def answer(self, patches: torch.Tensor, targets: list[str]) -> dict[str, np.ndarray]:
        kept = (patches - self.mean) @ self.directions
        return self.answer_kept(kept.half().float(), targets)  # as they were kept for training

    def save(self, path: Path) -> None:
        def states(models):
            return [{k: v.cpu() for k, v in m.state_dict().items()} for m in models]

        torch.save({
            "mean": self.mean.cpu(), "directions": self.directions.cpu(), "mark": self.mark,
            "patches": self.finders[0].place.shape[0], "finders": states(self.finders),
            "readers": states(self.readers), "rangers": states(self.rangers),
        }, path)  # fmt: skip

    @classmethod
    def load(cls, path: Path, device) -> HandReader:
        d = torch.load(path, map_location=device, weights_only=True)
        width = d["directions"].shape[1]

        def models(make, states):
            out = []
            for s in states:
                m = make().to(device).eval()
                m.load_state_dict(s)
                out.append(m)
            return out

        return cls(d["mean"], d["directions"],
                   models(lambda: P.Finder(d["patches"], width), d["finders"]),
                   models(lambda: P.Reader(INPUTS), d["readers"]),
                   models(lambda: P.Reader(INPUTS, RANGER), d["rangers"]), d["mark"])  # fmt: skip


def endpoint(policy, path: Path):
    """What scripts/groot_server.py offers as `hand`: pictures and target names in, answers out."""
    reader = HandReader.load(path, next(policy.model.parameters()).device)
    if reader.mark != encoder_mark(policy):
        raise ValueError(f"{path} was trained on another image encoder than this model's")

    def hand(images: np.ndarray, targets: list[str]) -> dict[str, np.ndarray]:
        return reader.answer(encode(policy, list(images)), targets)

    return hand
