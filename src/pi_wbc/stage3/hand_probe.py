"""The classifier of the camera test (D-094): which hand, from GR00T's picture features.

Two small networks, so that few pictures are enough:

- `Finder` reads one vector per patch, from an encoder that stays frozen, and says where nine points
  are in the picture: the five kinds of object, the two bins and the table's two front corners.
  Every patch votes for a place near itself; it learns from the rendered pictures;
- `Reader` gets those nine places and the name of the target, and says which hand. It never sees a
  picture: it learns from the same layouts projected from many other poses, which is free, with as
  much error on the places as the finder makes on layouts it has not learned from.

One network that had to learn both from the pictures stayed far below what the same features allow
(tried on made-up features, D-094). `position` is a reader that gets only the target's place,
the distance and the robot's heading: what the robot's own position gives away. Needs torch only.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from pi_wbc.stage3 import appearance as A
from pi_wbc.stage3 import hand_scenes as H
from pi_wbc.stage3 import layout as L

CORNERS = [(0.0, -L.TABLE_SIZE[1] / 2, L.TABLE_TOP), (0.0, L.TABLE_SIZE[1] / 2, L.TABLE_TOP)]
BINS = [(L.BIN_X, side * L.BIN_Y, L.TABLE_TOP + L.BIN_WALL[1] / 2) for side in (-1, 1)]
POINTS = len(L.OBJECT_NAMES) + len(BINS) + len(CORNERS)
HALF = np.array(A.HEAD_CAM_SIZE) / 2  # px: places are given from -1 to 1


def table_points(scene: dict) -> np.ndarray:
    """The nine points in the env frame; NaN for an object that is not on the table."""
    out = np.full((POINTS, 3), np.nan)
    for name, (x, y) in zip(scene["objects"], scene["object_xy"], strict=True):
        out[L.OBJECT_NAMES.index(name)] = (x, y, L.TABLE_TOP + L.OBJECTS[name]["height"] / 2)
    out[len(L.OBJECT_NAMES) :] = BINS + CORNERS
    return out


def target_of(scenes: list[dict]) -> np.ndarray:
    return np.array([[n == s["target"] for n in L.OBJECT_NAMES] for s in scenes], np.float32)


def project(points: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """`hand_scenes.project` for many cameras at once, from -1 to 1; NaN if out of the picture."""
    back = quat[:, None] * np.array([-1, -1, -1, 1])
    p = H.quat_apply(np.broadcast_to(back, (*points.shape[:2], 4)), points - pos[:, None])
    f = HALF[0] / math.tan(math.radians(A.HEAD_CAM_HFOV_DEG) / 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        uv = np.stack([-f * p[..., 1] / p[..., 0] / HALF[0],
                       -f * p[..., 2] / p[..., 0] / HALF[1]], axis=-1)  # fmt: skip
        out = (p[..., 0] < 0.05) | (np.abs(uv) > 1).any(axis=-1)
    uv[out] = np.nan
    return uv


def places(scenes: list[dict], postures: dict) -> np.ndarray:
    """(n, POINTS, 2): where the nine points are in each scene's picture."""
    cams = [H.camera(H.Pose(**s["pose"]), postures, A.sample_look(s["seed"])) for s in scenes]
    return project(np.stack([table_points(s) for s in scenes]), np.stack([c[0] for c in cams]),
                   np.stack([c[1] for c in cams]))  # fmt: skip


def more_poses(scenes: list[dict], postures: dict, rng: np.random.Generator):
    """The same layouts, each seen from one new pose with a new camera error: the places, and which
    scenes still show their target."""
    n = len(scenes)
    points = np.stack([table_points(s) for s in scenes])
    k = target_of(scenes).argmax(axis=1)
    at = points[np.arange(n), k]
    ahead = rng.uniform(*H.TRAIN_DISTANCE, n)
    left, yaw = rng.uniform(-H.SIDEWAYS, H.SIDEWAYS, n), rng.uniform(-H.YAW, H.YAW, n)
    c, s = np.cos(yaw), np.sin(yaw)
    zero = np.zeros(n)
    turn = np.stack([zero, zero, np.sin(yaw / 2), np.cos(yaw / 2)], axis=-1)
    torso = postures["torso"][rng.integers(len(postures["torso"]), size=n)].astype(float)
    quat = H.quat_mul(turn, torso[:, 3:])
    shift = rng.uniform(-A.CAM_SHIFT_M, A.CAM_SHIFT_M, (n, 3))
    most = math.radians(A.CAM_TILT_DEG)
    tilt = np.concatenate([rng.uniform(-most, most, (n, 3)) / 2, np.ones((n, 1))], axis=1)
    pos = np.stack([at[:, 0] - c * ahead + s * left, at[:, 1] - s * ahead - c * left, zero], -1)
    pos = pos + H.quat_apply(turn, torso[:, :3]) + H.quat_apply(quat, A.HEAD_CAM_POS + shift)
    quat = H.quat_mul(H.quat_mul(quat, np.broadcast_to(A.HEAD_CAM_ROT, (n, 4))),
                      tilt / np.linalg.norm(tilt, axis=1, keepdims=True))  # fmt: skip
    uv = project(points, pos, quat)
    return uv, np.isfinite(uv[np.arange(n), k, 0])


class Finder(nn.Module):
    def __init__(self, patches: int, width: int, dim: int = 256):
        super().__init__()
        self.into = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))
        self.place = nn.Parameter(0.02 * torch.randn(patches, dim))
        layer = nn.TransformerEncoderLayer(dim, 4, 2 * dim, 0.0, "gelu", batch_first=True,
                                           norm_first=True)  # fmt: skip
        self.mix = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.vote = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                                  nn.Linear(dim, 4 * POINTS))  # fmt: skip

    def forward(self, patches) -> tuple[torch.Tensor, torch.Tensor]:
        """Places (n, POINTS, 2), and how sure it is that each point is in the picture."""
        v = self.vote(self.mix(self.into(patches.float()) + self.place))
        score, there, uv = v.unflatten(-1, (POINTS, 4)).split([1, 1, 2], dim=-1)
        share = score.softmax(dim=1)
        return (share * uv).sum(dim=1), (share * there).sum(dim=1)[..., 0]


class Reader(nn.Module):
    def __init__(self, inputs: int, dim: int = 384):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, dim), nn.GELU(), nn.Linear(dim, dim), nn.GELU(),
                                 nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 3))  # fmt: skip

    def forward(self, x):
        return self.net(x)


def held_out(seeds: np.ndarray, share: float = 0.1) -> np.ndarray:
    """Rows to choose by: whole layouts, so whole pairs."""
    unique = np.unique(seeds)
    held = np.random.default_rng(0).choice(unique, max(1, int(share * len(unique))), replace=False)
    return np.isin(seeds, held)


def _learn(model: nn.Module, rows: int, batch: int, steps: int, lr: float, loss_of) -> None:
    dev = next(model.parameters()).device
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 1, pct_start=0.1)
    order, at = torch.randperm(rows, device=dev), 0
    for _ in range(steps):
        if at + batch > rows:
            order, at = torch.randperm(rows, device=dev), 0
        loss = loss_of(order[at : at + batch])
        at += batch
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        plan.step()


def in_parts(f, *x, batch: int = 1024):
    with torch.no_grad():
        parts = [f(*(a[i : i + batch] for a in x)) for i in range(0, len(x[0]), batch)]
    return tuple(torch.cat(p) for p in zip(*parts, strict=True))


def train_finder(patches, uv: np.ndarray, seeds: np.ndarray, *, seed: int, steps: int,
                 batch: int = 256) -> tuple[Finder, dict]:  # fmt: skip
    """A finder, and its error on held-out layouts: px per point (the median), and the spread that
    the reader has to live with."""
    torch.manual_seed(seed)
    dev = patches.device
    want = torch.tensor(np.nan_to_num(uv), dtype=torch.float32, device=dev)
    seen = torch.tensor(np.isfinite(uv[..., 0]), device=dev)
    held = held_out(seeds)
    rows = torch.tensor(np.flatnonzero(~held), device=dev)
    model = Finder(*patches.shape[1:]).to(dev)

    def loss_of(i):
        k = rows[i]
        got, there = model(patches[k])
        miss = nn.functional.smooth_l1_loss(got, want[k], reduction="none", beta=0.02).sum(dim=-1)
        sure = nn.functional.binary_cross_entropy_with_logits(there, seen[k].float())
        return 10 * (miss * seen[k]).sum() / seen[k].sum() + sure

    _learn(model, len(rows), min(batch, len(rows)), steps, 1e-3, loss_of)
    k = torch.tensor(np.flatnonzero(held), device=dev)
    got, there = in_parts(model, patches[k])
    px = ((got - want[k]).cpu().numpy() * HALF)[seen[k].cpu().numpy()]
    spread = float(1.4826 * np.median(np.abs(px)))
    right = float(((there > 0) == seen[k]).float().mean())
    return model, {"seed": seed, "median_px": float(np.median(np.hypot(*px.T))),
                   "spread_px": spread, "in_picture_right": right}  # fmt: skip


def reader_input(uv, there, target):
    """The places, and the same as seen from the target's, larger; zero and a flag for a point that
    is not in the picture."""
    at = (uv[:, : target.shape[1]] * target[..., None]).sum(dim=1, keepdim=True)
    both = torch.cat([uv, 4 * (uv - at)], dim=-1) * there[..., None]
    return torch.cat([both.flatten(1), there.float(), target], dim=1)


def train_reader(scenes: list[dict], postures: dict, spread_px: float, device, *, seed: int,
                 steps: int, views: int = 8, batch: int = 2048) -> Reader:  # fmt: skip
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 1])
    uv, keep = zip(*(more_poses(scenes, postures, rng) for _ in range(views)), strict=True)
    uv, keep = np.concatenate(uv), np.concatenate(keep)
    there = torch.tensor(np.isfinite(uv[..., 0])[keep], device=device)
    uv = torch.tensor(np.nan_to_num(uv[keep]), dtype=torch.float32, device=device)
    target = torch.tensor(np.tile(target_of(scenes), (views, 1))[keep], device=device)
    left = np.array([s["hand"] == "left" for s in scenes], np.float32)
    room = np.minimum(np.array([s["room"] for s in scenes], np.float32), 0.25) / 0.1
    left = torch.tensor(np.tile(left, views)[keep], device=device)
    room = torch.tensor(np.tile(room, (views, 1))[keep], device=device)
    noise = torch.tensor(spread_px / HALF, dtype=torch.float32, device=device)
    model = Reader(5 * POINTS + len(L.OBJECT_NAMES)).to(device)

    def loss_of(k):
        x = uv[k] + noise * torch.randn_like(uv[k])
        y = model(reader_input(x, there[k], target[k]))
        hand = nn.functional.binary_cross_entropy_with_logits(y[:, 0], left[k])
        return hand + nn.functional.smooth_l1_loss(y[:, 1:].contiguous(), room[k], beta=0.1)

    _learn(model, len(uv), min(batch, len(uv)), steps, 2e-3, loss_of)
    return model


def read(finder: Finder, reader: Reader, patches, scenes: list[dict]) -> torch.Tensor:
    """One number per picture: over zero for the left hand."""
    target = torch.tensor(target_of(scenes), device=patches.device)

    def both(p, t):
        uv, there = finder(p)
        return (reader(reader_input(uv, there > 0, t))[:, 0],)

    return in_parts(both, patches, target)[0]


def position_input(scenes: list[dict]) -> np.ndarray:
    out = []
    for s, one in zip(scenes, target_of(scenes), strict=True):
        u, v = s["uv"][s["objects"].index(s["target"])] / HALF - 1
        out.append([*one, u, v, s["distance"] - 1, s["pose"]["yaw"]])
    return np.array(out, np.float32)


def train_position(scenes: list[dict], device, *, seed: int, steps: int) -> Reader:
    torch.manual_seed(seed)
    x = torch.tensor(position_input(scenes), device=device)
    left = torch.tensor([float(s["hand"] == "left") for s in scenes], device=device)
    model = Reader(x.shape[1], 64).to(device)

    def loss_of(k):
        return nn.functional.binary_cross_entropy_with_logits(model(x[k])[:, 0], left[k])

    _learn(model, len(x), min(512, len(x)), steps, 1e-3, loss_of)
    return model
