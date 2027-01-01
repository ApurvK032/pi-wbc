"""The hand in the instruction: when it is named, in the training data and at run time (D-096).

The expert's hand follows from the room beside the target. GR00T does not choose it that way
(D-093), though its picture shows which hand it should be (D-095). So the hand goes into the
instruction: "put the red can in the black bin with your left hand".

- **In the data** the text changes inside an episode: plain up to some frame, naming the expert's
  hand from there on. Half of the demonstrations that name a hand do so from their first frame. By
  1.25 m from the target the robot's own heading gives the hand away, so words that come only then
  add little to the picture; from 2.6 m the heading says nothing, and only the words tell. The
  other half name it from a distance drawn around the one used at run time. One in ten never does.
- **At run time** a small reader (pi_wbc.stage3.hand_reader) looks at each new picture until it
  finds the target `TRIGGER` metres ahead or nearer. Then the hand is named once and kept.

Numpy only: the data script, the evaluation loop and the analysis all use it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pi_wbc.stage3 import layout as L

HANDS = ("left", "right")
TRIGGER = 1.25  # m ahead of the pelvis, along its heading: where D-094's rule was decided
DISTANCES = (1.0, 1.5)  # m: in the data, where the hand is first named on the way
PLAIN, FROM_START = 0.1, 0.5  # shares: of all episodes; of the demonstrations that name a hand
SIDEWAYS = 0.8  # the target counts as in view within this much to the side per metre ahead
MODES = ("read", "expert", "left", "right")
STREAM = 0x4A_57  # rng stream id, so this shares no random numbers with layouts or looks


def name_hand(text: str, hand: str) -> str:
    """The instruction with the hand named, as the camera test asked it (D-094)."""
    if hand not in HANDS:
        raise ValueError(f"no hand is called {hand!r}")
    return f"{text} with your {hand} hand"


def target_in(text: str) -> str:
    """The object an instruction is about, from its words alone."""
    found = [n for n in L.OBJECT_NAMES if L.describe(n) in text]
    if len(found) != 1:
        raise ValueError(f"{text!r} names {len(found)} objects")
    return found[0]


def plan(seed: int, *, clip: bool) -> float | None:
    """When one training episode names the hand: None for never, infinity for its first frame,
    otherwise the distance (m). A correction clip starts at the table, so there it is never a
    distance."""
    rng = np.random.default_rng([STREAM, seed])
    never, start, distance = rng.random(), rng.random(), rng.uniform(*DISTANCES)
    if never < PLAIN:
        return None
    return float("inf") if clip or start < FROM_START else float(distance)


def seen_from(pose: np.ndarray, target_xy) -> tuple[np.ndarray, np.ndarray]:
    """How far ahead of the pelvis and to its left the target is. `pose`: rows of x, y, z and a
    quaternion (x, y, z, w)."""
    pose = np.asarray(pose, dtype=float)
    x, y, z, w = np.moveaxis(pose[..., 3:7], -1, 0)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    d = np.asarray(target_xy, dtype=float)[:2] - pose[..., :2]
    return (np.cos(yaw) * d[..., 0] + np.sin(yaw) * d[..., 1],
            np.cos(yaw) * d[..., 1] - np.sin(yaw) * d[..., 0])  # fmt: skip


def first_frame(pose: np.ndarray, target_xy, distance: float) -> int:
    """The first row at which the target is in view and `distance` ahead or nearer."""
    if np.isinf(distance):
        return 0
    ahead, left = seen_from(pose, target_xy)
    near = (ahead > 0) & (ahead <= distance) & (np.abs(left) <= SIDEWAYS * ahead)
    if not near.any():
        raise ValueError(f"the robot never has its target within {distance:.2f} m ahead")
    return int(np.argmax(near))


@dataclass
class Cue:
    """What one robot was told, and what the reader saw when it was told."""

    call: int  # the policy call's frame
    hand: str  # named in the instruction
    read: str  # the reader's own answer, whatever was named
    logit: float  # over zero for the left hand
    ahead: float  # m, by the reader


class Cues:
    """The instructions of a batch of robots while they walk up."""

    def __init__(self, mode: str, texts: list[str], expert: list[str], distance: float = TRIGGER):
        if mode not in MODES:
            raise ValueError(f"no such mode: {mode}")
        self.mode, self.texts, self.expert, self.distance = mode, list(texts), expert, distance
        self.targets = [target_in(t) for t in texts]
        self.given: list[Cue | None] = [None] * len(texts)

    def waiting(self) -> list[int]:
        return [i for i, c in enumerate(self.given) if c is None]

    def take(self, call: int, robots: list[int], answer: dict) -> list[int]:
        """Name the hand for every asked robot whose target is near; returns those robots."""
        told = []
        for j, i in enumerate(robots):
            ahead, there = float(answer["ahead"][j]), float(answer["there"][j])
            if there <= 0 or ahead > self.distance:
                continue
            logit = float(answer["left"][j])
            read = "left" if logit > 0 else "right"
            hand = {"read": read, "expert": self.expert[i]}.get(self.mode, self.mode)
            self.given[i] = Cue(call, hand, read, logit, ahead)
            self.texts[i] = name_hand(self.texts[i], hand)
            told.append(i)
        return told
