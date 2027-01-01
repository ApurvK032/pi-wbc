"""Name the hand in the instructions of an exported dataset, from some frame on (D-096).

Reads a dataset written by scripts/export_dataset.py and writes the same one with other words: each
episode keeps its plain instruction up to a frame and has the expert's hand in it from there on
(pi_wbc.stage3.hand_cue says when). Nothing else changes. Pictures, joints and commands are the same
bytes: videos are hard links (they take no room; copies if the output is on another mount), the
parquet files get two new text columns, and GR00T's statistics are copied, since they hold no text.
So a training on the result draws the same frames in the same order as one on the original, and
differs from it only in the words.

A demonstration needs its recording, for how far the robot was from the target; a correction clip
starts at the table and does not.

    python scripts/hand_cue_dataset.py --dataset logs/export/pi_wbc_g1_pick_place_train_v1_50fps \\
        --recordings logs/dataset/train-v1 \\
        --out logs/export/pi_wbc_g1_pick_place_train_v1_50fps_handcue
"""

import argparse
import collections
import errno
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pi_wbc import provenance
from pi_wbc.stage3 import export as E
from pi_wbc.stage3 import hand_cue as HC
from pi_wbc.stage3 import hand_scenes as H
from pi_wbc.stage3 import layout as L

COPIED = ("info.json", "modality.json", "stats.json", "relative_stats.json")
TEXT = ("task_index", E.TASK_COLUMN)


def cue_of(episode: dict, recordings: Path | None, frame_step: int) -> dict:
    """From which frame on this episode names which hand; None and None if it never does."""
    seed = episode["seed"]
    lay = L.sample(seed)
    hand = episode["hand"]
    if episode["instruction"] != lay.instruction or hand != H.hand_of(lay):
        raise ValueError(f"seed {seed}: not the layout's instruction or the expert's hand")
    # the demonstrations were exported before there were clips, so theirs have no such entry
    when = HC.plan(seed, clip=episode.get("clip") is not None)
    if when is None:
        return {"frame": None, "hand": None, "distance": None}
    if np.isinf(when):
        return {"frame": 0, "hand": hand, "distance": None}
    with np.load(recordings / f"{seed}.npz") as d:
        pose = d["root_pose"][E.frames_of(episode["steps"], frame_step)]
    frame = HC.first_frame(pose, lay.object_pos(lay.target_object), when)
    return {"frame": frame, "hand": hand, "distance": round(when, 4)}


def link(old: Path, new: Path) -> None:
    """A hard link, or a copy where the two places are not on one mount."""
    try:
        os.link(old, new)
    except OSError as e:
        if e.errno != errno.EXDEV:
            raise
        shutil.copyfile(old, new)


def write_episode(job: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    i, (plain, named), frame = job["index"], job["tasks"], job["frame"]
    old, new = Path(job["old"]), Path(job["new"])
    where = {"episode_chunk": i // E.CHUNK, "episode_index": i, "video_key": E.VIDEO_KEY}
    table = pq.read_table(old / E.DATA_PATH.format(**where))
    n = len(table)
    if n != job["length"]:
        raise ValueError(f"episode {i}: {n} rows, not {job['length']}")
    tasks = np.full(n, plain, dtype=np.int64)
    if frame is not None:
        tasks[frame:] = named
    for name in TEXT:
        k = table.column_names.index(name)
        table = table.set_column(k, table.field(k), pa.array(tasks))
    pq.write_table(table, new / E.DATA_PATH.format(**where))
    link(old / E.VIDEO_PATH.format(**where), new / E.VIDEO_PATH.format(**where))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--recordings", type=Path, default=None, help="needed for demonstrations")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; write into a new folder")

    meta = args.dataset / "meta"
    about = json.loads((meta / "pi_wbc.json").read_text())
    info = json.loads((meta / "info.json").read_text())
    episodes = about["episodes"]
    if [e["episode_index"] for e in episodes] != list(range(len(episodes))):
        raise SystemExit("the dataset's episodes are not in order")
    missing = [n for n in COPIED if not (meta / n).exists()]
    if missing:
        raise SystemExit(f"{args.dataset} has no {missing}: GR00T's statistics come first")
    cues = [cue_of(e, args.recordings, about["frame_step"]) for e in episodes]

    texts = [(e["instruction"], c["hand"] and HC.name_hand(e["instruction"], c["hand"]))
             for e, c in zip(episodes, cues, strict=True)]  # fmt: skip
    tasks = {t: k for k, t in enumerate(dict.fromkeys(x for two in texts for x in two if x))}
    for folder in ("data", f"videos/{{}}/{E.VIDEO_KEY}"):
        for c in range(info["total_chunks"]):
            chunk = f"chunk-{c:03d}"
            path = args.out / (folder.format(chunk) if "{}" in folder else f"{folder}/{chunk}")
            path.mkdir(parents=True)
    jobs = [{"index": i, "tasks": [tasks[t] if t else None for t in texts[i]],
             "frame": cues[i]["frame"], "length": e["length"], "old": str(args.dataset),
             "new": str(args.out)} for i, e in enumerate(episodes)]  # fmt: skip
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(write_episode, jobs, chunksize=8))

    out = args.out / "meta"
    out.mkdir()
    for name in COPIED:
        shutil.copyfile(meta / name, out / name)
    (out / "info.json").write_text(json.dumps({**info, "total_tasks": len(tasks)}, indent=4) + "\n")
    E.write_jsonl(out / "tasks.jsonl", [{"task_index": k, "task": t} for t, k in tasks.items()])
    E.write_jsonl(out / "episodes.jsonl", [
        {"episode_index": i, "length": e["length"],
         "tasks": [t for t, used in zip(texts[i], (cues[i]["frame"] != 0, texts[i][1]), strict=True)
                   if used]}
        for i, e in enumerate(episodes)
    ])  # fmt: skip
    stats = [json.loads(line) for line in (meta / "episodes_stats.jsonl").open()]
    for row, job in zip(stats, jobs, strict=True):  # LeRobot's own, which GR00T does not read
        k = np.full(job["length"], job["tasks"][0])
        if job["frame"] is not None:
            k[job["frame"] :] = job["tasks"][1]
        row["stats"] |= {name: E.numeric_stats(k) for name in TEXT}
    E.write_jsonl(out / "episodes_stats.jsonl", stats)
    frames = np.array([e["length"] for e in episodes])
    first = np.array([n if c["frame"] is None else c["frame"]
                      for n, c in zip(frames, cues, strict=True)])  # fmt: skip
    counts = collections.Counter(
        "never" if c["frame"] is None else "from the start" if c["frame"] == 0 else "on the way"
        for c in cues
    )
    share = float((frames - first).sum() / frames.sum())
    provenance.save_json(out / "pi_wbc.json", {
        **{k: v for k, v in about.items() if k != "provenance"},
        "name": args.out.name, "words_of": str(args.dataset),
        "decisions": [*about["decisions"], "D-096"],
        "cues": {"counts": dict(counts), "share_of_frames": share, "trigger": HC.TRIGGER,
                 "distances": HC.DISTANCES, "plain": HC.PLAIN, "from_start": HC.FROM_START},
        "episodes": [{**e, "cue": c} for e, c in zip(episodes, cues, strict=True)],
    })  # fmt: skip
    print(f"[cue] {len(episodes)} episodes, {frames.sum()} frames, {len(tasks)} instructions; the "
          f"hand is named {dict(counts)}, in {share:.1%} of the frames -> {args.out}")  # fmt: skip


if __name__ == "__main__":
    main()
