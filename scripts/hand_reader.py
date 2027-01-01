"""Make the reader that names the hand at run time, and check it before anything is trained (D-096).

    scenes   pictures to render from all along the way to the table (no GPU)
    calls    the pictures a policy would be asked about in 200 demonstrations: one in 15 frames of
             their videos up to the raise of the arm, with the true distance (needs ffmpeg)
    train    the reader, on the camera test's training pictures and the ones of `scenes`; then its
             answers on the camera test's two other sets and on the demonstrations' calls

`train` runs in GR00T's environment. It prints HAND READER: READY if, by the rule of D-096,

- on the camera test's pairs from 1.25 m at least 80% are right, as the test itself asked;
- in the demonstrations the hand is named in at least 95% of the episodes before the arm rises, and
  in at least 95% of those the target is then really 0.9 to 1.6 m ahead;
- there, the hand is the expert's in at least 80% (left and right weighed alike).

None of the layouts it is checked on is among those it learned from.

    third_party/Isaac-GR00T-n1d6/.venv/bin/python scripts/hand_reader.py train \\
        --model <checkpoint> --scenes logs/hand_gate/scenes logs/hand_cue/scenes \\
        --pictures <folder> --calls logs/hand_cue/calls.json.gz --out logs/hand_cue/reader.pt
"""

import argparse
import gzip
import io
import json
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pi_wbc.stage3 import hand_cue as HC
from pi_wbc.stage3 import hand_scenes as H
from pi_wbc.stage3 import layout as L

EXECUTE = 15  # frames between two questions to the policy, at 50 per second
LEARN, TEST = ("train", "walk"), ("pairs", "natural")
RIGHT, NAMED, INSIDE, NEAR = 0.80, 0.95, 0.95, (0.9, 1.6)


def load(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()))


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))


def make_scenes(args) -> None:
    scenes = H.make_walk(range(*H.WALK_LAYOUTS), H.load_postures())
    save(args.out / "walk.json.gz", {"scenes": scenes})
    shown = np.mean([s["seen"][s["objects"].index(s["target"])] for s in scenes])
    print(f"[reader] {len(scenes)} scenes on the way, the target in the picture in {shown:.1%}")


def calls_of(episode: dict, dataset: Path, recordings: Path) -> tuple[list[dict], list[bytes]]:
    """One demonstration's pictures up to the raise of its arm, and where the robot really was."""
    from PIL import Image

    seed, lay = episode["seed"], L.sample(episode["seed"])
    with np.load(recordings / f"{seed}.npz") as d:
        meta = json.loads(str(d["meta"]))
        end = int(np.argmax(d["phase"] == meta["phases"].index("raise")))
        steps = np.arange(0, end, EXECUTE)
        ahead, left = HC.seen_from(d["root_pose"][steps], lay.object_pos(lay.target_object))
    video = (
        dataset
        / f"videos/chunk-000/observation.images.ego_view/episode_{episode['episode_index']:06d}.mp4"
    )
    w, h = 640, 480
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(video), "-vf",
         f"select=not(mod(n\\,{EXECUTE}))", "-vsync", "0", "-frames:v", str(len(steps)),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    frames = np.frombuffer(raw, np.uint8).reshape(len(steps), h, w, 3)
    rows, pictures = [], []
    for k, step in enumerate(steps):
        buf = io.BytesIO()
        Image.fromarray(frames[k]).save(buf, "JPEG", quality=95, subsampling=0)
        pictures.append(buf.getvalue())
        rows.append({
            "name": f"{seed}-call{k:03d}", "seed": seed, "frame": int(step),
            "instruction": lay.instruction, "target": lay.target_object, "hand": H.hand_of(lay),
            "distance": round(float(ahead[k]), 4), "left": round(float(left[k]), 4),
        })  # fmt: skip
    return rows, pictures


def make_calls(args) -> None:
    about = json.loads((args.dataset / "meta/pi_wbc.json").read_text())
    if about["frame_step"] != 1:
        raise SystemExit("the calls are counted in frames at 50 per second")
    episodes = about["episodes"][: args.count]
    learned = range(*H.SETS["train"])
    if any(e["seed"] in learned for e in episodes):
        raise SystemExit("a demonstration's layout is among those the reader learns from")
    args.pictures.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(args.pictures, "w", zipfile.ZIP_STORED) as z, ThreadPoolExecutor(8) as p:
        for some, pictures in p.map(lambda e: calls_of(e, args.dataset, args.recordings), episodes):
            rows += some
            for row, data in zip(some, pictures, strict=True):
                z.writestr(f"{row['name']}.jpg", data)
    save(args.out, {"scenes": rows})
    print(f"[reader] {len(rows)} calls in {len(episodes)} demonstrations")


def trigger(calls: list[dict], answers: dict) -> dict:
    """Go through each demonstration's calls as the evaluation loop does: when is the hand named,
    how far was the target then, and is it the expert's hand?"""
    episodes: dict[int, list[int]] = {}
    for i, c in enumerate(calls):
        episodes.setdefault(c["seed"], []).append(i)
    told = []
    for rows in episodes.values():
        c = calls[rows[0]]
        cues = HC.Cues("read", [c["instruction"]], [c["hand"]])
        for i in rows:
            if cues.take(calls[i]["frame"], [0], {k: v[i : i + 1] for k, v in answers.items()}):
                told.append({"seed": c["seed"], "frame": calls[i]["frame"], "hand": c["hand"],
                             "read": cues.given[0].read, "ahead": calls[i]["distance"],
                             "ahead_read": round(cues.given[0].ahead, 4)})  # fmt: skip
                break
    ahead = np.array([t["ahead"] for t in told])
    right = [np.mean([t["read"] == h for t in told if t["hand"] == h])
             for h in HC.HANDS if any(t["hand"] == h for t in told)]  # fmt: skip
    return {
        "episodes": len(episodes), "named": len(told) / len(episodes),
        "inside": float(np.mean((ahead >= NEAR[0]) & (ahead <= NEAR[1]))) if told else 0.0,
        "ahead_percentiles": np.percentile(ahead, [5, 50, 95]).tolist() if told else None,
        "hand_right": float(np.mean(right)) if told else 0.0, "told": told,
    }  # fmt: skip


def ready(pairs_right: float, t: dict) -> bool:
    return bool(pairs_right >= RIGHT and t["named"] >= NAMED and t["inside"] >= INSIDE
                and t["hand_right"] >= RIGHT)  # fmt: skip


def train(args) -> None:
    import hand_probe as F  # the camera test's way from pictures to features
    import torch
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy import Gr00tPolicy

    from pi_wbc.stage3 import hand_probe as P
    from pi_wbc.stage3 import hand_reader as R

    def policy_of(path: Path):
        return Gr00tPolicy(model_path=str(path), embodiment_tag=EmbodimentTag.UNITREE_G1,
                           device=args.device, strict=True)  # fmt: skip

    marks = []
    for path in (*args.same_encoder, args.model):  # the last one stays
        policy = policy_of(path)
        marks.append(R.encoder_mark(policy))
    if len(set(marks)) != 1:
        raise SystemExit("the models' image encoders differ: one reader can't serve them all")
    print(f"[reader] {len(marks)} models have the same image encoder")

    def scenes_of(name: str) -> list[dict]:
        path = next(p for f in args.scenes if (p := f / f"{name}.json.gz").exists())
        return load(path)["scenes"][: args.limit]

    sets = {n: scenes_of(n) for n in (*LEARN, *TEST)} | {"calls": load(args.calls)["scenes"]}
    if args.limit is not None:
        sets["calls"] = sets["calls"][: args.limit]
    kept, basis = {}, None
    for n, scenes in sets.items():  # the training pictures first: the directions are theirs
        kept[n], basis = F.features(policy, scenes, args.pictures / f"{n}.zip", "picture", args,
                                    basis)  # fmt: skip
    postures = H.load_postures()
    learn = [s for n in LEARN for s in sets[n]]
    uv, seeds = P.places(learn, postures), np.array([s["seed"] for s in learn])
    both = torch.cat([kept.pop(n) for n in LEARN])
    finders, readers, rangers, logs = [], [], [], []
    for seed in args.seeds:
        finder, log = P.train_finder(both, uv, seeds, seed=seed, steps=args.finder_steps)
        finders.append(finder.eval())
        readers.append(P.train_reader(sets["train"], postures, log["spread_px"], args.device,
                                      seed=seed, steps=args.reader_steps).eval())  # fmt: skip
        layouts = range(H.WALK_LAYOUTS[0], H.WALK_LAYOUTS[0] + args.ranger_layouts)
        rangers.append(R.train_ranger(postures, layouts, log["spread_px"], args.device, seed=seed,
                                      steps=args.reader_steps).eval())  # fmt: skip
        logs.append(log)
        print(f"[reader] copy {seed}: places within {log['median_px']:.1f} px (median), in the "
              f"picture or not right in {log['in_picture_right']:.1%}", flush=True)  # fmt: skip
    del both
    reader = R.HandReader(basis[0], basis[1], finders, readers, rangers, marks[-1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    reader.save(args.out)
    reader = R.HandReader.load(args.out, args.device)  # judged as it will be used: from the file

    def answers(name: str) -> dict:
        parts = [reader.answer_kept(kept[name][i : i + 512],
                                    [s["target"] for s in sets[name][i : i + 512]])
                 for i in range(0, len(sets[name]), 512)]  # fmt: skip
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    right, off = {}, {}
    for n in TEST:
        a = answers(n)
        ok = np.array([(x > 0) == (s["hand"] == "left")
                       for x, s in zip(a["left"], sets[n], strict=True)])  # fmt: skip
        d = np.array([s["distance"] for s in sets[n]])
        hand = np.array([s["hand"] for s in sets[n]])
        right[n] = {str(x): float(np.mean([ok[(d == x) & (hand == h)].mean() for h in HC.HANDS
                                           if ((d == x) & (hand == h)).any()]))
                    for x in np.unique(d)}  # fmt: skip
        off[n] = float(np.median(np.abs(a["ahead"] - d)))
    t = trigger(sets["calls"], answers("calls"))
    gate = right["pairs"][str(HC.TRIGGER)]
    # the whole way of a picture at run time, without the kept features
    first = sets["natural"][: 8 if args.limit is None else 2]
    from PIL import Image

    with zipfile.ZipFile(args.pictures / "natural.zip") as z:
        pictures = [np.asarray(Image.open(io.BytesIO(z.read(f"{s['name']}.jpg")))) for s in first]
    live = reader.answer(R.encode(policy, pictures), [s["target"] for s in first])
    before = answers("natural")
    gap = {k: float(np.abs(v - before[k][: len(first)]).max()) for k, v in live.items()}
    verdict = ready(gate, t)
    for n in TEST:
        print(f"[reader] {n}: hand right "
              + ", ".join(f"{v:.1%} at {d} m" for d, v in right[n].items())
              + f"; distance off by {100 * off[n]:.0f} cm (median)")  # fmt: skip
    print(f"[reader] {t['episodes']} demonstrations: hand named in {t['named']:.1%}, the target "
          f"then {NEAR[0]} to {NEAR[1]} m ahead in {t['inside']:.1%} (5th, 50th, 95th percentile "
          f"{np.round(t['ahead_percentiles'] or [], 2).tolist()} m), the expert's hand in "
          f"{t['hand_right']:.1%}")  # fmt: skip
    print(f"[reader] asked as at run time: the same answers within {max(gap.values()):.3f}")
    print(f"HAND READER: {'READY' if verdict else 'NOT READY'}")
    args.out.with_suffix(".json").write_text(json.dumps({
        "ready": verdict, "model": str(args.model), "encoder": marks[-1], "right": right,
        "distance_off_m": off, "trigger": t, "copies": logs, "run_time_gap": gap,
        "finder_steps": args.finder_steps, "reader_steps": args.reader_steps,
        "pictures": {n: len(s) for n, s in sets.items()},
    }, indent=1) + "\n")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="what", required=True)
    s = sub.add_parser("scenes")
    s.add_argument("--out", type=Path, required=True, help="folder")
    c = sub.add_parser("calls")
    c.add_argument("--dataset", type=Path, required=True)
    c.add_argument("--recordings", type=Path, required=True)
    c.add_argument("--count", type=int, default=200)
    c.add_argument("--pictures", type=Path, required=True, help="the zip to write")
    c.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", type=Path, required=True)
    t.add_argument("--same-encoder", type=Path, nargs="*", default=[])
    t.add_argument("--scenes", type=Path, nargs="+", required=True, help="folders")
    t.add_argument("--pictures", type=Path, required=True, help="folder of zips")
    t.add_argument("--calls", type=Path, required=True)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--limit", type=int, default=None, help="only the first N of each set")
    t.add_argument("--finder-steps", type=int, default=8000)
    t.add_argument("--reader-steps", type=int, default=12000)
    t.add_argument("--ranger-layouts", type=int, default=12_000)
    t.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    t.add_argument("--device", default="cuda:0")
    t.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"scenes": make_scenes, "calls": make_calls, "train": train}[args.what](args)


if __name__ == "__main__":
    main()
