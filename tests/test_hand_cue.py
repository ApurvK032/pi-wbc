"""The hand in the instruction (D-096): when it is named, in the data and at run time, and the two
rules that judge it."""

import errno
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import hand_cue_compare as C
import hand_cue_dataset as D
import hand_reader as RD
import hand_steer as S

from pi_wbc.stage3 import export as E
from pi_wbc.stage3 import hand_cue as HC
from pi_wbc.stage3 import hand_scenes as H
from pi_wbc.stage3 import layout as L


def test_the_target_is_read_from_the_words():
    for seed in range(300):
        lay = L.sample(seed)
        assert HC.target_in(lay.instruction) == lay.target_object
        for hand in HC.HANDS:
            text = HC.name_hand(lay.instruction, hand)
            assert text == f"{lay.instruction} with your {hand} hand"  # as D-094 asked it
            assert HC.target_in(text) == lay.target_object
    with pytest.raises(ValueError):
        HC.name_hand("put the red can in the black bin", "L")
    with pytest.raises(ValueError):
        HC.target_in("put it in the black bin")


def test_when_the_data_names_the_hand():
    walks = [HC.plan(s, clip=False) for s in range(10_000, 14_000)]
    never = np.mean([w is None for w in walks])
    start = np.mean([w == float("inf") for w in walks if w is not None])
    assert never == pytest.approx(HC.PLAIN, abs=0.02)
    assert start == pytest.approx(HC.FROM_START, abs=0.03)
    way = [w for w in walks if w is not None and np.isfinite(w)]
    assert min(way) >= HC.DISTANCES[0] and max(way) <= HC.DISTANCES[1]
    assert HC.DISTANCES[0] < HC.TRIGGER < HC.DISTANCES[1]
    clips = [HC.plan(s, clip=True) for s in range(14_000, 15_440)]
    assert {c for c in clips if c is not None} == {float("inf")}
    assert np.mean([c is None for c in clips]) == pytest.approx(HC.PLAIN, abs=0.03)
    assert walks[:50] == [HC.plan(s, clip=False) for s in range(10_000, 10_050)]


def walk(target, start=-3.0, end=-0.25, n=100, yaw=0.0) -> np.ndarray:
    pose = np.zeros((n, 7), np.float32)
    pose[:, 0], pose[:, 1] = np.linspace(start, end, n), target[1]
    pose[:, 5], pose[:, 6] = np.sin(yaw / 2), np.cos(yaw / 2)
    return pose


def test_the_first_frame_near_the_target():
    target = (0.15, 0.1, 0.8)
    pose = walk(target)
    k = HC.first_frame(pose, target, 1.25)
    ahead, left = HC.seen_from(pose, target)
    assert ahead[k] <= 1.25 < ahead[k - 1]
    assert left == pytest.approx(0, abs=1e-6)
    assert HC.first_frame(pose, target, float("inf")) == 0
    with pytest.raises(ValueError):  # it looks the other way the whole time
        HC.first_frame(walk(target, yaw=np.pi), target, 1.25)
    # turned to the right, the target is on the left
    _, left = HC.seen_from(walk(target, yaw=-0.3), target)
    assert (left > 0).all()


def answer(ahead, there=5.0, left=1.0) -> dict:
    n = len(ahead)
    return {"ahead": np.array(ahead), "there": np.full(n, there), "left": np.full(n, left)}


@pytest.mark.parametrize(("mode", "hand"), [("read", "left"), ("expert", "right"),
                                            ("left", "left"), ("right", "right")])  # fmt: skip
def test_the_hand_is_named_once_and_kept(mode, hand):
    plain = ["put the red can in the black bin", "the blue bottle goes in the purple bin"]
    cues = HC.Cues(mode, plain, ["right", "right"])
    assert cues.waiting() == [0, 1] and cues.texts == plain
    assert cues.take(0, [0, 1], answer([2.0, 1.3])) == []
    assert cues.take(15, [0, 1], answer([1.2, 1.3])) == [0]
    assert cues.texts == [HC.name_hand(plain[0], hand), plain[1]]
    assert cues.waiting() == [1]
    assert cues.take(30, [1], answer([0.5], there=-1.0)) == []  # near, but not in the picture
    assert cues.take(45, [1], answer([0.9], left=-1.0)) == [1]
    assert cues.given[0].call == 15 and cues.given[0].read == "left"
    assert cues.given[1].read == "right" and cues.waiting() == []
    assert cues.texts[0] == HC.name_hand(plain[0], hand)


# ---- the dataset


def small_dataset(root: Path, seeds: list[int], clip) -> tuple[Path, Path]:
    """An export of a few made-up walks, by the export's own code."""
    pq = pytest.importorskip("pyarrow.parquet")
    out, rec = root / "set", root / "recordings"
    rec.mkdir(parents=True)
    (out / "data/chunk-000").mkdir(parents=True)
    (out / f"videos/chunk-000/{E.VIDEO_KEY}").mkdir(parents=True)
    (out / "meta").mkdir()
    rng, rows, stats, first = np.random.default_rng(0), [], [], 0
    tasks = list(dict.fromkeys(L.sample(s).instruction for s in seeds))
    for i, seed in enumerate(seeds):
        lay, n = L.sample(seed), 120 + i
        pose = walk(lay.object_pos(lay.target_object), n=n)
        np.savez(rec / f"{seed}.npz", root_pose=pose)
        state, action = rng.random((n, 43), np.float32), rng.random((n, 35), np.float32)
        t = tasks.index(lay.instruction)
        pq.write_table(E.episode_table(state, action, i, first, t, 50),
                       out / f"data/chunk-000/episode_{i:06d}.parquet")  # fmt: skip
        (out / f"videos/chunk-000/{E.VIDEO_KEY}/episode_{i:06d}.mp4").write_bytes(b"video %d" % i)
        rows.append({"episode_index": i, "seed": seed, "length": n, "steps": n, "clip": clip,
                     "hand": H.hand_of(lay), "instruction": lay.instruction})  # fmt: skip
        if clip is None:  # as the demonstrations were exported, before there were clips (D-048)
            del rows[-1]["clip"]
        stats.append({"episode_index": i, "stats": {"action": E.numeric_stats(action)}})
        first += n
    info = {"total_chunks": 1, "total_tasks": len(tasks), "total_frames": first}
    (out / "meta/info.json").write_text(json.dumps(info))
    for name in ("modality.json", "stats.json", "relative_stats.json"):
        (out / "meta" / name).write_text(json.dumps({"made": name}))
    E.write_jsonl(out / "meta/episodes_stats.jsonl", stats)
    about = {"name": "set", "frame_step": 1, "decisions": ["D-045"], "episodes": rows,
             "provenance": {}}  # fmt: skip
    (out / "meta/pi_wbc.json").write_text(json.dumps(about))
    return out, rec


@pytest.mark.parametrize("clip", [None, [0, 120]])
def test_only_the_words_change(tmp_path, monkeypatch, clip):
    pq = pytest.importorskip("pyarrow.parquet")
    seeds = list(range(10_000, 10_030))
    old, rec = small_dataset(tmp_path, seeds, clip)
    new = tmp_path / "named"
    argv = ["x", "--dataset", str(old), "--out", str(new), "--workers", "2"]
    monkeypatch.setattr(sys, "argv", argv + (["--recordings", str(rec)] if clip is None else []))
    D.main()
    tasks = {t["task_index"]: t["task"] for t in map(json.loads, (new / "meta/tasks.jsonl").open())}
    about = json.loads((new / "meta/pi_wbc.json").read_text())
    kinds = set()
    for e, line in zip(about["episodes"], (new / "meta/episodes.jsonl").open(), strict=True):
        i, lay, cue = e["episode_index"], L.sample(e["seed"]), e["cue"]
        a, b = (pq.read_table(p / f"data/chunk-000/episode_{i:06d}.parquet") for p in (old, new))
        assert a.schema.equals(b.schema)
        assert all(a[c].equals(b[c]) for c in a.column_names if c not in D.TEXT)
        assert b["task_index"].equals(b[E.TASK_COLUMN])
        words = [tasks[k] for k in b["task_index"].to_pylist()]
        first = len(words) if cue["frame"] is None else cue["frame"]
        assert set(words[:first]) <= {lay.instruction}
        assert set(words[first:]) <= {HC.name_hand(lay.instruction, H.hand_of(lay))}
        assert json.loads(line)["tasks"] == list(dict.fromkeys(words))
        if cue["distance"] is not None:  # on the way: not before the distance drawn
            ahead, _ = HC.seen_from(walk(lay.object_pos(lay.target_object), n=e["steps"]),
                                    lay.object_pos(lay.target_object))  # fmt: skip
            assert ahead[first] <= cue["distance"] + 1e-4 < ahead[first - 1] + 1e-4
        kinds.add("never" if cue["frame"] is None else "start" if cue["frame"] == 0 else "way")
        video = f"videos/chunk-000/{E.VIDEO_KEY}/episode_{i:06d}.mp4"
        assert (old / video).stat().st_ino == (new / video).stat().st_ino
    assert kinds == ({"never", "start", "way"} if clip is None else {"never", "start"})
    for name in ("stats.json", "relative_stats.json", "modality.json"):
        assert (old / "meta" / name).read_bytes() == (new / "meta" / name).read_bytes()
    with pytest.raises(SystemExit):
        D.main()  # the folder exists now


def test_a_video_on_another_mount_is_copied(tmp_path, monkeypatch):
    def no_link(old, new):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    (tmp_path / "a").write_bytes(b"video")
    monkeypatch.setattr(D.os, "link", no_link)
    D.link(tmp_path / "a", tmp_path / "b")
    assert (tmp_path / "b").read_bytes() == b"video"


def test_a_dataset_with_another_hand_is_refused():
    lay = L.sample(10_000)
    wrong = "left" if H.hand_of(lay) == "right" else "right"
    e = {"seed": 10_000, "instruction": lay.instruction, "hand": wrong, "clip": None, "steps": 9}
    with pytest.raises(ValueError, match="expert's hand"):
        D.cue_of(e, None, 1)


# ---- the reader


def test_walk_scenes_come_from_all_along_the_way():
    postures = H.load_postures()
    scenes = H.make_walk(range(16_000, 16_400), postures)
    assert len(scenes) == 400 and len({s["name"] for s in scenes}) == 400
    seen = np.array([s["seen"][s["objects"].index(s["target"])] for s in scenes])
    far = np.array([s["distance"] for s in scenes])
    assert 0.5 < seen.mean() < 0.9 and far.max() > 2.5 and far[seen].min() < 0.7
    for s in scenes[:50]:
        lay, p = L.sample(s["seed"]), s["pose"]
        pose = [p["x"], p["y"], 0.75, 0, 0, np.sin(p["yaw"] / 2), np.cos(p["yaw"] / 2)]
        ahead, _ = HC.seen_from(np.array(pose), lay.object_pos(lay.target_object))
        assert ahead == pytest.approx(s["distance"], abs=1e-3)
    again = H.make_walk(range(16_000, 16_050), postures, 1)
    assert all(a["pose"] != b["pose"] for a, b in zip(scenes, again, strict=False))
    assert range(*H.WALK_LAYOUTS)[-1] in range(*H.SETS["train"])


def test_the_ranger_tells_the_distance_from_the_places():
    torch = pytest.importorskip("torch")
    from pi_wbc.stage3 import hand_probe as P
    from pi_wbc.stage3 import hand_reader as R

    torch.set_num_threads(4)
    postures = H.load_postures()
    model = R.train_ranger(postures, range(16_000, 17_000), 2.5, "cpu", seed=0, steps=1500,
                           views=2, batch=512)  # fmt: skip
    test = [s for s in H.make_walk(range(30_000, 30_400), postures)
            if s["seen"][s["objects"].index(s["target"])]]  # fmt: skip
    uv = P.places(test, postures)
    x = P.reader_input(torch.tensor(np.nan_to_num(uv), dtype=torch.float32),
                       torch.tensor(np.isfinite(uv[..., 0])),
                       torch.tensor(P.target_of(test)))  # fmt: skip
    with torch.no_grad():
        off = np.abs(model(x)[:, 0].numpy() - [s["distance"] for s in test])
    assert np.median(off) < 0.1


def test_a_saved_reader_answers_the_same(tmp_path):
    torch = pytest.importorskip("torch")
    from pi_wbc.stage3 import hand_probe as P
    from pi_wbc.stage3 import hand_reader as R

    torch.manual_seed(0)
    basis = torch.linalg.qr(torch.randn(32, 16))[0]
    reader = R.HandReader(
        torch.randn(32), basis, [P.Finder(6, 16).eval() for _ in range(2)],
        [P.Reader(R.INPUTS).eval() for _ in range(2)],
        [P.Reader(R.INPUTS, R.RANGER).eval() for _ in range(2)], "mark",
    )  # fmt: skip
    reader.save(tmp_path / "reader.pt")
    again = R.HandReader.load(tmp_path / "reader.pt", "cpu")
    x, targets = (
        torch.randn(5, 6, 32),
        ["red_can", "blue_bottle", "red_can", "green_can", "red_can"],
    )
    a, b = reader.answer(x, targets), again.answer(x, targets)
    assert again.mark == "mark" and set(a) == {"left", "ahead", "there"}
    for k in a:
        assert a[k].shape == (5,) and a[k] == pytest.approx(b[k])
    one = again.answer(x[1:2], targets[1:2])  # alone as in a batch
    assert [one[k][0] for k in a] == pytest.approx([a[k][1] for k in a], abs=1e-4)


def calls(n=40, hand_right=1.0, seen_at=1.2, never=0.0):
    """Made-up demonstrations and a reader that answers as asked."""
    rng, rows, out = np.random.default_rng(0), [], {"ahead": [], "there": [], "left": []}
    for i in range(n):
        lay = L.sample(10_000 + i)
        hand, good = H.hand_of(lay), rng.random() < hand_right
        for k, d in enumerate((2.5, 2.0, 1.5, seen_at, 0.6)):
            rows.append({"seed": 10_000 + i, "frame": 15 * k, "instruction": lay.instruction,
                         "hand": hand, "distance": d})  # fmt: skip
            out["ahead"].append(d if d == seen_at else 1.3)
            out["there"].append(-1.0 if i < never * n else 1.0)
            out["left"].append(1.0 if (hand == "left") == good else -1.0)
    return rows, {k: np.array(v) for k, v in out.items()}


@pytest.mark.parametrize(
    ("pairs", "made", "ready"),
    [
        (0.9, {}, True),
        (0.79, {}, False),
        (0.9, {"hand_right": 0.5}, False),
        (0.9, {"seen_at": 0.7}, False),  # named too late
        (0.9, {"never": 0.1}, False),
    ],
)
def test_when_the_reader_is_ready(pairs, made, ready):
    rows, answers = calls(**made)
    t = RD.trigger(rows, answers)
    assert RD.ready(pairs, t) is ready
    assert t["episodes"] == 40
    assert all(x["ahead"] == made.get("seen_at", 1.2) for x in t["told"])


# ---- steering


def episode(used, solved=True, read="left", told=True):
    cue = {"read": read, "pelvis": [0.0, 0.0, 0.7]} if told else None
    return {"used": used, "solved": solved, "cue": cue}


def test_the_kinds_of_a_layout():
    want = {("left", "right"): "followed both", ("right", "left"): "reversed both",
            ("left", "left"): "left twice", ("right", "right"): "right twice",
            (None, "right"): "no arm raised"}  # fmt: skip
    for (a, b), kind in want.items():
        assert S.kind(episode(a), episode(b)) == kind
    assert S.kind(episode("left", told=False), episode("right")) == "never told"


def test_a_model_that_ignores_the_words_does_not_steer():
    """Its two runs use hands that have nothing to do with the words, so it follows both as often
    as it reverses both; one that listens in a third of the layouts is found."""
    rng, found = np.random.default_rng(0), []
    for _ in range(200):
        a, b = rng.random((2, 2, 128)) < 0.3  # left or not, in the run told left and the other
        found.append(S.steering((a & ~b).astype(float) - (~a & b))["steers"])
    assert np.mean(found) < 0.05
    score = (rng.random((2, 128)) < 0.33).astype(float)
    assert S.steering(score)["steers"]
    assert not S.steering(np.stack([score[0], -0.1 * score[0]]))["steers"]  # one model does not


def test_other_ways_to_name_the_hand_come_from_the_same_runs():
    pairs = [(episode("left", True, "left"), episode("right", False, "left")),
             (episode("left", False, "right"), episode("right", True, "right")),
             (episode("left", True, "left"), episode("right", False, "left")),
             (episode("left", False, told=False), episode("left", False, told=False))]  # fmt: skip
    c = S.choices(pairs, ["left", "right", "right", "right"])
    assert c["read from the picture"] == 0.75 and c["the expert's"] == 0.5
    assert c["always right"] == 0.25 and c["always left"] == 0.5
    assert c["read as the expert"] == 0.75


# ---- the comparison


@pytest.mark.parametrize(
    ("by_seed", "ci95", "validation", "test"),
    [
        ([4.0, 3.0], (-0.5, 7.5), True, False),
        ([2.0, 3.0], (0.5, 4.5), False, True),  # too small to run the test for
        ([9.0, -1.0], (1.0, 7.0), False, False),
    ],
)
def test_the_two_rules(by_seed, ci95, validation, test):
    g = {"by_seed": by_seed, "mean": float(np.mean(by_seed)), "ci95": ci95}
    assert C.verdict(g, "validation") is validation
    assert C.verdict(g, "test") is test


def test_the_old_runs_are_taken_and_others_refused(tmp_path):
    old = Path(__file__).parents[1] / "results/walk_fix/validation"
    run = C.load(old, "run8-ours", 1, "validation")
    assert sum(r["label"] == "success" for r in run["results"]) == 192
    run |= {"hand_cue": "read", "cue_distance": 1.25}
    for r in run["results"]:
        r["cue"] = {"hand": "left", "expert": "left"}
    path = tmp_path / "run10-read-p1.json"
    path.write_text(json.dumps(run))
    assert C.told([C.load(tmp_path, "run10-read", 1, "validation")])["named"] == 256
    for change in ({"hand_cue": "expert"}, {"cue_distance": 1.0}, {"policy_seed": 2}):
        path.write_text(json.dumps(run | change))
        with pytest.raises(ValueError, match=next(iter(change))):
            C.load(tmp_path, "run10-read", 1, "validation")


def test_no_stage_reuses_layouts():
    first, last = C.STAGES["test"]
    assert L.split_of(first) == L.split_of(last) == "test2"
    assert L.split_of(50_500) == L.split_of(50_627) == "dev"
