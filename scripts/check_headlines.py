"""Recount the front page's main numbers from the result files, with nothing to install.

    python3 scripts/check_headlines.py          (from anywhere; Python 3.9 or newer)

Each check counts episodes in results/, writes the sentence the README should then contain, and
looks for it there. A result file with a missing, repeated or unexpected layout is an error. The
simulation itself is not run again: this shows that the page matches the recorded results.

Not covered: what needs more than counting, such as the tracking errors, the turn rates, the audit
and the walking clips.
"""

import gzip
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
VALIDATION = range(40_000, 40_256)
DEVELOPMENT = range(50_000, 50_096)
TEST = range(60_384, 60_768)
WALK_FIX_TEST = range(60_768, 61_000)
OURS, NVIDIAS = ("run2-ours", "run6-ours"), ("run5-nvidia", "run7-nvidia")


def load(path):
    path = RESULTS / path
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def check_layouts(seeds, expected, name):
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{name}: a layout is there twice")
    if set(seeds) != set(expected):
        raise ValueError(f"{name}: layouts are missing or unexpected")


def solved(path, expected=VALIDATION):
    """Layouts solved in one GR00T run."""
    rows = load(path)["results"]
    check_layouts([r["seed"] for r in rows], expected, path)
    return sum(r["label"] == "success" for r in rows)


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def percent(k, n):
    return f"{100 * k / n:.0f}%"


def span(counts, n=256):
    return f"{100 * min(counts) / n:.0f}-{100 * max(counts) / n:.0f}%"


def test_result():
    k = solved("stage4/closed_loop/run2-ck20000-test.json", TEST)
    lo, hi = wilson(k, 384)
    yield f"{100 * k / 384:.1f}%"
    yield f"(95% CI {100 * lo:.1f}-{100 * hi:.1f}%)"


def balance():
    """Falls without kicks, and the kicks of 2.5 m/s survived by each training seed."""
    falls = episodes = 0
    for seed in (1, 2, 3):
        for condition in ("nominal", "friction_0.4", "payload_1kg", "delay_20ms", "noise"):
            name = f"stage1/full_range_long_test/full-range-long-s{seed}-{condition}.json.gz"
            rows = load(name)["episodes"]
            episodes += len(rows)
            falls += sum(bool(e["fell"]) for e in rows)
    yield f"{falls} fall"
    yield f"in {episodes:,} MuJoCo test episodes without kicks"
    for seed in (1, 2, 3):
        name = f"stage1/full_range_long_test/push/full-range-long-s{seed}-push_2.5.json.gz"
        run = load(name)
        # a kick was given if the robot was still up when it came
        kicks = sum(
            not e["fell"] or t < e["fall_time_s"] - 1e-6
            for e in run["episodes"]
            for t in run["condition_settings"]["push_times"]
        )
        survived = 1 - sum(bool(e["fell"]) for e in run["episodes"]) / kicks
        if survived < 0.95:
            raise ValueError(f"{name}: only {survived:.1%} of kicks survived")
    yield "kicks survived at least 95% of the time by the controller alone"


def gap():
    """GR00T alone, and after the expert's approach."""
    alone, after = (
        {
            pair: [solved(f"stage5/{part}/{run}-p{p}.json") for run in pair for p in (1, 2)]
            for pair in (OURS, NVIDIAS)
        }
        for part in ("pairs", "handover")
    )
    yield f"Through mine it solves {span(alone[OURS])} of the validation layouts"
    yield f"through NVIDIA's, {span(alone[NVIDIAS])}"
    yield f"NVIDIA's controller go to {span(after[NVIDIAS])}"
    yield f"mine go to {span(after[OURS])}"


def expert():
    """The expert's live runs beside GR00T's, and its larger comparison."""
    run = {(r["controller"], r["condition"], r["min_turn"]): r for r in part_d_runs()}
    k = run["nvidia", "normal", 0.15]["labels"].count("success")
    yield f"close to the expert's {percent(k, 256)}"
    a = load("stage3/dataset/train-v1-nvidia-manifest.json")
    b = load("stage3/dataset/train-v1-manifest.json")
    yield (
        f"({100 * a['successes'] / a['recorded']:.1f}% against"
        f" {100 * b['successes'] / b['recorded']:.1f}%)"
    )
    yield f"a larger set of {a['recorded']:,} layouts"


def stops():
    """How far to the side of the expert's place GR00T stops, and what it solves from there."""
    near, far = {}, []
    for pair in (OURS, NVIDIAS):
        rows = []
        for run in pair:
            for p in (1, 2):
                name = f"stage5/pairs/{run}-p{p}-stance.json"
                episodes = load(name)["episodes"]
                check_layouts([e["seed"] for e in episodes], VALIDATION, name)
                rows += [e for e in episodes if "off_side" in e]  # the arm came up
        off = [(abs(e["off_side"]), e["label"] == "success") for e in rows]
        close = [ok for d, ok in off if d <= 0.06]
        near[pair] = percent(sum(close), len(close)), percent(len(close), len(off)), len(off)
        far += [ok for d, ok in off if d >= 0.10]
    solve = f"they solve {near[OURS][0]} and {near[NVIDIAS][0]} of episodes"
    yield f"Within 6 cm to either side {solve}"
    yield f"from 10 cm or more, {sum(far)} of {len(far)}"
    yield f"Mine stop within 6 cm in {near[OURS][1]} of episodes, NVIDIA's in {near[NVIDIAS][1]}"
    yield f"{near[OURS][2]:,} episodes on the left and {near[NVIDIAS][2]:,} on the right"


def failures():
    runs = load("stage5/failures/table.json")["runs"]
    share = []
    for who in ("ours", "nvidia"):
        s = runs[f"alone-{who}-pooled"]["summary"]
        share.append(percent(s["by_place"]["walk"], s["failed"]))
    yield f"{share[0]} of failures through my controller, {share[1]} through NVIDIA's"


def part_d_runs():
    runs = load("stage5/conditions/labels.json")
    keys = [(r["split"], r["min_turn"], r["controller"], r["condition"]) for r in runs]
    if len(set(keys)) != 55 or len(runs) != 55:
        raise ValueError("labels.json: expected 55 different runs")
    for run, key in zip(runs, keys):  # noqa: B905 (strict= needs Python 3.10)
        check_layouts(run["layouts"], VALIDATION, key)
        if len(run["labels"]) != len(run["layouts"]):
            raise ValueError(f"{key}: not one label per layout")
    return runs


def randomization():
    k = {
        (r["controller"], r["condition"]): r["labels"].count("success")
        for r in part_d_runs()
        if r["min_turn"] == 0.3
    }

    def three(kind, condition):
        a, b, c = (k[f"{kind}-s{seed}", condition] for seed in (1, 2, 3))
        return f"{a}, {b} and {c}"

    yield f"the randomized controllers solve {three('ours', 'delay-50')} of 256 layouts"
    if any(k[f"plain-s{s}", "delay-50"] for s in (1, 2, 3)):
        raise ValueError("a controller without randomization solves a layout with the delay")
    yield "Without randomization all three solve none"
    yield f"they solve {three('ours', 'floor-0.2')}, against {three('plain', 'floor-0.2')}"
    ahead = [
        c
        for c in ("normal", "kick-0.2", "floor-0.2", "delay-50", "mass-6")
        if all(k[f"ours-s{s}", c] > k[f"plain-s{s}", c] for s in (1, 2, 3))
    ]
    if ahead != ["floor-0.2", "delay-50"]:
        raise ValueError(f"all three seeds are ahead in {ahead}")
    yield "Elsewhere the training seeds disagree"
    yield f"my three controllers solve {three('ours', 'normal')} of 256"


def development_kicks():
    runs = {r["condition"]: r for r in load("stage5/conditions/labels-dev.json")}
    for name, run in runs.items():
        check_layouts(run["layouts"], DEVELOPMENT, name)
    kicked = runs["kick-0.5"]["labels"]
    if "fell" in kicked:
        raise ValueError("a robot fell with kicks of 0.5 m/s")
    yield "Kicks of 0.5 m/s never made the robot fall"
    a = runs["normal"]["labels"].count("success")
    yield f"from {a} to {kicked.count('success')} of 96 development layouts"


def progress():
    first = solved("stage4/closed_loop/run1-ck18000-val-newlight.json")
    yield f"The first GR00T solved {first} of 256 layouts"
    late, same = (solved(f"stage4/closed_loop/run2-ck{c}-val.json") for c in (20000, 18000))
    yield f"took it to {late} of 256 ({same} at the same training step)"
    swapped = {
        solved("stage4/closed_loop/run2-ck20000-val-nvidia.json"),
        solved("stage4/closed_loop/run5-ck20000-val-ours.json"),
    }
    if swapped != {0}:
        raise ValueError("a swapped model solves a layout")
    yield "Swapped, it solves 0 of 256, in both directions"
    a, b = (solved(f"stage4/closed_loop/run4-ck20000-val-{who}.json") for who in ("ours", "nvidia"))
    yield f"solves {a} through mine and {b} through NVIDIA's"


def walk_fix():
    """GR00T without and with the correction clips. The interval is read, not recounted."""
    seeds = (("run2-ours", "run8-ours"), ("run6-ours", "run9-ours"))  # without, with
    stalls = load("walk_fix/test-stalls.json.gz")["episodes"]
    won = {
        run: sum(solved(f"walk_fix/test/{run}-p{p}.json", WALK_FIX_TEST) for p in (1, 2))
        for pair in seeds
        for run in pair
    }
    n = 2 * len(WALK_FIX_TEST)
    before, after = (sum(won[pair[i]] for pair in seeds) for i in (0, 1))
    gain = f"{100 * (after - before) / (2 * n):.1f}"
    yield f"{percent(before, 2 * n)} → {percent(after, 2 * n)}"
    lo, hi = load("walk_fix/test.json")["gains"]["ci95"]
    yield f"(gain {gain} points, 95% CI {lo:.1f}-{hi:.1f})"
    yield f"Success rose from {percent(before, 2 * n)} to {percent(after, 2 * n)}"
    yield f"a gain of {gain} points (95% interval {lo:.1f} to {hi:.1f})"
    a, b = (f"{100 * (won[new] - won[old]) / n:.1f}" for old, new in seeds)
    yield f"The two training seeds gained {a} and {b} points"
    rows = {}
    for run in won:
        rows[run] = []
        for p in (1, 2):
            name = f"{run}-p{p}"
            check_layouts([e["seed"] for e in stalls[name]], WALK_FIX_TEST, name)
            rows[run] += stalls[name]
    stopped = [sum(e["speed"] is not None for s in seeds for e in rows[s[i]]) for i in (0, 1)]
    yield f"in {stopped[0]} of {2 * n} episodes before and in {stopped[1]} after"
    failed = [e for s in seeds for e in rows[s[1]] if e["label"] != "success"]
    late = sum(e["arm_up_s"] is not None for e in failed)
    yield f"Of the {len(failed)} failures that remain, {late} come after an arm goes up"


CHECKS = (
    test_result, balance, gap, expert, stops, failures, randomization, development_kicks, progress,
    walk_fix,
)  # fmt: skip


def plain(text):
    """The words of a page, without emphasis marks and line breaks."""
    return re.sub(r"\s+", " ", re.sub(r"\*+", "", text))


def main():
    page = plain((ROOT / "README.md").read_text(encoding="utf-8"))
    wrong = done = 0
    for check in CHECKS:
        for sentence in check():
            done += 1
            found = sentence in page
            wrong += not found
            print(("ok       " if found else "NOT THERE") + "  " + sentence)
    print(f"{done - wrong} of {done} statements match the README")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
