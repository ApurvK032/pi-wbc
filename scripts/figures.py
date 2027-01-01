"""Figures for the README and results/stage1/README.md, from the result files in results/.

    .venv/bin/python scripts/figures.py          (from the repository root)

Writes results/figures/<name>-light.png and <name>-dark.png (transparent background, ink for
GitHub's light and dark themes):

- turning: turn rate reached in place against the rate asked, MuJoCo turn sweep, before and
  after the longer full-range teacher training (D-026 against D-028).
- kicks: share of kicks survived against kick speed, MuJoCo test seeds, the B2 students
  (D-022) against the stage 1 controller (D-028).
- ablation: falls on the MuJoCo test seeds when one part of training is switched off (step 6).
- tracking: one run through a sequence of commands in MuJoCo, asked against reached, and the
  footfalls (scripts/tracking_trace.py).
- training: the teachers' curriculum level and turn-rate error over training (D-022 to D-028;
  scripts/teacher_curves.py).
- engines: tracking errors of the stage 1 controller on Newton, PhysX and the two MuJoCo models.
- falls: falls per test condition on the MuJoCo test seeds, three generations of students.
- stage3: the scripted expert through our controller and NVIDIA's: failures on the matched
  layouts (D-046), and its commands replayed open loop at 50 and 25 Hz (D-048).
- stance: where the robot stops at the table and how often it then solves the layout, the
  GR00T models trained through our controller against those through NVIDIA's (D-068).
- stops: the same stops seen from above, one dot per episode (D-068).
- handover: layouts solved by GR00T alone, by GR00T after the expert's walk-up, and by the
  expert, for the pairs on our controller and on NVIDIA's (D-069).
- conditions: the expert's success in part D's five conditions, each training seed with and
  without randomization, and NVIDIA's controller (D-078).
- failures: where failed episodes went wrong first, GR00T alone and after the expert's
  walk-up, for the pairs on our controller and on NVIDIA's (D-070).
- withdrawal: how often the hand touches another object when the expert's withdrawal is computed
  again with parts of the body's motion swapped between the controllers (D-076).
- corrections: layouts solved and stops in the wrong place on the walk fix's test layouts, each
  training seed without and with the 1,000 correction clips (D-090, D-091).
- system: the two layers and what passes between them (a drawing, no data).
- progress: GR00T's success from the first try to the test layouts, beside the scripted
  expert (D-054 to D-057).

    .venv/bin/python scripts/figures.py stage3   (only the named figures)
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from pi_wbc.provenance import load_json
from pi_wbc.sim2sim.evaluate import kick_counts

R = Path("results/stage1")
OUT = Path("results/figures")
SEEDS = (1, 2, 3)

# Reference palette (slots 1 and 2 of the validated categorical order) and chart ink.
THEMES = {
    "light": {
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
        "after": "#2a78d6",
        "before": "#eb6834",
        "third": "#1baf7a",
        "ramp": ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
    },
    "dark": {
        "ink": "#f0efec",
        "ink2": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#383835",
        "after": "#3987e5",
        "before": "#d95926",
        "third": "#199e70",
        "ramp": ["#104281", "#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb"],
    },
}


def style(ax, t):
    ax.set_facecolor("none")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["axis"])
    ax.tick_params(colors=t["ink2"], labelsize=9, length=0, pad=6)
    ax.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def finish(fig, ax, t, title, subtitle):
    fig.patch.set_alpha(0)
    ax.set_title(title, loc="left", color=t["ink"], fontsize=12, fontweight="bold", pad=24)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, color=t["ink2"], fontsize=9, va="bottom")


# --- turning -----------------------------------------------------------------------------


def sweep_in_place(path: Path, policy_filter=None) -> dict[float, float]:
    """Mean turn rate reached over both MuJoCo models, per in-place command."""
    rows = [r for r in load_json(path)["rows"] if r["command"][0] == 0.0]
    if policy_filter:
        rows = [r for r in rows if policy_filter(r["policy"])]
    out: dict[float, list[float]] = {}
    for r in rows:
        out.setdefault(r["command"][2], []).append(r["achieved_yaw_rate"])
    assert all(len(v) == 2 for v in out.values()), path
    return {k: sum(v) / 2 for k, v in sorted(out.items())}


def turning(t, mode):
    before = [
        sweep_in_place(R / f"full_range/turn_sweep/turn_sweep_s{s}.json", lambda p: "25" in p)
        for s in SEEDS
    ]
    after = [
        sweep_in_place(R / f"full_range_long/turn_sweep/turn_sweep_long-s{s}.json") for s in SEEDS
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    style(ax, t)
    xs = sorted(before[0])
    ax.plot([0, 1.05], [0, 1.05], color=t["muted"], linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(0.93, 0.98, "asked", color=t["muted"], fontsize=9, ha="right", va="bottom", rotation=0)
    for runs, key, label in (
        (before, "before", "1000 iterations (D-026)"),
        (after, "after", "7000 iterations (D-028)"),
    ):
        mean = [sum(r[x] for r in runs) / 3 for x in xs]
        lo = [min(r[x] for r in runs) for x in xs]
        hi = [max(r[x] for r in runs) for x in xs]
        ax.fill_between(xs, lo, hi, color=t[key], alpha=0.18, linewidth=0)
        ax.plot(
            xs,
            mean,
            color=t[key],
            linewidth=2,
            marker="o",
            markersize=6,
            label=label,
            markeredgecolor="none",
        )
        ax.text(xs[-1] + 0.02, mean[-1], label, color=t["ink"], fontsize=9, va="center")
    ax.set_xlim(0.15, 1.42)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(xs)
    ax.set_xlabel("turn rate asked, in place (rad/s)", color=t["ink2"], fontsize=9)
    ax.set_ylabel("turn rate reached (rad/s)", color=t["ink2"], fontsize=9)
    leg = ax.legend(
        loc="upper left", frameon=False, fontsize=9, title="teacher trained at full ranges for"
    )
    plt.setp(leg.get_texts(), color=t["ink"])
    leg.get_title().set_color(t["ink2"])
    leg.get_title().set_fontsize(9)
    finish(
        fig,
        ax,
        t,
        "Longer teacher training brings turning back",
        "MuJoCo turn sweep, mean of both robot models; "
        "line: mean of 3 training seeds, band: their range",
    )
    fig.tight_layout()
    fig.savefig(OUT / f"turning-{mode}.png", transparent=True)
    plt.close(fig)


# --- kicks -------------------------------------------------------------------------------

KICKS = ("0.5", "1.0", "1.5", "2.0", "2.5", "3.0")


def kicks_survived(path: Path) -> float | None:
    try:
        d = load_json(path)
    except (OSError, ValueError):  # missing, or a run still going
        return None
    falls, given = kick_counts(d["episodes"], d["condition_settings"]["push_times"])
    return 1 - falls / given


def kicks(t, mode):
    recipes = (
        ("before", "B2 students (D-022)", R / "speed_fix_test/push", "speed-fine05"),
        ("after", "stage 1 controller (D-028)", R / "full_range_long_test/push", "full-range-long"),
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    style(ax, t)
    xs = [float(k) for k in KICKS]
    ax.axhline(95, color=t["muted"], linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(0.55, 95.6, "95% of kicks survived", color=t["muted"], fontsize=9, va="bottom")
    for key, label, folder, prefix in recipes:
        per = [
            [kicks_survived(folder / f"{prefix}-s{s}-push_{k}.json.gz") for k in KICKS]
            for s in SEEDS
        ]
        if any(v is None for row in per for v in row):
            print(f"kicks: {label} incomplete, left out")
            continue
        mean = [100 * sum(per[i][j] for i in range(3)) / 3 for j in range(len(KICKS))]
        lo = [100 * min(per[i][j] for i in range(3)) for j in range(len(KICKS))]
        hi = [100 * max(per[i][j] for i in range(3)) for j in range(len(KICKS))]
        ax.fill_between(xs, lo, hi, color=t[key], alpha=0.18, linewidth=0)
        ax.plot(
            xs,
            mean,
            color=t[key],
            linewidth=2,
            marker="o",
            markersize=6,
            label=label,
            markeredgecolor="none",
        )
        ax.text(xs[-1] + 0.06, mean[-1], label, color=t["ink"], fontsize=9, va="center")
    ax.set_xlim(0.35, 4.2)
    ax.set_ylim(60, 101)
    ax.set_xticks(xs)
    ax.set_xlabel(
        "kick: speed added to the pelvis in a random horizontal direction (m/s)",
        color=t["ink2"],
        fontsize=9,
    )
    ax.set_ylabel("kicks survived (%)", color=t["ink2"], fontsize=9)
    leg = ax.legend(loc="lower left", frameon=False, fontsize=9)
    plt.setp(leg.get_texts(), color=t["ink"])
    finish(
        fig,
        ax,
        t,
        "Push recovery in plain MuJoCo",
        "MuJoCo test seeds, 5 kicks per episode; line: mean of 3 training seeds, band: range",
    )
    fig.tight_layout()
    fig.savefig(OUT / f"kicks-{mode}.png", transparent=True)
    plt.close(fig)


# --- ablation ----------------------------------------------------------------------------

ABLATIONS = (
    ("nothing (full recipe)", R / "student_test_ramp", "ts-full-ramp"),
    ("kicks", R / "ablation_test", "abl-pushes"),
    ("friction", R / "ablation_test", "abl-friction"),
    ("masses", R / "ablation_test", "abl-mass"),
    ("motor gains", R / "ablation_test", "abl-actuators"),
    ("action delay", R / "ablation_test", "abl-latency"),
    ("sensor noise", R / "ablation_test", "abl-sensor-noise"),
    ("all six groups", R / "ablation_test", "abl-none"),
    ("curriculum", R / "ablation_test", "abl-curriculum"),
    ("teacher (PPO alone)", R / "ablation_test", "abl-teacher"),
)
CONDITIONS = (
    ("sensor noise", "noise"),
    ("1 kg per hand", "payload_1kg"),
    ("20 ms delay", "delay_20ms"),
    ("1 m/s kicks", "push_1.0"),
    ("2 m/s kicks", "push_2.0"),
)


def fall_rate(folder: Path, prefix: str, cond: str) -> float:
    falls = n = 0
    for s in SEEDS:
        d = load_json(folder / f"{prefix}-s{s}-{cond}.json.gz")
        falls += sum(x["falls"] for x in d["summary"])
        n += sum(x["episodes"] for x in d["summary"])
    return 100 * falls / n


def ablation(t, mode):
    grid = [[fall_rate(f, p, c) for _, c in CONDITIONS] for _, f, p in ABLATIONS]
    cmap = LinearSegmentedColormap.from_list("seq", t["ramp"])
    norm = LogNorm(vmin=0.01, vmax=100)
    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=150)
    ax.set_facecolor("none")
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            c = cmap(norm(max(v, 0.01)))
            ax.add_patch(plt.Rectangle((j + 0.03, i + 0.04), 0.94, 0.92, color=c, linewidth=0))
            lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
            txt = f"{v:.1f}%" if v >= 1 else (f"{v:.2f}%" if v > 0 else "0%")
            ax.text(
                j + 0.5,
                i + 0.5,
                txt,
                ha="center",
                va="center",
                fontsize=9,
                color="#0b0b0b" if lum > 0.5 else "#ffffff",
            )
    ax.set_xlim(0, len(CONDITIONS))
    ax.set_ylim(len(ABLATIONS), 0)
    ax.set_xticks([j + 0.5 for j in range(len(CONDITIONS))], [c for c, _ in CONDITIONS])
    ax.set_yticks([i + 0.5 for i in range(len(ABLATIONS))], [a for a, _, _ in ABLATIONS])
    ax.xaxis.tick_top()
    ax.tick_params(colors=t["ink"], labelsize=9, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.axhline(1, color=t["ink2"], linewidth=1)
    ax.axhline(8, color=t["ink2"], linewidth=1)
    ax.text(
        -0.012,
        1.0,
        "trained without",
        transform=ax.transAxes,
        color=t["ink2"],
        fontsize=9,
        ha="right",
        va="bottom",
        style="italic",
    )
    fig.patch.set_alpha(0)
    fig.text(
        0.02,
        0.975,
        "What each part of training buys",
        color=t["ink"],
        fontsize=12,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.02,
        0.928,
        "Episodes that fell on the MuJoCo test seeds, 3 training seeds pooled (13,200 per cell)",
        color=t["ink2"],
        fontsize=9,
        va="top",
    )
    fig.subplots_adjust(left=0.2, right=0.98, top=0.80, bottom=0.02)
    fig.savefig(OUT / f"ablation-{mode}.png", transparent=True)
    plt.close(fig)


# --- tracking ----------------------------------------------------------------------------

SEGMENTS = (
    (0, 2, "stand"),
    (2, 6, "walk 0.5"),
    (6, 10, "walk 1.0"),
    (10, 14, "walk + turn"),
    (14, 18, "turn in place"),
    (18, 21, "sideways"),
    (21, 25, "crouch"),
    (25, 28, "stand"),
)


def moving_average(x: list[float], n: int) -> list[float]:
    out, acc = [], 0.0
    for i, v in enumerate(x):
        acc += v
        if i >= n:
            acc -= x[i - n]
        out.append(acc / min(i + 1, n))
    # centre the window
    shift = n // 2
    return out[shift:] + [out[-1]] * shift


def tracking(t, mode, seed=2):
    d = load_json(R / f"full_range_long/tracking_trace_s{seed}.json.gz")
    rows = d["rows"]
    ts = [r["t"] for r in rows]
    panels = (
        ("forward speed\n(m/s)", [r["command"][0] for r in rows], [r["vx"] for r in rows]),
        ("sideways speed\n(m/s)", [r["command"][1] for r in rows], [r["vy"] for r in rows]),
        ("turn rate\n(rad/s)", [r["command"][2] for r in rows], [r["yaw_rate"] for r in rows]),
        ("pelvis height\n(m)", [r["height_command"] for r in rows], [r["height"] for r in rows]),
    )
    fig, axes = plt.subplots(
        5,
        1,
        figsize=(7.6, 7.4),
        dpi=150,
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 1, 1, 0.55], "hspace": 0.18},
    )
    for ax, (label, asked, reached) in zip(axes, panels, strict=False):
        style(ax, t)
        ax.plot(ts, reached, color=t["after"], linewidth=0.8, alpha=0.35)
        ax.plot(ts, moving_average(reached, 25), color=t["after"], linewidth=2, label="reached")
        ax.plot(ts, asked, color=t["ink"], linewidth=1.3, linestyle=(0, (4, 2)), label="asked")
        ax.set_ylabel(label, color=t["ink2"], fontsize=8.5)
        ax.yaxis.set_label_coords(-0.07, 0.5)
    axes[1].set_ylim(-0.2, 0.5)
    axes[3].set_ylim(0.5, 0.85)
    # footfalls
    ax = axes[4]
    style(ax, t)
    ax.grid(False)
    dt = d["policy_dt"]
    for i, y in enumerate((1, 0)):  # left foot on top
        spans, start = [], None
        for r in rows:
            down = r["feet_down"][i]
            if down and start is None:
                start = r["t"] - dt
            if not down and start is not None:
                spans.append((start, r["t"] - dt - start))
                start = None
        if start is not None:
            spans.append((start, rows[-1]["t"] - start))
        ax.broken_barh(
            spans, (y + 0.15, 0.7), color=t["after"] if i == 0 else t["before"], linewidth=0
        )
    ax.set_yticks([0.5, 1.5], ["right foot", "left foot"])
    ax.set_ylim(0, 2)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("time (s)", color=t["ink2"], fontsize=9)
    ax.set_xlim(0, 28)
    ax.set_xticks(range(0, 29, 2))
    for a in axes:
        for x0, _, _ in SEGMENTS[1:]:
            a.axvline(x0, color=t["axis"], linewidth=0.8)
    for x0, x1, name in SEGMENTS:
        axes[0].text(
            (x0 + x1) / 2,
            1.04,
            name,
            transform=axes[0].get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8,
            color=t["ink2"],
        )
    leg = axes[0].legend(loc="center right", frameon=False, fontsize=8.5)
    plt.setp(leg.get_texts(), color=t["ink"])
    fig.patch.set_alpha(0)
    fig.text(
        0.02,
        0.985,
        "Following a sequence of commands in plain MuJoCo",
        color=t["ink"],
        fontsize=12,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.02,
        0.955,
        f"Stage 1 controller (training seed {seed}) on MuJoCo Menagerie's G1, "
        "nominal robot; thick line: 0.5 s moving average",
        color=t["ink2"],
        fontsize=9,
        va="top",
    )
    fig.subplots_adjust(left=0.15, right=0.98, top=0.88, bottom=0.07)
    fig.savefig(OUT / f"tracking-{mode}.png", transparent=True)
    plt.close(fig)


# --- training ----------------------------------------------------------------------------


def training(t, mode):
    d = load_json(R / "full_range_long/teacher_training.json.gz")
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(7.6, 5.4),
        dpi=150,
        sharex=True,
        gridspec_kw={"height_ratios": [0.7, 1.3], "hspace": 0.12},
    )
    colors = (t["after"], t["before"], t["third"])
    for (seed, run), color in zip(d["seeds"].items(), colors, strict=True):
        it = run["iteration"]
        for ax, key, n in ((ax1, "curriculum_level", 1), (ax2, "turn_rate_error", 100)):
            ys = [v if v is not None else float("nan") for v in run[key]]
            ax.plot(it, moving_average(ys, n), color=color, linewidth=1.6, label=f"seed {seed}")
    for ax in (ax1, ax2):
        style(ax, t)
        ax.axvspan(0, 2999, color=t["grid"], alpha=0.45, linewidth=0)
        for x in (2999, 3999):
            ax.axvline(x, color=t["muted"], linewidth=1, linestyle=(0, (4, 3)))
    ax1.set_ylabel("curriculum level", color=t["ink2"], fontsize=8.5)
    ax2.set_ylabel("turn-rate error in training (rad/s)", color=t["ink2"], fontsize=8.5)
    for ax in (ax1, ax2):
        ax.yaxis.set_label_coords(-0.07, 0.5)
    ax2.set_ylim(0.6, 1.1)
    ax1.set_ylim(0, 1.05)
    ax2.set_xlabel("PPO iteration (4096 robots each)", color=t["ink2"], fontsize=9)
    ax2.set_xlim(0, 10000)
    top = ax1.get_xaxis_transform()
    ax1.text(
        1500,
        1.04,
        "first training (D-022)",
        transform=top,
        ha="center",
        va="bottom",
        fontsize=8,
        color=t["ink2"],
    )
    ax1.text(
        6500,
        1.04,
        "at the full command ranges: 7000 iterations (D-028)",
        transform=top,
        ha="center",
        va="bottom",
        fontsize=8,
        color=t["ink2"],
    )
    ax2.text(
        4080,
        1.08,
        "1000 iterations:\nstopped here before (D-024)",
        ha="left",
        va="top",
        fontsize=8,
        color=t["muted"],
    )
    leg = ax2.legend(loc="upper right", frameon=False, fontsize=8.5)
    plt.setp(leg.get_texts(), color=t["ink"])
    fig.patch.set_alpha(0)
    fig.text(
        0.02,
        0.985,
        "The teachers keep improving their turning long after the ranges are full",
        color=t["ink"],
        fontsize=12,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.02,
        0.945,
        "Teacher training, 3 seeds; turn-rate error on random training commands, "
        "100-iteration average",
        color=t["ink2"],
        fontsize=9,
        va="top",
    )
    fig.subplots_adjust(left=0.17, right=0.98, top=0.85, bottom=0.1)
    fig.savefig(OUT / f"training-{mode}.png", transparent=True)
    plt.close(fig)


# --- engines -----------------------------------------------------------------------------

ENGINE_MEASURES = (
    ("speed error (m/s)\nwalking 0.5 m/s", "walk_0.5", "lin_err_mean"),
    ("speed error (m/s)\nwalking 1 m/s", "walk_1.0", "lin_err_mean"),
    ("speed error (m/s)\nsideways 0.3 m/s", "side_0.3", "lin_err_mean"),
    ("turn-rate error (rad/s)\nturning 0.8 rad/s in place", "turn_0.8", "ang_err_mean"),
)


def engines(t, mode):
    def isaac(engine, s):
        rows = json.loads((R / f"physx/long-s{s}-{engine}-50.json").read_text())["summary"]
        return {r["scenario"]: r for r in rows}

    def mujoco(model, s):
        path = R / f"full_range_long/full-range-long-s{s}-nominal.json"
        rows = json.loads(path.read_text())["summary"]
        return {r["scenario"]: r for r in rows if r["model"] == model}

    sims = (
        ("Isaac Lab, Newton (training)", lambda s: isaac("newton", s)),
        ("Isaac Sim, PhysX", lambda s: isaac("isaacsim", s)),
        ("MuJoCo, Menagerie's G1", lambda s: mujoco("menagerie", s)),
        ("MuJoCo, Newton's G1 model", lambda s: mujoco("newton", s)),
    )
    data = {name: {s: f(s) for s in SEEDS} for name, f in sims}
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 3.3), dpi=150, sharey=True)
    for ax, (label, scen, key) in zip(axes, ENGINE_MEASURES, strict=True):
        style(ax, t)
        ax.grid(axis="y", visible=False)
        for i, (name, _) in enumerate(sims):
            vals = [data[name][s][scen][key] for s in SEEDS]
            y = len(sims) - 1 - i
            ax.scatter(vals, [y] * 3, s=30, color=t["after"], alpha=0.75, linewidths=0, zorder=3)
            m = sum(vals) / 3
            ax.plot([m, m], [y - 0.28, y + 0.28], color=t["ink"], linewidth=2, zorder=4)
        ax.set_title(label, color=t["ink2"], fontsize=8.5, loc="left")
        top_value = max(data[n][s][scen][key] for n, _ in sims for s in SEEDS)
        ax.set_xlim(0, top_value * 1.2)
    axes[0].set_yticks(range(len(sims)), [n for n, _ in reversed(sims)])
    axes[0].set_ylim(-0.6, len(sims) - 0.4)
    fig.patch.set_alpha(0)
    fig.text(
        0.01,
        0.98,
        "One policy, three simulators, four setups",
        color=t["ink"],
        fontsize=12,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.01,
        0.9,
        "MuJoCo with two robot models; nominal robot, no retraining; dots: training seeds, "
        "bar: their mean",
        color=t["ink2"],
        fontsize=9,
        va="top",
    )
    fig.subplots_adjust(left=0.22, right=0.99, top=0.7, bottom=0.12, wspace=0.12)
    fig.savefig(OUT / f"engines-{mode}.png", transparent=True)
    plt.close(fig)


# --- falls by condition ------------------------------------------------------------------

FALL_RECIPES = (
    ("warm-up students (D-021)", R / "student_test_ramp", "ts-full-ramp", "third"),
    ("B2 students (D-022)", R / "speed_fix_test", "speed-fine05", "before"),
    ("stage 1 controller (D-028)", R / "full_range_long_test", "full-range-long", "after"),
)
FALL_CONDITIONS = (
    ("nominal", "nominal"),
    ("floor friction 0.4", "friction_0.4"),
    ("1 kg in each hand", "payload_1kg"),
    ("20 ms extra delay", "delay_20ms"),
    ("sensor noise", "noise"),
    ("1 m/s kicks", "push_1.0"),
    ("2 m/s kicks", "push_2.0"),
)


def falls(t, mode):
    from pi_wbc.stats import wilson_interval

    def pooled(folder, prefix, cond):
        k = n = 0
        for s in SEEDS:
            try:
                d = load_json(folder / f"{prefix}-s{s}-{cond}.json.gz")
            except (OSError, ValueError):
                return None
            k += sum(x["falls"] for x in d["summary"])
            n += sum(x["episodes"] for x in d["summary"])
        return k, n

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=150)
    style(ax, t)
    ax.grid(axis="y", visible=False)
    h = 0.26
    shown = 0
    for i, (label, folder, prefix, key) in enumerate(FALL_RECIPES):
        rows = [pooled(folder, prefix, c) for _, c in FALL_CONDITIONS]
        if any(r is None for r in rows):
            print(f"falls: {label} incomplete, left out")
            continue
        shown += 1
        for j, (k, n) in enumerate(rows):
            y = j + (i - 1) * h
            p = 100 * k / n
            lo, hi = (100 * v for v in wilson_interval(k, n))
            x = max(p, 0.004)
            ax.plot([max(lo, 0.004), hi], [y, y], color=t[key], linewidth=1.2, zorder=3)
            ax.scatter(
                [x],
                [y],
                s=26,
                color=t[key],
                zorder=4,
                linewidths=0,
                label=label if j == 0 else None,
            )
    ax.set_xscale("log")
    ax.set_xlim(0.004, 100)
    ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01%", "0.1%", "1%", "10%", "100%"])
    ax.set_yticks(range(len(FALL_CONDITIONS)), [c for c, _ in FALL_CONDITIONS])
    ax.invert_yaxis()
    ax.set_xlabel(
        "episodes that fell (log scale; line: 95% Wilson interval; 0 falls drawn at the left edge)",
        color=t["ink2"],
        fontsize=8.5,
    )
    leg = ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    plt.setp(leg.get_texts(), color=t["ink"])
    fig.patch.set_alpha(0)
    fig.text(
        0.02,
        0.985,
        "Falls under each test condition",
        color=t["ink"],
        fontsize=12,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.02,
        0.94,
        "MuJoCo test seeds 1000-1199; 3 training seeds pooled, 13,200 episodes per dot",
        color=t["ink2"],
        fontsize=9,
        va="top",
    )
    fig.subplots_adjust(left=0.22, right=0.98, top=0.86, bottom=0.12)
    if shown:
        fig.savefig(OUT / f"falls-{mode}.png", transparent=True)
    plt.close(fig)


R3 = Path("results/stage3")


def stage3(t, mode):
    from pi_wbc.stats import wilson_interval

    def manifest(name):
        eps = load_json(R3 / "dataset" / f"{name}-manifest.json")["episodes"]
        n = len(eps)
        retract = sum(e["label"] == "knocked_other" and e["failed_in"] == "retract" for e in eps)
        other = sum(e["label"] != "success" for e in eps) - retract
        return [(retract, n), (other, n)]

    def replay(name):
        d = load_json(R3 / "eval" / f"{name}.json")
        n = d["episodes"]
        return d["success"], len(n) if isinstance(n, list) else n

    series = (
        ("ours (stage 1 controller)", "after",
         manifest("train-v1"), [replay("replay50-val-v1"), replay("replay25-val-v1")]),
        ("NVIDIA's Decoupled WBC", "before",
         manifest("train-v1-nvidia"),
         [replay("nv-replay50-train-v1"), replay("nv-replay25-train-v1")]),
    )  # fmt: skip
    panels = (
        ("Failed episodes on the same 1,088 layouts",
         ["pushed another object\nas the arm withdraws", "every other failure"],
         2, (0, 7), [0, 2, 4, 6], "% of layouts (line: 95% Wilson interval)"),
        ("Expert's commands replayed open loop",
         ["every control step's\n(50 Hz)", "each held for two\nsteps (25 Hz)"],
         3, (40, 100), [40, 60, 80, 100], "% of episodes that succeed (241 each)"),
    )  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=150)
    h = 0.16
    for ax, (title, rows, col, xlim, ticks, xlabel) in zip(axes, panels, strict=True):
        style(ax, t)
        ax.grid(axis="y", visible=False)
        for i, s in enumerate(series):
            label, key = s[0], s[1]
            for j, (k, n) in enumerate(s[col]):
                y = j + (i - 0.5) * 2 * h
                lo, hi = (100 * v for v in wilson_interval(k, n))
                ax.plot([lo, hi], [y, y], color=t[key], linewidth=1.2, zorder=3)
                ax.scatter([100 * k / n], [y], s=30, color=t[key], zorder=4, linewidths=0,
                           label=label if j == 0 and ax is axes[0] else None)  # fmt: skip
                pad = (xlim[1] - xlim[0]) * 0.015
                right = hi + pad < xlim[1] - 8 * pad  # else label to the left of the interval
                ax.text(hi + pad if right else lo - pad, y, f"{100 * k / n:.1f}%",
                        color=t["ink2"], fontsize=8, va="center",
                        ha="left" if right else "right")  # fmt: skip
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks, [f"{v}%" for v in ticks])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_yticks(range(len(rows)), rows)
        ax.set_xlabel(xlabel, color=t["ink2"], fontsize=8.5)
        ax.set_title(title, loc="left", color=t["ink"], fontsize=10, pad=8)
    fig.text(0.015, 0.975, "The scripted expert through two controllers", color=t["ink"],
             fontsize=12, fontweight="bold", va="top")  # fmt: skip
    fig.text(0.015, 0.905,
             "Left: the expert in closed loop on training layouts 10,000-11,087 (D-046).\n"
             "Right: ours on the 241 validation episodes, NVIDIA's on 241 of its own, "
             "judged by the evaluation loop's rule (D-048, D-051).",
             color=t["ink2"], fontsize=8, va="top", linespacing=1.5)  # fmt: skip
    leg = fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=8.5,
                     bbox_to_anchor=(0.5, 0.0))  # fmt: skip
    plt.setp(leg.get_texts(), color=t["ink"])
    fig.patch.set_alpha(0)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.7, bottom=0.25, wspace=0.6)
    fig.savefig(OUT / f"stage3-{mode}.png", transparent=True)
    plt.close(fig)


# --- stance -------------------------------------------------------------------------------


def stance(t, mode):
    def pooled(runs):
        """Episodes and solved episodes per distance bin, over both runs' two passes."""
        out: dict[tuple, list[int]] = {}
        for run in runs:
            for p in (1, 2):
                path = Path("results/stage5/pairs") / f"{run}-p{p}-stance.json"
                for b in load_json(path)["summary"]["bins"]:
                    row = out.setdefault((b["from_cm"], b["to_cm"]), [0, 0])
                    row[0] += b["episodes"]
                    row[1] += b["solved"]
        return out

    series = (
        (
            "GR00T trained through this project's controller",
            "after",
            pooled(("run2-ours", "run6-ours")),
        ),
        (
            "GR00T trained through NVIDIA's controller",
            "before",
            pooled(("run5-nvidia", "run7-nvidia")),
        ),
    )
    bins = list(series[0][2])
    names = [f"{lo}+" if hi is None else f"{lo}-{hi}" for lo, hi in bins]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=150)
    w = 0.38
    titles = ("Where the robot stops", "How often it then succeeds")
    for ax, title in zip(axes, titles, strict=True):
        style(ax, t)
        ax.grid(axis="x", visible=False)
        for i, (label, key, rows) in enumerate(series):
            total = sum(n for n, _ in rows.values())
            for j, b in enumerate(bins):
                n, solved = rows[b]
                v = 100 * n / total if ax is axes[0] else 100 * solved / n
                x = j + (i - 0.5) * (w + 0.03)
                ax.bar(x, v, w, color=t[key], linewidth=0, label=label if j == 0 else None)
                shown = "<1%" if 0 < v < 0.5 else f"{v:.0f}%"
                ax.text(x, v + 1.5, shown, color=t["ink2"], fontsize=8, ha="center")
        ax.set_xticks(range(len(bins)), names)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("sideways distance from the expert's spot (cm)", color=t["ink2"], fontsize=9)
        ax.set_title(title, loc="left", color=t["ink"], fontsize=11, fontweight="bold", pad=8)
    axes[0].set_ylabel("share of episodes", color=t["ink2"], fontsize=9)
    axes[1].set_ylabel("episodes solved", color=t["ink2"], fontsize=9)
    leg = fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2,
                     frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))  # fmt: skip
    plt.setp(leg.get_texts(), color=t["ink"])
    fig.patch.set_alpha(0)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.27, wspace=0.24)
    fig.savefig(OUT / f"stance-{mode}.png", transparent=True)
    plt.close(fig)


def stops(t, mode):
    panels = (
        ("Trained through this project's controller", ("run2-ours", "run6-ours"), "after"),
        ("Trained through NVIDIA's controller", ("run5-nvidia", "run7-nvidia"), "before"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), dpi=150, sharey=True)
    for ax, (title, runs, key) in zip(axes, panels, strict=True):
        eps = []
        for run in runs:
            for p in (1, 2):
                path = Path("results/stage5/pairs") / f"{run}-p{p}-stance.json"
                eps += [e for e in load_json(path)["episodes"] if "off_side" in e]
        style(ax, t)
        ax.axvspan(-6, 6, color=t["muted"], alpha=0.16, linewidth=0)
        # The files hold where the target is as the robot sees it; the robot's own place is the
        # opposite of that.
        dots = [
            (-100 * e["off_side"], -100 * e["off_forward"], e["label"] == "success") for e in eps
        ]
        random.Random(0).shuffle(dots)  # so that neither outcome hides the other
        shown = [d for d in dots if abs(d[0]) <= 40 and -16 <= d[1] <= 11]
        print(f"[stops] {title}: {len(dots) - len(shown)} of {len(dots)} episodes out of view")
        ax.scatter(
            [d[0] for d in shown],
            [d[1] for d in shown],
            s=11,
            facecolors=[t[key] if d[2] else "none" for d in shown],
            edgecolors=[t[key] if d[2] else t["muted"] for d in shown],
            linewidths=0.8,
        )
        ax.scatter([], [], s=24, color=t[key], label="solved")
        ax.scatter([], [], s=24, facecolors="none", edgecolors=t["muted"], label="failed")
        ax.plot(0, 0, marker="+", color=t["ink"], markersize=13, markeredgewidth=2)
        ax.set_xlim(-40, 40)
        ax.set_ylim(-16, 11)
        ax.set_aspect("equal")
        ax.set_xticks([-40, -20, 0, 20, 40])
        ax.set_yticks([-10, 0, 10])
        ax.set_title(title, loc="left", color=t["ink"], fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("sideways (cm), toward the working hand →", color=t["ink2"], fontsize=9)
        leg = ax.legend(loc="lower center", ncol=2, frameon=False, fontsize=9,
                        bbox_to_anchor=(0.5, -0.62), handletextpad=0.2)  # fmt: skip
        plt.setp(leg.get_texts(), color=t["ink"])
    axes[0].set_ylabel("toward the table (cm) →", color=t["ink2"], fontsize=9)
    fig.patch.set_alpha(0)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.24, wspace=0.08)
    fig.savefig(OUT / f"stops-{mode}.png", transparent=True, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# --- progress -----------------------------------------------------------------------------


def part_d(min_turn: float) -> dict[tuple[str, str], float]:
    """The expert's success in %, by controller and condition, on the 256 validation layouts."""
    runs = load_json(Path("results/stage5/conditions/labels.json"))
    return {
        (r["controller"], r["condition"]): 100 * r["labels"].count("success") / len(r["labels"])
        for r in runs
        if r["min_turn"] == min_turn
    }


def handover(t, mode):
    def rates(folder, runs):
        paths = [Path("results/stage5") / folder / f"{r}-p{p}.json" for r in runs for p in (1, 2)]
        return [100 * d["success"] / d["episodes"] for d in map(load_json, paths)]

    # the expert's two live runs of part D at GR00T's turn setting (D-078)
    solved = part_d(0.15)
    series = (
        ("through this project's controller", "after", ("run2-ours", "run6-ours"),
         solved["ours-s1", "normal"]),
        ("through NVIDIA's controller", "before", ("run5-nvidia", "run7-nvidia"),
         solved["nvidia", "normal"]),
    )  # fmt: skip
    groups = (
        "GR00T walks\nand does the task",
        "The expert walks,\nGR00T does the task",
        "The expert\ndoes everything",
    )
    fig, ax = plt.subplots(figsize=(8.4, 4.0), dpi=150)
    style(ax, t)
    ax.grid(axis="x", visible=False)
    w = 0.36
    for i, (label, key, runs, expert) in enumerate(series):
        bars = (rates("pairs", runs), rates("handover", runs), [expert])
        for j, values in enumerate(bars):
            x = j + (i - 0.5) * (w + 0.03)
            v = sum(values) / len(values)
            ax.bar(x, v, w, color=t[key], linewidth=0, label=label if j == 0 else None)
            if len(values) > 1:
                spread = [x + (n - 1.5) * 0.05 for n in range(len(values))]
                ax.scatter(spread, values, s=11, color=t["ink"], linewidth=0, zorder=3)
            ax.text(x, max(values) + 2.5, f"{v:.0f}%", color=t["ink"], fontsize=10, ha="center")
    ax.set_xticks(range(len(groups)), groups)
    ax.tick_params(axis="x", labelsize=9.5)
    ax.set_ylim(0, 107)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("layouts solved", color=t["ink2"], fontsize=9)
    leg = fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
                     fontsize=9, bbox_to_anchor=(0.5, 0.0))  # fmt: skip
    plt.setp(leg.get_texts(), color=t["ink"])
    fig.patch.set_alpha(0)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.24)
    fig.savefig(OUT / f"handover-{mode}.png", transparent=True)
    plt.close(fig)


def conditions(t, mode):
    solved = part_d(0.3)
    panels = (
        ("delay-50", "50 ms delay"),
        ("floor-0.2", "Slippery floor"),
        ("normal", "Normal"),
        ("kick-0.2", "Kicks"),
        ("mass-6", "Heavier objects"),
    )
    fig, axes = plt.subplots(1, len(panels), figsize=(9.4, 3.7), dpi=150, sharey=True)
    for ax, (condition, title) in zip(axes, panels, strict=True):
        style(ax, t)
        ax.grid(axis="x", visible=False)
        ax.axhline(solved["nvidia", condition], color=t["before"], linewidth=1.6,
                   linestyle=(0, (4, 3)), label="NVIDIA's controller")  # fmt: skip
        for seed, marker in zip(SEEDS, "osD", strict=True):
            ys = [solved[f"{kind}-s{seed}", condition] for kind in ("plain", "ours")]
            ax.plot((0, 1), ys, color=t["after"], linewidth=1.8, marker=marker, markersize=6.5,
                    clip_on=False, label=f"this project's, training seed {seed}")  # fmt: skip
        ax.set_title(title, color=t["ink"], fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xticks((0, 1), ("without", "with"))
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    axes[0].set_ylabel("layouts solved", color=t["ink2"], fontsize=9)
    fig.text(0.53, 0.135, "domain randomization in training", color=t["ink2"], fontsize=9,
             ha="center")  # fmt: skip
    handles, labels = axes[0].get_legend_handles_labels()
    order = [1, 2, 3, 0]
    leg = fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="lower center",
                     ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.53, 0.0),
                     columnspacing=1.4)  # fmt: skip
    plt.setp(leg.get_texts(), color=t["ink"])
    fig.patch.set_alpha(0)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.9, bottom=0.27, wspace=0.12)
    fig.savefig(OUT / f"conditions-{mode}.png", transparent=True)
    plt.close(fig)


def failures(t, mode):
    runs = load_json(Path("results/stage5/failures/table.json"))["runs"]
    rows = (
        ("GR00T alone,\nNVIDIA's controller", "alone-nvidia-pooled"),
        ("GR00T alone,\nthis project's controller", "alone-ours-pooled"),
        ("After the expert's walk,\nthis project's controller", "handover-ours-pooled"),
        ("After the expert's walk,\nNVIDIA's controller", "handover-nvidia-pooled"),
    )
    parts = (
        ("walk", "walking to the table", t["before"]),
        ("reach", "reaching and grasping", t["ramp"][5]),
        ("carry", "carrying to the bin", t["ramp"][3]),
        ("retract", "pulling the arm back", t["ramp"][1]),
    )
    fig, ax = plt.subplots(figsize=(9.0, 3.6), dpi=150)
    style(ax, t)
    ax.grid(axis="y", visible=False)
    for y, (_, key) in enumerate(rows):
        s = runs[key]["summary"]
        left = 0.0
        for place, label, color in parts:
            v = 100 * s["by_place"][place] / s["episodes"]
            ax.barh(y, max(v - 0.2, 0), 0.58, left=left, color=color, linewidth=0,
                    label=label if y == 0 else None)  # fmt: skip
            left += v
        ax.text(left + 1, y, f"{left:.0f}% failed", color=t["ink"], fontsize=9.5, va="center")
    ax.set_yticks(range(len(rows)), [name for name, _ in rows])
    ax.tick_params(axis="y", labelsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 85)
    ax.set_xticks([0, 25, 50, 75], ["0%", "25%", "50%", "75%"])
    ax.set_xlabel("share of all episodes that failed, by where they first went wrong",
                  color=t["ink2"], fontsize=9)  # fmt: skip
    leg = fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
                     fontsize=9, bbox_to_anchor=(0.5, 0.0))  # fmt: skip
    plt.setp(leg.get_texts(), color=t["ink"])
    fig.patch.set_alpha(0)
    fig.subplots_adjust(left=0.24, right=0.98, top=0.98, bottom=0.27)
    fig.savefig(OUT / f"failures-{mode}.png", transparent=True)
    plt.close(fig)


def withdrawal(t, mode):
    d = load_json(Path("results/stage5/withdrawal/swap.json"))
    groups = (
        ("", "own motion"),
        ("P", "other's\nposition"),
        ("H", "other's\nheading"),
        ("S", "other's\nrelease point"),
        ("T", "other's tilt\nand waist"),
        ("HS", "other's heading\nand release point"),
    )
    series = (("recorded through this project's controller", "after", "ours"),
              ("recorded through NVIDIA's controller", "before", "nvidia"))  # fmt: skip
    fig, ax = plt.subplots(figsize=(8.4, 3.8), dpi=150)
    style(ax, t)
    ax.grid(axis="x", visible=False)
    w = 0.36
    for i, (label, key, low) in enumerate(series):
        for j, (swap, _) in enumerate(groups):
            n = d[low]["touches_with"][swap]
            v = 100 * n / d["layouts"]
            x = j + (i - 0.5) * (w + 0.03)
            ax.bar(x, v, w, color=t[key], linewidth=0, label=label if j == 0 else None)
            ax.text(x, v + 0.3, f"{v:.1f}%", color=t["ink"], fontsize=9.5, ha="center")
    ax.set_xticks(range(len(groups)), [name for _, name in groups])
    ax.tick_params(axis="x", labelsize=9)
    top = max(max(d[k]["touches_with"].values()) for _, _, k in series) / d["layouts"] * 100
    ax.set_ylim(0, 1.15 * top)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_ylabel("replays where the hand\ntouches another object", color=t["ink2"], fontsize=9)
    leg = fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
                     fontsize=9, bbox_to_anchor=(0.5, 0.0))  # fmt: skip
    plt.setp(leg.get_texts(), color=t["ink"])
    fig.patch.set_alpha(0)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.97, bottom=0.27)
    fig.savefig(OUT / f"withdrawal-{mode}.png", transparent=True)
    plt.close(fig)


def corrections(t, mode):
    """Runs 2 and 6 beside runs 8 and 9, which also learned from the correction clips."""
    folder = Path("results/walk_fix")
    stalls = load_json(folder / "test-stalls.json.gz")["episodes"]

    def solved(name):
        d = load_json(folder / "test" / f"{name}.json")
        return 100 * d["success"] / d["episodes"]

    def stopped(name):
        return 100 * sum(e["speed"] is not None for e in stalls[name]) / len(stalls[name])

    pairs = (("run2-ours", "run8-ours"), ("run6-ours", "run9-ours"))
    panels = (("Layouts solved", solved), ("Stopped in the wrong place", stopped))
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7), dpi=150, sharey=True)
    w = 0.36
    for ax, (title, rate) in zip(axes, panels, strict=True):
        style(ax, t)
        ax.grid(axis="x", visible=False)
        for j, pair in enumerate(pairs):
            for i, (run, label, key) in enumerate(
                zip(pair, ("without corrections", "with corrections"), ("muted", "after"),
                    strict=True)
            ):  # fmt: skip
                x = j + (i - 0.5) * (w + 0.03)
                values = [rate(f"{run}-p{p}") for p in (1, 2)]
                v = sum(values) / 2
                ax.bar(x, v, w, color=t[key], linewidth=0, label=label if j == 0 else None)
                ax.scatter([x - 0.05, x + 0.05], values, s=11, color=t["ink"], linewidth=0,
                           zorder=3)  # fmt: skip
                ax.text(x, max(values) + 2.5, f"{v:.0f}%", color=t["ink"], fontsize=10,
                        ha="center")  # fmt: skip
                print(f"[corrections] {title}, {run}: {v:.1f}%")
        ax.set_xticks(range(2), ["first training seed", "second training seed"])
        ax.set_ylim(0, 107)
        ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_title(title, loc="left", color=t["ink"], fontsize=11, fontweight="bold", pad=8)
    axes[0].set_ylabel("share of episodes", color=t["ink2"], fontsize=9)
    leg = fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2,
                     frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))  # fmt: skip
    plt.setp(leg.get_texts(), color=t["ink"])
    fig.patch.set_alpha(0)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.2, wspace=0.08)
    fig.savefig(OUT / f"corrections-{mode}.png", transparent=True)
    plt.close(fig)


def system(t, mode):
    fig, ax = plt.subplots(figsize=(9.6, 3.5), dpi=150)
    ax.set_xlim(-0.6, 96.6)
    ax.set_ylim(0, 35)
    ax.axis("off")
    boxes = (  # left edge, width, first line, second line, colour
        (0, 17, "Instruction", "in plain words", t["muted"]),
        (26, 17, "GR00T N1.6", "what to do", t["before"]),
        (55, 18, "RL controller", "how to stay up, 50 Hz", t["after"]),
        (82, 14, "Unitree G1", "in simulation", t["muted"]),
    )
    low, high = 13, 22
    for x, w, name, role, color in boxes:
        ax.add_patch(plt.Rectangle((x, low), w, high - low, facecolor="none", edgecolor=color,
                                   linewidth=2))  # fmt: skip
        ax.text(x + w / 2, 18.9, name, ha="center", va="center", color=t["ink"], fontsize=11,
                fontweight="bold")  # fmt: skip
        ax.text(x + w / 2, 15.8, role, ha="center", va="center", color=t["ink2"], fontsize=8.5)

    def arrow(points, text, at):
        """A line through the points with a head at the end, and its label centred at `at`."""
        xs, ys = zip(*points, strict=True)
        ax.plot(xs[:-1], ys[:-1], color=t["ink2"], linewidth=1.3, solid_joinstyle="miter")
        ax.annotate("", xy=points[-1], xytext=points[-2], arrowprops={
            "arrowstyle": "-|>", "color": t["ink2"], "linewidth": 1.3, "shrinkA": 0,
            "shrinkB": 0})  # fmt: skip
        ax.text(*at, text, ha="center", va="center", color=t["ink"], fontsize=8.5)

    arrow([(17, 17.5), (26, 17.5)], "", (21, 19))
    arrow([(43, 17.5), (55, 17.5)], "walking speed,\nheight, lean", (49, 20.2))
    arrow([(73, 19.5), (82, 19.5)], "leg and\nwaist joints", (77.5, 22.4))
    arrow([(82, 15.5), (73, 15.5)], "encoders,\nIMU", (77.5, 12.8))
    arrow([(34.5, 22), (34.5, 29), (89, 29), (89, 22)], "arm and hand targets", (61.7, 30.8))
    arrow([(89, 13), (89, 6), (34.5, 6), (34.5, 13)], "head camera, joint angles", (61.7, 4.2))
    fig.patch.set_alpha(0)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(OUT / f"system-{mode}.png", transparent=True)
    plt.close(fig)


def progress(t, mode):
    from pi_wbc.stats import wilson_interval

    def solved(path):
        d = load_json(Path("results/stage4") / path)
        n = d["episodes"]
        return d["success"], len(n) if isinstance(n, list) else n

    rows = (
        ("First try: arm commands\nrelative to the measured angles",
         *solved("closed_loop/run1-ck18000-val-newlight.json"), "after"),
        ("Absolute arm commands", *solved("closed_loop/run2-ck20000-val.json"), "after"),
        ("Final test, unseen layouts", *solved("closed_loop/run2-ck20000-test.json"), "after"),
        ("Scripted expert, which sees\nthe true state (same layouts)",
         *solved("judge/expert-test-60384-60767.json"), "third"),
    )  # fmt: skip
    print("[progress]", [(k, n) for _, k, n, _ in rows])
    fig, ax = plt.subplots(figsize=(8.2, 3.1), dpi=150)
    style(ax, t)
    ax.grid(axis="y", visible=False)
    for j, (_, k, n, key) in enumerate(rows):
        lo, hi = (100 * v for v in wilson_interval(k, n))
        ax.barh(j, 100 * k / n, 0.52, color=t[key], linewidth=0)
        ax.plot([lo, hi], [j, j], color=t["ink"], linewidth=1.2)
        ax.text(hi + 1.5, j, f"{100 * k / n:.1f}%  ({k} of {n})", color=t["ink"], fontsize=9,
                va="center")  # fmt: skip
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, 126)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("layouts solved (line: 95% Wilson interval)", color=t["ink2"], fontsize=9)
    fig.patch.set_alpha(0)
    fig.subplots_adjust(left=0.27, right=0.98, top=0.97, bottom=0.17)
    fig.savefig(OUT / f"progress-{mode}.png", transparent=True)
    plt.close(fig)


FIGURES = {f.__name__: f for f in (turning, kicks, ablation, tracking, training, engines, falls,
                                    stage3, stance, stops, handover, conditions, failures,
                                    withdrawal, corrections, system, progress)}  # fmt: skip


def main() -> None:
    import sys

    OUT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(FIGURES)
    for mode, t in THEMES.items():
        for name in names:
            FIGURES[name](t, mode)
    print("wrote", ", ".join(f"{n}-{m}.png" for n in names for m in THEMES))


if __name__ == "__main__":
    main()
