"""The walk fix's training data (D-082): which episodes, which part of each, and its export."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import correction_manifest as M

from pi_wbc.stage3 import export as E
from pi_wbc.stage3.expert import PHASES, P
from test_wrong_stops import SPOTS, stop_row

START, ALIGN, RAISE, REST = 300, 90, 75, 400


def recording(seed=1, x=-0.42, y=0.30, start=START, rest=REST) -> dict:
    """An episode that walks, stands at (x, y) until `start`, corrects itself and raises an arm."""
    n = start + ALIGN + RAISE + rest
    phase = np.full(n, P["walk_obj"], dtype=np.int16)
    phase[start + 40 : start + ALIGN] = P["align_obj"]
    phase[start + ALIGN : start + ALIGN + RAISE] = P["raise"]
    phase[start + ALIGN + RAISE :] = P["reach"]
    root = np.zeros((n, 7), dtype=np.float32)
    root[:, :2] = [x, y]
    velocity = np.full((n, 3), 0.2, dtype=np.float32)
    velocity[start - M.HOLD : start] = 0
    return {"phase": phase, "root_pose": root, "cmd_velocity": velocity, "phases": list(PHASES),
            "meta": {"seed": seed, "outcome": {"label": "success"}}}  # fmt: skip


def test_the_clip_runs_from_the_first_command_of_the_correction_to_the_raise():
    rec, stop = recording(), stop_row()["wrong_stop"]
    start, end = M.clip_of(rec, stop)
    assert start == START and np.abs(rec["cmd_velocity"][start]).max() > 0
    assert np.abs(rec["cmd_velocity"][start - 1]).max() == 0
    # the last frame GR00T can use (29 more after it) is the last one of the raise
    last = end - M.HORIZON
    assert rec["phase"][last] == P["raise"] and rec["phase"][last + 1] == P["reach"]


def test_a_recording_that_does_not_fit_its_report_is_refused():
    stop = stop_row()["wrong_stop"]
    with pytest.raises(ValueError, match="mm from where"):
        M.clip_of(recording(y=0.31), stop)
    rec = recording()
    rec["cmd_velocity"][START - 1] = 0.2  # the report's step is one too late
    with pytest.raises(ValueError, match="told to move"):
        M.clip_of(rec, stop)
    rec = recording()
    rec["phase"][START + ALIGN + 10] = P["align_obj"]
    with pytest.raises(ValueError, match="one raise"):
        M.clip_of(rec, stop)
    with pytest.raises(ValueError, match="ends within"):
        M.clip_of(recording(rest=20), stop)


def test_a_clip_through_the_reach():
    rec, stop = recording(), stop_row()["wrong_stop"]
    first = START + ALIGN + RAISE
    rec["phase"][first + 80 :] = P["fine_pre"]
    start, end = M.clip_of(rec, stop, "reach")
    last = end - M.HORIZON
    assert start == START and last == first + 79 and rec["phase"][last] == P["reach"]
    with pytest.raises(ValueError, match="30 steps of the reach"):
        M.clip_of(recording(rest=100), stop, "reach")  # the reach is the recording's last phase
    rec["phase"][first:] = P["fine_pre"]
    with pytest.raises(ValueError, match="no reach"):
        M.clip_of(rec, stop, "reach")


def test_what_qualifies():
    assert M.qualifies(stop_row(), SPOTS)
    assert not M.qualifies(stop_row(label="dropped"), SPOTS)
    assert not M.qualifies(stop_row(y=0.20), SPOTS)  # never stood at a wrong stop
    assert not M.qualifies(stop_row(raise_y=0.22), SPOTS)  # not realigned
    assert not M.qualifies({**stop_row(), "label": "knocked"}, SPOTS)  # the expert's own label
    assert not M.qualifies({**stop_row(), "judge": {"label": "knocked"}}, SPOTS)


def files(tmp: Path, n=8, bad=(2,), replay_fails=(4,)) -> list[str]:
    demos = json.loads(M.DEMOS.read_text())
    seeds = [14_000 + i for i in range(n)]
    git = {"git": {"commit": "c"}}
    run = {"wrong_stops": "a/wrong_stops.json", "expert_params": demos["expert_params"],
           "controller_run": demos["controller_run"], "low_level": "ours",
           "condition": {"name": "normal"}, "provenance": git,
           "results": [stop_row(seed=s, label="dropped" if i in bad else "success")
                       for i, s in enumerate(seeds)]}  # fmt: skip
    replay = {"passed": 100 - len(replay_fails), "replayed": 100,
              "results": [{"seed": s, "passes": i not in replay_fails}
                          for i, s in enumerate(seeds)]}  # fmt: skip
    (tmp / "rec").mkdir()
    for s in seeds:
        r = recording(s)
        meta = json.dumps({**r["meta"], "phases": r["phases"]})
        np.savez(tmp / "rec" / f"{s}.npz", meta=np.array(meta),
                 **{k: r[k] for k in ("phase", "root_pose", "cmd_velocity")})  # fmt: skip
    (tmp / "run.json").write_text(json.dumps(run))
    (tmp / "replay.json").write_text(json.dumps(replay))
    return ["x", "--run", str(tmp / "run.json"), "--recordings", str(tmp / "rec"),
            "--replay", str(tmp / "replay.json"), "--out", str(tmp / "m.json")]  # fmt: skip


def choose(tmp: Path, monkeypatch, argv, count) -> dict:
    monkeypatch.setattr(M, "spots_of", lambda _: SPOTS)
    monkeypatch.setattr(sys, "argv", [*argv, "--count", str(count)])
    M.main()
    return json.loads((tmp / "m.json").read_text())


def test_the_manifest_holds_the_first_that_qualify(tmp_path, monkeypatch):
    m = choose(tmp_path, monkeypatch, files(tmp_path), 4)
    assert m["chosen_seeds"] == [14_000, 14_001, 14_003, 14_005]  # 2 dropped, 4 failed its replay
    assert m["qualify"] == 6
    assert E.clips_of(m)[14_003] == (START, START + ALIGN + RAISE + 29)
    assert m["frames"] == 4 * (ALIGN + RAISE + 29)


@pytest.mark.parametrize("what", ["count", "params", "layouts", "replays", "plain"])
def test_a_wrong_set_is_refused(tmp_path, monkeypatch, what):
    argv, count = files(tmp_path), 4
    run = json.loads((tmp_path / "run.json").read_text())
    replay = json.loads((tmp_path / "replay.json").read_text())
    if what == "count":
        count = 7
    elif what == "params":
        run["expert_params"]["nav"]["min_turn"] = 0.3
    elif what == "layouts":
        run["results"][0]["seed"] = 10_000
    elif what == "replays":
        replay["passed"] = 94
    else:
        run["wrong_stops"] = None
    (tmp_path / "run.json").write_text(json.dumps(run))
    (tmp_path / "replay.json").write_text(json.dumps(replay))
    with pytest.raises(SystemExit):
        choose(tmp_path, monkeypatch, argv, count)


def test_a_clip_keeps_states_and_commands_together():
    ep = {"phase": np.arange(10), "cmd": np.arange(20).reshape(10, 2)}
    got = E.cut(ep, (3, 7))
    assert got["phase"].tolist() == [3, 4, 5, 6] and got["cmd"][0].tolist() == [6, 7]
    assert E.cut(ep, None) is ep
    for clip in ((3, 11), (5, 5), (-1, 4)):
        with pytest.raises(ValueError):
            E.cut(ep, clip)
    assert E.clips_of(None) == E.clips_of({"chosen_seeds": [1]}) == {}


def test_a_clip_does_not_end_the_task():
    pytest.importorskip("pyarrow")
    state, action = np.zeros((3, 43), np.float32), np.zeros((3, 35), np.float32)
    clip = E.episode_table(state, action, 0, 0, 0, 50, ends=False).to_pylist()
    whole = E.episode_table(state, action, 0, 0, 0, 50).to_pylist()
    assert [r["next.done"] for r in clip] == [False] * 3
    assert [r["next.done"] for r in whole] == [False, False, True]
    assert [r["next.reward"] for r in clip] == [0, 0, 0]
