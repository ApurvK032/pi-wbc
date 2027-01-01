"""The second pilot's verdict (D-081): the paired comparison and its rule."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import wrong_stop_pair as P

from pi_wbc.stats import paired_difference
from test_wrong_stops import SPOTS, stop_row


def test_the_paired_interval_matches_newcombes_example():
    # 36 both, 12 only the first, 2 only the second, 0 neither: 0.0569 to 0.3404 in the paper
    assert paired_difference(36, 12, 2, 0) == pytest.approx((0.20, 0.0569, 0.3404), abs=1e-4)


def test_the_paired_interval_is_symmetric_and_survives_perfect_runs():
    d, lo, hi = paired_difference(200, 20, 8, 12)
    assert paired_difference(200, 8, 20, 12) == pytest.approx((-d, -hi, -lo))
    assert lo < d < hi
    d, lo, hi = paired_difference(300, 0, 0, 0)
    assert d == 0 and -0.02 < lo < 0 < hi < 0.02


def rows(both, only_usual, only_recovered, neither, not_realigned=0) -> list[dict]:
    cells = [("success", True)] * both + [("success", False)] * only_usual
    cells += [("dropped", True)] * only_recovered + [("dropped", False)] * neither
    out = [{"counts": True, "usual": u, "recovered": r, "realigned": True} for u, r in cells]
    for r in [r for r in out if not r["recovered"]][:not_realigned]:
        r["realigned"] = False
    return out


def test_a_small_cost_passes_and_a_large_or_uncertain_one_does_not():
    v = P.verdict(rows(253, 18, 12, 5))  # 94.1% and 92.0% of 288
    assert v["go"] is True and v["cost"] == pytest.approx(6 / 288)
    assert P.verdict(rows(230, 41, 12, 5))["go"] is False  # 10 points
    v = P.verdict(rows(238, 33, 12, 5))  # 7 points: the interval reaches past 10
    assert v["cost"] < 0.10 and v["realigned_ok"] and v["go"] is False


def test_solving_the_task_without_realigning_often_enough_is_a_stop():
    v = P.verdict(rows(258, 0, 0, 30, not_realigned=25))
    assert v["cost_ok"] and not v["realigned_ok"] and v["go"] is False


def test_too_few_that_count_give_no_verdict():
    few = rows(239, 0, 0, 0)
    assert P.verdict(few)["go"] is None
    assert P.verdict(few + [{**few[0], "counts": False}] * 100)["go"] is None
    assert P.verdict(few + few[:1])["go"] is True
    assert P.verdict([])["go"] is None


def test_the_reason_an_episode_is_left_out():
    def why(**kw):
        return P.left_out(stop_row(**kw)["wrong_stop"], SPOTS)

    assert why(window=None) == "never reached the stop"
    assert why(x=-0.70) == "too near or far from the table"
    assert why(y=0.20) == "within 6 cm of a hand's spot"
    assert why(jump=0.002) == "still moving"
    turned = [[-0.42, 0.30, 0.4]] * 51
    assert why(window=turned) == "turned away"


def runs(n=260, fail=()) -> tuple[dict, dict]:
    settings = {k: 1 for k in P.SAME}
    settings["provenance"] = {"source": {"sha256": "x"}, "git": {"commit": "c"}}
    seeds = list(P.LAYOUTS)
    usual = [{"seed": s, "judge": {"label": "success"}} for s in seeds]
    wrong = [stop_row(seed=s, y=0.30 if i < n else 0.20,
                      label="dropped" if i in fail else "success")
             for i, s in enumerate(seeds)]  # fmt: skip
    return ({**settings, "wrong_stops": None, "results": usual},
            {**settings, "wrong_stops": "stops.json", "results": wrong})  # fmt: skip


def test_pairs_are_matched_by_layout():
    usual, wrong = runs(fail={0, 3})
    usual["results"][3]["judge"]["label"] = "knocked"
    got = P.pair(usual["results"][::-1], wrong["results"], SPOTS)
    v = P.verdict(got)
    assert (v["both"], v["only_usual"], v["only_recovered"], v["neither"]) == (258, 1, 0, 1)
    assert {r["left_out"] for r in got[260:]} == {"within 6 cm of a hand's spot"}


@pytest.mark.parametrize("change", ["swap", "layouts", "setting", "code", "commit"])
def test_runs_that_differ_in_more_than_the_wrong_stop_are_refused(change):
    usual, wrong = runs()
    P.check(usual, wrong)
    if change == "swap":
        usual, wrong = wrong, usual
    elif change == "layouts":
        wrong["results"] = wrong["results"][1:]
    elif change == "setting":
        wrong["expert_params"] = 2
    elif change == "code":
        wrong["provenance"] = {**wrong["provenance"], "source": {"sha256": "y"}}
    else:
        wrong["provenance"] = {**wrong["provenance"], "git": {"commit": "d"}}
    with pytest.raises(SystemExit):
        P.check(usual, wrong)


@pytest.mark.parametrize(
    ("n", "fail", "line"),
    [
        (260, range(5), "PILOT 2: GO to training"),
        (260, range(40), "PILOT 2: STOP, no training"),
        (200, (), "PILOT 2: only 200 of the 240 needed count: no verdict"),
    ],
)
def test_the_script_prints_its_verdict(tmp_path, monkeypatch, capsys, n, fail, line):
    monkeypatch.setattr(P, "spots_of", lambda _: SPOTS)
    for name, run in zip(("usual", "wrong"), runs(n, fail), strict=True):
        (tmp_path / f"{name}.json").write_text(json.dumps(run))
    monkeypatch.setattr(sys, "argv", ["x", "--usual", str(tmp_path / "usual.json"),
                                      "--wrong", str(tmp_path / "wrong.json"),
                                      "--out", str(tmp_path / "v.json")])  # fmt: skip
    P.main()
    assert capsys.readouterr().out.strip().splitlines()[-1] == line
    assert len(json.loads((tmp_path / "v.json").read_text())["episodes"]) == 384
