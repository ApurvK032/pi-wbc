"""The settings check of part D's fair pair: only the overrides given may differ."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("yaml")
SPEC = importlib.util.spec_from_file_location(
    "compare_params", Path(__file__).parents[1] / "scripts" / "compare_params.py"
)
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)

ENV = """
log_dir: /x/{name}
events:
  push_robot: {push}
  friction:
    friction_range: !!python/tuple
    - {low}
    - 1.0
  ids: !!python/object/apply:builtins.slice
  - null
  - null
rewards:
  speed:
    weight: {weight}
"""
OFF = ["env.events.push_robot=null", "env.events.friction.friction_range=[1.0,1.0]"]


def write(folder: Path, push="null", low=1.0, weight=0.5) -> dict:
    (folder / "params").mkdir(parents=True)
    text = ENV.format(name=folder.name, push=push, low=low, weight=weight)
    (folder / "params" / "env.yaml").write_text(text)
    (folder / "params" / "agent.yaml").write_text("seed: 1\n")
    return compare.load(folder)


def test_only_the_overrides_may_differ(tmp_path: Path) -> None:
    final = write(tmp_path / "final", push="{mode: interval, speed: 1.5}", low=0.1)
    plain = write(tmp_path / "plain")
    assert compare.problems(plain, final, OFF, ["env.log_dir"]) == []
    assert compare.problems(plain, final, OFF, []) != []  # the folder's name
    other = write(tmp_path / "other", weight=0.0)
    found = compare.problems(other, final, OFF, ["env.log_dir"])
    assert len(found) == 1 and "env.rewards.speed.weight" in found[0]


def test_an_override_that_did_not_apply_is_found(tmp_path: Path) -> None:
    final = write(tmp_path / "final", push="{mode: interval, speed: 1.5}", low=0.1)
    found = compare.problems(final, final, OFF, [])
    assert len(found) == 2
    assert compare.problems(final, final, ["env.events.pushes=null"], []) != []  # unknown name
