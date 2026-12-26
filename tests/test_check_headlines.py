"""The offline check of the README's numbers: it passes as published and fails when either side
changes."""

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "check_headlines.py"
SPEC = importlib.util.spec_from_file_location("check_headlines", SCRIPT)
H = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(H)


def test_the_page_matches_without_any_package() -> None:
    # -I -S: no site-packages, so only the standard library
    run = subprocess.run([sys.executable, "-I", "-S", str(SCRIPT)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "NOT THERE" not in run.stdout


@pytest.mark.parametrize(
    ("old", "new"), [("69.5%", "79.5%"), ("211, 202 and", "211, 212 and"), ("18 of 96", "81 of 96")]
)
def test_a_changed_page_is_noticed(tmp_path, monkeypatch, capsys, old, new) -> None:
    page = (ROOT / "README.md").read_text(encoding="utf-8")
    assert old in page
    (tmp_path / "README.md").write_text(page.replace(old, new), encoding="utf-8")
    monkeypatch.setattr(H, "ROOT", tmp_path)
    assert H.main() == 1
    assert "NOT THERE" in capsys.readouterr().out


@pytest.fixture
def conditions(tmp_path, monkeypatch) -> Path:
    folder = tmp_path / "stage5" / "conditions"
    shutil.copytree(ROOT / "results" / "stage5" / "conditions", folder)
    monkeypatch.setattr(H, "RESULTS", tmp_path)
    return folder / "labels.json"


def test_missing_and_repeated_layouts_are_refused(conditions) -> None:
    assert len(H.part_d_runs()) == 55
    runs = json.loads(conditions.read_text())
    for change in ("repeated", "missing"):
        bad = json.loads(json.dumps(runs))
        if change == "repeated":
            bad[3]["layouts"][1] = bad[3]["layouts"][0]
        else:
            del bad[3]["layouts"][0], bad[3]["labels"][0]
        conditions.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match=re.compile("twice|missing")):
            H.part_d_runs()
    conditions.write_text(json.dumps(runs[1:]))
    with pytest.raises(ValueError, match="55"):
        H.part_d_runs()


def test_a_changed_label_changes_the_sentence(conditions) -> None:
    before = list(H.randomization())
    runs = json.loads(conditions.read_text())
    run = next(r for r in runs if (r["controller"], r["condition"]) == ("ours-s1", "delay-50"))
    run["labels"][run["labels"].index("success")] = "fell"
    conditions.write_text(json.dumps(runs))
    assert "210, 202 and 191" in next(iter(H.randomization())) and "211" in before[0]
