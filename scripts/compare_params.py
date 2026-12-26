"""Check that a training run differs from a reference run only in the overrides it was given.

    python scripts/compare_params.py --run <run folder> --reference <run folder> \\
        --overrides env.events.push_robot=null ... [--allow agent.max_iterations ...]

Reads the settings Isaac Lab saves in both folders (params/env.yaml, params/agent.yaml). Every
override must be in the run's settings with its value, and nothing else may differ except the
`--allow` paths. Prints what is wrong and exits with status 1. Written for part D's fair pair
(D-074): the final recipe with and without randomization.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


class Loader(yaml.SafeLoader):
    """Python objects in the files (tuples, slices) are read as plain lists and mappings."""


def _plain(loader, suffix, node):
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    return loader.construct_scalar(node)


Loader.add_multi_constructor("tag:yaml.org,2002:python/", _plain)


def load(run: Path) -> dict:
    return {
        name: yaml.load((run / "params" / f"{name}.yaml").read_text(), Loader)
        for name in ("env", "agent")
    }


def differences(a, b, path: str = "") -> list[tuple[str, object, object]]:
    """(path, value in a, value in b) of everything that differs; a missing key counts."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted({*a, *b}, key=str):
            here = f"{path}.{key}" if path else str(key)
            if key not in a or key not in b:
                out.append((here, a.get(key, "<missing>"), b.get(key, "<missing>")))
            else:
                out += differences(a[key], b[key], here)
        return out
    return [] if a == b else [(path, a, b)]


def get(tree: dict, path: str):
    for key in path.split("."):
        if not isinstance(tree, dict) or key not in tree:
            return "<missing>"
        tree = tree[key]
    return tree


def problems(run: dict, reference: dict, overrides: list[str], allow: list[str]) -> list[str]:
    out, given = [], []
    for item in overrides:
        path, _, text = item.partition("=")
        given.append(path)
        want, got = yaml.safe_load(text), get(run, path)
        if got != want:
            out.append(f"{path} is {got!r}, not {want!r}")
    fine = [*given, *allow]
    for path, a, b in differences(run, reference):
        if not any(path == p or path.startswith(p + ".") for p in fine):
            out.append(f"{path} differs: {str(a)[:80]!r}, reference {str(b)[:80]!r}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--overrides", nargs="*", default=[])
    parser.add_argument("--allow", nargs="*", default=[])
    args = parser.parse_args()
    wrong = problems(load(args.run), load(args.reference), args.overrides, args.allow)
    for line in wrong:
        print(f"[settings] {line}")
    print(f"[settings] {args.run.name}: {'FAILED' if wrong else 'ok'}, against "
          f"{args.reference.name}, {len(args.overrides)} overrides")  # fmt: skip
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
