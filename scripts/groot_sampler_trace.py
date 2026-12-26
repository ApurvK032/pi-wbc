"""Which frames a GR00T training run will draw, and in what order (D-083). No GPU, no video.

Runs in GR00T's environment. Builds GR00T's own sharded datasets and mixture for the datasets given,
exactly as its DatasetFactory does, but its shards hold only (dataset, episode, step) instead of
pictures. Replays the order in which the training sees them: the data loader's workers take turns,
one whole batch each. For every seed it prints the share of the last dataset in the whole run and in
each quarter, the longest run of batches without it, and how often its episodes' first steps are
drawn; and it checks that every frame drawn has a full action chunk after it.

    third_party/Isaac-GR00T-n1d6/.venv/bin/python scripts/groot_sampler_trace.py \\
        --dataset logs/export/pi_wbc_g1_pick_place_train_v1_50fps \\
        logs/export/pi_wbc_g1_corrections_v1_50fps --seeds 42 43 --out logs/walk_fix/sampler.json
"""

import argparse
import contextlib
import io
import itertools
import json
import types
from pathlib import Path

import numpy as np

QUARTERS = 4


def stream(sets: list, weights: list[float], seed: int, worker: int, workers: int, module):
    """The (dataset, episode, step) one data loader worker yields, by GR00T's own code."""
    module.get_worker_info = lambda: types.SimpleNamespace(id=worker, num_workers=workers)
    mixture = module.ShardedMixtureDataset(sets, weights, _NoProcessor(), seed=seed)
    # the schedule reads the worker's number at the first step: take that step now
    it = iter(mixture)
    first = next(it)
    return itertools.chain([first], it)


class _NoProcessor:
    def set_statistics(self, *args, **kw):
        pass


def longest(quiet: np.ndarray) -> int:
    """The longest run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], quiet.astype(int), [0]])))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def trace(sets: list, seed: int, steps: int, batch: int, workers: int, module) -> dict:
    lengths = np.array([len(s) for s in sets])  # shards, as DatasetFactory weighs them
    weights = list(lengths / lengths.sum())
    with contextlib.redirect_stdout(io.StringIO()):
        streams = [stream(sets, weights, seed, w, workers, module) for w in range(workers)]
        drawn = np.array([
            list(itertools.islice(streams[k % workers], batch)) for k in range(steps)
        ])  # fmt: skip
    last = drawn[:, :, 0] == len(sets) - 1
    onset = [int((last & (drawn[:, :, 2] < n)).sum()) for n in (1, 15)]
    seen = len(np.unique(drawn[last][:, 1]))
    mixed = last.mean(axis=1)
    for d, s in enumerate(sets):  # every frame drawn has its whole action chunk
        mine = drawn[drawn[:, :, 0] == d]
        room = np.array([s.get_effective_episode_length(i) for i in range(s.episodes)])
        if (mine[:, 2] >= room[mine[:, 1]]).any() or (mine[:, 2] < 0).any():
            raise ValueError(f"dataset {d}: a frame without a whole action chunk was drawn")
    return {
        "seed": seed, "steps": steps, "batch": batch, "workers": workers,
        "share": float(last.mean()),
        "share_by_quarter": [float(q.mean()) for q in np.array_split(last, QUARTERS)],
        "batches_of_one_dataset": float(((mixed == 0) | (mixed == 1)).mean()),
        "longest_without": longest(mixed == 0), "longest_only": longest(mixed == 1),
        "draws_of_first_step": onset[0], "draws_of_first_15_steps": onset[1],
        "episodes_seen": seen,
    }  # fmt: skip


def main() -> None:
    import gr00t.data.dataset.sharded_mixture_dataset as mixture
    from gr00t.configs.data.data_config import DataConfig
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
    from gr00t.data.embodiment_tags import EmbodimentTag

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    class Indices(ShardedSingleStepDataset):
        def get_shard(self, idx: int) -> list:
            return [(self.number, ep, int(k)) for ep, ks in self.sharded_episodes[idx] for k in ks]

        def set_processor(self, processor) -> None:
            pass

    config, tag = DataConfig(), EmbodimentTag.UNITREE_G1
    out = []
    for seed in args.seeds:
        sets = []
        for number, path in enumerate(args.dataset):
            with contextlib.redirect_stdout(io.StringIO()):
                s = Indices(dataset_path=path, embodiment_tag=tag,
                            modality_configs=MODALITY_CONFIGS[tag.value],
                            shard_size=config.shard_size,
                            episode_sampling_rate=config.episode_sampling_rate, seed=seed,
                            allow_padding=config.allow_padding)  # fmt: skip
            s.number, s.episodes = number, len(s.episode_loader.episode_lengths)
            sets.append(s)
        r = trace(sets, seed, args.steps, args.batch, args.workers, mixture)
        out.append(r)
        quarters = " ".join(f"{100 * q:.1f}" for q in r["share_by_quarter"])
        print(f"[sampler] seed {seed}: corrections are {r['share']:.1%} of the samples (by quarter "
              f"{quarters}); at most {r['longest_without']} steps in a row without any and "
              f"{r['longest_only']} with nothing else; first step drawn {r['draws_of_first_step']} "
              f"times, first 15 {r['draws_of_first_15_steps']}; {r['episodes_seen']} of "
              f"{sets[-1].episodes} clips seen", flush=True)  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"dataset": [str(d) for d in args.dataset], "runs": out},
                                   indent=2) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
