# Running on MSI

Long training runs, motion imitation, rendering and VLA fine-tuning run on the Minnesota
Supercomputing Institute (MSI) cluster. This page is the recipe; the Slurm account,
partition and user name are placeholders here and stay out of the repository.

## How it is set up

- **Code** reaches MSI only through git: a clone of this public repository, updated with
  `git pull`. Every job prints the commit it ran from, and result files record it.
- **Container.** MSI's nodes run Rocky Linux 8 (glibc 2.28). Some of Isaac Lab 3.0's
  dependencies (open3d, usd-exchange, omniverseclient) need glibc 2.34 or newer, so everything
  runs in an Apptainer container built from [`msi/pi-wbc.def`](../msi/pi-wbc.def): Ubuntu 24.04,
  Python 3.12 and uv, the same as the workstation. It builds without admin rights.
- **Python environment.** Not baked into the image: `uv sync --frozen` inside the container
  creates `.venv` in the clone from the same `uv.lock` as the workstation, so package versions
  match exactly.
- **GPUs.** Isaac Lab 3.0 needs NVIDIA driver 580.65.06 or newer; MSI's L40S nodes had
  580.178.04 (checked 2026-10-28). Compute nodes can reach the internet, so Isaac Lab
  downloads robot assets on first use.

## One-time setup

On a login node, from the home directory:

```
conda deactivate                                   # if conda's base env is active
git clone --branch <branch> https://github.com/ApurvK032/pi-wbc.git ~/pi-wbc
mkdir -p ~/containers
apptainer build ~/containers/pi-wbc.sif ~/pi-wbc/msi/pi-wbc.def
cd ~/pi-wbc && apptainer exec ~/containers/pi-wbc.sif uv sync --frozen
```

The environment takes about 8 GB (`.venv` plus uv's cache in `~/.cache/uv`); the image 151 MB
before FFmpeg was added (2026-11-04: GR00T's video decoder, torchcodec, needs its libraries; the
first GR00T job failed in its first batch without them). Rebuild the image only when
`msi/pi-wbc.def` changes; re-run `uv sync --frozen` when `uv.lock` changes.

## Jobs

Job scripts are in [`msi/jobs/`](../msi/jobs/). Submit from the clone's root, with the
account and partition on the command line:

```
cd ~/pi-wbc && git pull
mkdir -p logs/slurm
sbatch -A <account> -p <partition> msi/jobs/train_stage0.sbatch [seed]
sbatch -A <account> -p <partition> msi/jobs/bench_stage0.sbatch
squeue --me                                        # your jobs only
tail -f logs/slurm/piwbc-stage0-<jobid>.out
```

| Script | What it does | Time limit |
|---|---|---|
| `train_stage0.sbatch` | Trains `PiWbc-G1-Flat-Stage0` (4096 envs, 1500 iterations), then exports the policy for the MuJoCo bench | 1.5 h |
| `train.sbatch` | Trains any of our tasks (first argument, e.g. `PiWbc-G1-Gait`), then exports the policy; runs from a copy of the commit passed as `PIWBC_COMMIT` at submission (see the script) | 3 h |
| `training_clip.sbatch` | Repeats a teacher's first 200 iterations and films 256 robots at seven points of its training, for the front page (argument: the final teacher's checkpoint); took 15 min on an A40 | 1.5 h |
| `condition_levels.sbatch` | Stage 5, part D, step 1: checks that the harder conditions apply, then the scripted expert at every candidate level through our controller and NVIDIA's, 40 runs of 96 layouts and two of 256, and the ablation recipe's six controllers in normal conditions; finished runs are skipped when it is submitted again | 5 h |
| `condition_grid.sbatch` | Stage 5, part D, step 2: the scripted expert on the 256 validation layouts, normal conditions and the four chosen harder ones, for the controllers named on the command line; finished runs are skipped when it is submitted again | 6 h |
| `small_turn.sbatch` | Stage 5, part D: the scripted expert with a larger smallest turn command, on 96 development layouts through our three seeds and NVIDIA's, against the present one; prints the verdict of D-075's rule | 3 h |
| `final_recipe_plain.sbatch` | Stage 5, part D: the final controller's recipe with all randomization off, one training seed per job; stops if any other setting differs from the final controller's; finished stages are skipped when it is submitted again | 9 h |
| `wrong_stop_pilot.sbatch` | The walk fix's pilot (D-080): the scripted expert, first sent to GR00T's wrong stops, on 96 unused training layouts; prints the verdict | 1 h |
| `wrong_stop_pilot2.sbatch` | The second pilot (D-081): the scripted expert on 384 unused training layouts, as usual and after one of GR00T's wrong stops; compares them layout by layout and prints the verdict; finished runs are kept when it is submitted again | 2 h |
| `corrections.sbatch` | The walk fix's training data (D-082): records the scripted expert correcting GR00T's wrong stops on 1,440 unused training layouts, checks replays, checks that 1,000 clips end where the demonstrations can take over (and extends them if not), renders and exports them, loads them with GR00T's own loader and traces what each training run will draw; finished steps are kept when it is submitted again | 5 h |
| `teacher_student.sbatch` | Trains `PiWbc-G1-Teacher`, distills `PiWbc-G1-Student` from it (starting at the teacher's curriculum level), exports the student; same commit pinning as `train.sbatch` | 4 h |
| `ablation.sbatch` | Stage 1 ablation: for each configuration given (a randomization group switched off, or `none` for all), trains a teacher and a student that warms up to the teacher's level (D-021) and exports the student; `curriculum` and `teacher` are the two training ablations (D-020); about 65 min per configuration on an L40S | 6 h (set with `--time`) |
| `bench_stage0.sbatch` | Throughput sweep, 512-16384 environments, of the built-in G1 flat task | 45 min |

Both run well inside the 24 h GPU limit, so they have no checkpoint-and-requeue logic yet;
stage 1's long runs will add it.

**Ask for an L40S.** The scripts ask for any GPU (`--gres=gpu:1`), which has mostly meant an
A40. The L40S trains about twice as fast: the stage 0 task ran at 144,000 simulation steps per
second on one (one run) against 75,000-79,000 on the A40 (12 runs). So a teacher-student job of
about 2 h on an A40 should take about 1 h, which beats an A40 now unless the L40S queue wait is
over an hour. Add `--gres=gpu:l40s:1` to `sbatch` (`sinfo -o "%P %G"` lists the GPU types of
each partition); the command line overrides the script's `#SBATCH` line. Check first that one
is free or soon will be: `sinfo -p <partition> -N -O "NodeList:10,Gres:28,GresUsed:44"` shows
the GPUs in use per node, and `squeue -t R -w <L40S nodes> -o "%.10i %.7N %.12L %b"` the time
left of the jobs on them. When every L40S is taken for hours, ask for any GPU instead.

Some partitions allow only one running job per user: further jobs wait with reason
`AssocMaxJobsLimit` and start, one by one, as earlier ones end. `sacctmgr -n show assoc
user=$USER format=account,partition%20,maxjobs` shows these limits.

## Bringing results home

Run on the workstation, in the repository (one login with password and Duo):

```
rsync -av --mkpath <user>@agate.msi.umn.edu:pi-wbc/logs/results/ results/
rsync -avm --include='*/' --include='exported/***' --include='params/***' \
    --include='events.out.tfevents*' --include='*.out' --exclude='*' \
    <user>@agate.msi.umn.edu:pi-wbc/logs/ logs/
```

The first copies small result files into `results/`, to be committed on the workstation. The
second copies the exported policies, run settings, training curves and job logs, but not the
checkpoints, into the ignored `logs/`.

## Working rules

- Commands are run by hand on MSI, one short block at a time, each labelled read-only,
  creates files, overwrites/deletes, or spends GPU time.
- Each session starts with `set +H`, so a `!` in a pasted line is not a history command.
- Jobs write only under the ignored `logs/` folder. A job that wrote a tracked file made the
  next `git pull` fail once that file was committed on the workstation, and the jobs submitted
  after it ran old code (2026-10-28).
- A submission block submits only if the clone is at the expected commit, and its output,
  including the commit line, is checked before the jobs are counted on.
- Use `squeue --me` and similar, so output never lists other users; cluster output that names
  other users is never committed.
- GR00T's checkpoints (about 23 GB each) go to the group's storage, not the home directory,
  which filled up once and left a run hanging for a day (D-055). `groot_finetune.sbatch` stops
  at its start if it cannot write to its output folder.
