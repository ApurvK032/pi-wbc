#!/bin/bash
# The walk fix's training data (D-082): 1,000 clips of the scripted expert correcting one of
# GR00T's wrong stops, as a dataset beside the 1,000 ordinary demonstrations.
#
# Submit from the repository root; account and partition stay on the command line so they
# never enter the repository:
#   mkdir -p logs/slurm
#   sbatch -A <account> -p <partition> --export=ALL,PIWBC_COMMIT=$(git rev-parse HEAD) \
#       msi/jobs/corrections.sbatch
#
# Steps, each skipped if its result exists, so a job that was cut off can be submitted again:
#   record    1,440 unused training layouts (14000-15439), 96 at a time (about 95 min on an A40)
#   replay    the commands of the first 96 recordings again, the check of D-042
#   choose    the first 1,000 that qualify, and the clip of each (scripts/correction_manifest.py)
#   handoff   whether the clips end where the demonstrations can take over; if not, the clips are
#             extended to the end of the reach (scripts/raise_handoff.py, D-085)
#   render    the head camera at 50 frames per second, clips only
#   export    GR00T's dataset layout, its own statistics, and its own loader on 40 episodes
#   sampler   which frames each training run will draw, by GR00T's own sampling code (D-083)
#
# Results: logs/export/pi_wbc_g1_corrections_v1_50fps (the dataset), logs/walk_fix/corrections*.json,
# recordings in logs/dataset/corrections-v1, videos and four contact sheets in
# logs/render/corrections-v1-50fps; log: logs/slurm/piwbc-corrections-<job>.out.
#SBATCH --job-name=piwbc-corrections
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -uo pipefail
SIF=${PIWBC_SIF:-$HOME/containers/pi-wbc.sif}
GROOT=third_party/Isaac-GR00T-n1d6
RUN=logs/rsl_rl/pi_wbc_g1_student/slurm-5628865-full-range-long-r
OUT=logs/walk_fix
REC=logs/dataset/corrections-v1
VID=logs/render/corrections-v1-50fps
SET=logs/export/pi_wbc_g1_corrections_v1_50fps
cd "${SLURM_SUBMIT_DIR}" || exit 1
[ -f "${RUN}/model_2999.pt" ] || { echo "no checkpoint: ${RUN}/model_2999.pt"; exit 1; }
[ -x "${GROOT}/.venv/bin/python" ] || { echo "no GR00T environment at ${GROOT}/.venv"; exit 1; }
DEMOS=logs/export/pi_wbc_g1_pick_place_train_v1_50fps
[ -s "${DEMOS}/meta/relative_stats.json" ] || { echo "no demonstrations at ${DEMOS}"; exit 1; }
DEMO_REC=logs/dataset/train-v1  # the same demonstrations' recordings
[ -e "${DEMO_REC}/10000.npz" ] || { echo "no recordings at ${DEMO_REC}"; exit 1; }
[ -e "${OUT}/corrections-sampler.json" ] && { echo "the dataset is finished: ${SET}"; exit 1; }

COMMIT=${PIWBC_COMMIT:-$(git rev-parse HEAD)}
SNAP=logs/snapshots/${SLURM_JOB_ID}
git worktree add --detach --quiet "${SNAP}" "${COMMIT}" || exit 1
trap 'git worktree remove --force "${SNAP}"' EXIT
export PYTHONPATH="${PWD}/${SNAP}/src${PYTHONPATH:+:${PYTHONPATH}}"
echo "commit ${COMMIT:0:7}, run from a copy at ${SNAP}"
grep -q '"lean"' "${SNAP}/results/walk_fix/wrong_stops.json" \
    || { echo "the wrong stops don't say where GR00T leaned (D-083)"; exit 1; }
echo "node $(hostname -s), GPU $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
mkdir -p "${OUT}"

ours() { apptainer exec --nv "${SIF}" uv run --frozen python "${SNAP}/scripts/$1" "${@:2}"; }
groot() { apptainer exec --nv "${SIF}" "${GROOT}/.venv/bin/python" "$@"; }
step() { # name, the file it must write, what to show of its log, then the command
    local name=$1 made=$2 show=$3 log="${OUT}/corrections-$1.log"
    echo "== ${name}; $(date '+%T')"
    if [ -s "${made}" ]; then
        echo "kept from an earlier job"
    elif ! "${@:4}" > "${log}" 2>&1 || [ ! -s "${made}" ]; then
        echo "FAILED: the last lines of ${log}"
        tail -30 "${log}"
        exit 1
    fi
    grep -hE "${show}" "${log}" | tail -20
}

step record "${OUT}/corrections.json" '^\[expert\] (success|shared judge)' \
    ours expert_rollout.py --run "${RUN}" \
    --wrong-stops "${SNAP}/results/walk_fix/wrong_stops.json" \
    --first-seed 14000 --episodes 1440 --num-envs 96 --record "${REC}" \
    --out "${OUT}/corrections.json" --viz none
step replay "${OUT}/corrections-replay.json" '^\[replay\] [0-9]+/' \
    ours replay_check.py --episodes "${REC}" --limit 96 --num-envs 96 --run "${RUN}" \
    --out "${OUT}/corrections-replay.json" --viz none
step choose "${OUT}/corrections-manifest.json" '^\[corrections\]' \
    ours correction_manifest.py --run "${OUT}/corrections.json" --recordings "${REC}" \
    --replay "${OUT}/corrections-replay.json" --count 1000 \
    --out "${OUT}/corrections-manifest.json"
step handoff "${OUT}/corrections-handoff.json" '^\[handoff\]' \
    ours raise_handoff.py --manifest "${OUT}/corrections-manifest.json" --recordings "${REC}" \
    --demos "${DEMO_REC}" --out "${OUT}/corrections-handoff.json"
CLIPS=${OUT}/corrections-manifest.json
if grep -q '"extend": true' "${OUT}/corrections-handoff.json"; then
    CLIPS=${OUT}/corrections-manifest-reach.json
    step choose-reach "${CLIPS}" '^\[corrections\] [0-9]+ clips' \
        ours correction_manifest.py --run "${OUT}/corrections.json" --recordings "${REC}" \
        --replay "${OUT}/corrections-replay.json" --count 1000 --through reach --out "${CLIPS}"
fi
step render "${VID}/render.json" '^\[render\] [0-9]+ videos' \
    ours render_episodes.py --episodes "${REC}" --seeds "${CLIPS}" \
    --fps 50 --sheets 4 --out "${VID}" --viz none
# the export refuses a folder that exists: one left unfinished by a job that was cut off is
# moved aside, not deleted
if [ -e "${SET}" ] && [ ! -s "${SET}/meta/pi_wbc.json" ]; then
    mv "${SET}" "${SET}-unfinished-${SLURM_JOB_ID}"
fi
step export "${SET}/meta/pi_wbc.json" '^\[export\]' \
    ours export_dataset.py --recordings "${REC}" --render "${VID}" \
    --seeds "${CLIPS}" --workers 8 --out "${SET}"
# both files: GR00T stops if one dataset has relative statistics and the other has not
step statistics "${SET}/meta/relative_stats.json" 'Computing statistics for action' \
    groot "${GROOT}/gr00t/data/stats.py" --dataset-path "${SET}" \
    --embodiment-tag UNITREE_G1
[ -s "${SET}/meta/stats.json" ] || { echo "FAILED: no ${SET}/meta/stats.json"; exit 1; }
step check "${OUT}/corrections-check.json" '^\[groot\] [0-9]+ episodes passed' \
    groot "${SNAP}/scripts/check_groot_dataset.py" --dataset "${SET}" --episodes 40 \
    --out "${OUT}/corrections-check.json"
step sampler "${OUT}/corrections-sampler.json" '^\[sampler\]' \
    groot "${SNAP}/scripts/groot_sampler_trace.py" --dataset "${DEMOS}" "${SET}" --seeds 42 43 \
    --out "${OUT}/corrections-sampler.json"
echo "CORRECTIONS: the dataset is ready, $(du -shL "${SET}" | cut -f1) in ${SET}"
echo "done; $(date '+%T')"
