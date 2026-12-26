#!/bin/bash
# The second pilot (D-081): what does starting from one of GR00T's wrong stops cost the expert?
#
# Submit from the repository root; account and partition stay on the command line so they
# never enter the repository:
#   mkdir -p logs/slurm
#   sbatch -A <account> -p <partition> --export=ALL,PIWBC_COMMIT=$(git rev-parse HEAD) \
#       msi/jobs/wrong_stop_pilot2.sbatch
#
# 384 unused training layouts (13096-13479), 96 at a time, through our controller of training
# seed 1, each run twice: the scripted expert as usual, and the expert first sent to a wrong stop
# (pi_wbc.stage3.detour). scripts/wrong_stop_pair.py compares them layout by layout and gives the
# verdict. About 50 minutes on an A40, from the first pilot's 371 s per 96 robots.
#
# If the job is cut off, submit it again: a run that finished is kept.
# Results: logs/walk_fix/pilot2-{usual,wrong,verdict}.json, and the recordings after a wrong stop in
# logs/walk_fix/pilot2-recordings; log: logs/slurm/piwbc-pilot2-<job>.out.
#SBATCH --job-name=piwbc-pilot2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -uo pipefail
SIF=${PIWBC_SIF:-$HOME/containers/pi-wbc.sif}
RUN=logs/rsl_rl/pi_wbc_g1_student/slurm-5628865-full-range-long-r
OUT=logs/walk_fix
cd "${SLURM_SUBMIT_DIR}" || exit 1
[ -f "${RUN}/model_2999.pt" ] || { echo "no checkpoint: ${RUN}/model_2999.pt"; exit 1; }
[ -e "${OUT}/pilot2-verdict.json" ] && { echo "the second pilot has its verdict: it is run once"; exit 1; }

COMMIT=${PIWBC_COMMIT:-$(git rev-parse HEAD)}
SNAP=logs/snapshots/${SLURM_JOB_ID}
git worktree add --detach --quiet "${SNAP}" "${COMMIT}" || exit 1
trap 'git worktree remove --force "${SNAP}"' EXIT
export PYTHONPATH="${PWD}/${SNAP}/src${PYTHONPATH:+:${PYTHONPATH}}"
echo "commit ${COMMIT:0:7}, run from a copy at ${SNAP}"
echo "node $(hostname -s), GPU $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
mkdir -p "${OUT}"

run() { # name, then this run's own options
    local out="${OUT}/pilot2-$1.json" log="${OUT}/pilot2-$1.log"
    echo "== the expert, $1; $(date '+%T')"
    if [ -s "${out}" ]; then
        echo "kept from an earlier job"
    else
        apptainer exec --nv "${SIF}" uv run --frozen python "${SNAP}/scripts/expert_rollout.py" \
            --run "${RUN}" --first-seed 13096 --episodes 384 --num-envs 96 "${@:2}" \
            --out "${out}" --viz none > "${log}" 2>&1
        if [ ! -s "${out}" ]; then
            echo "FAILED: the last lines of ${log}"
            tail -30 "${log}"
            exit 1
        fi
    fi
    grep -hE '^\[expert\] (success|shared judge)' "${log}"
}
run usual
run wrong --wrong-stops "${SNAP}/results/walk_fix/wrong_stops.json" \
    --record "${OUT}/pilot2-recordings"

echo "== verdict; $(date '+%T')"
apptainer exec "${SIF}" uv run --frozen python "${SNAP}/scripts/wrong_stop_pair.py" \
    --usual "${OUT}/pilot2-usual.json" --wrong "${OUT}/pilot2-wrong.json" \
    --out "${OUT}/pilot2-verdict.json" || exit 1
echo "done; $(date '+%T')"
