#!/bin/bash
# The pilot of D-080: can the scripted expert recover from the places GR00T stops at by mistake?
#
# Submit from the repository root; account and partition stay on the command line so they
# never enter the repository:
#   mkdir -p logs/slurm
#   sbatch -A <account> -p <partition> --export=ALL,PIWBC_COMMIT=$(git rev-parse HEAD) \
#       msi/jobs/wrong_stop_pilot.sbatch
#
# 96 unused training layouts (13000-13095), all at once, through our controller of training seed 1.
# Each robot walks to one of GR00T's wrong stops, stands there, and is then corrected by the expert
# (pi_wbc.stage3.detour); scripts/wrong_stop_pilot.py gives the verdict on the first 32 that
# stood at a wrong stop. A few minutes on an A40 or L40S.
#
# Results: logs/walk_fix/pilot.json, logs/walk_fix/pilot-verdict.json and the recordings in
# logs/walk_fix/pilot-recordings; log: logs/slurm/piwbc-pilot-<job>.out.
#SBATCH --job-name=piwbc-pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -uo pipefail
SIF=${PIWBC_SIF:-$HOME/containers/pi-wbc.sif}
RUN=logs/rsl_rl/pi_wbc_g1_student/slurm-5628865-full-range-long-r
OUT=logs/walk_fix
cd "${SLURM_SUBMIT_DIR}" || exit 1
[ -f "${RUN}/model_2999.pt" ] || { echo "no checkpoint: ${RUN}/model_2999.pt"; exit 1; }
[ -e "${OUT}/pilot.json" ] && { echo "${OUT}/pilot.json exists: the pilot is run once"; exit 1; }

COMMIT=${PIWBC_COMMIT:-$(git rev-parse HEAD)}
SNAP=logs/snapshots/${SLURM_JOB_ID}
git worktree add --detach --quiet "${SNAP}" "${COMMIT}" || exit 1
trap 'git worktree remove --force "${SNAP}"' EXIT
export PYTHONPATH="${PWD}/${SNAP}/src${PYTHONPATH:+:${PYTHONPATH}}"
echo "commit ${COMMIT:0:7}, run from a copy at ${SNAP}"
echo "node $(hostname -s), GPU $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
mkdir -p "${OUT}"

echo "== the expert, after GR00T's wrong stops; $(date '+%T')"
apptainer exec --nv "${SIF}" uv run --frozen python "${SNAP}/scripts/expert_rollout.py" \
    --run "${RUN}" --wrong-stops "${SNAP}/results/walk_fix/wrong_stops.json" \
    --first-seed 13000 --episodes 96 --num-envs 96 --record "${OUT}/pilot-recordings" \
    --out "${OUT}/pilot.json" --viz none > "${OUT}/pilot.log" 2>&1
if [ ! -s "${OUT}/pilot.json" ]; then
    echo "FAILED: the last lines of ${OUT}/pilot.log"
    tail -30 "${OUT}/pilot.log"
    exit 1
fi
grep -hE '^\[expert\] (success|shared judge)' "${OUT}/pilot.log"

echo "== verdict; $(date '+%T')"
apptainer exec "${SIF}" uv run --frozen python "${SNAP}/scripts/wrong_stop_pilot.py" \
    --run "${OUT}/pilot.json" --out "${OUT}/pilot-verdict.json" || exit 1
echo "done; $(date '+%T')"
