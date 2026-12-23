#!/bin/bash
# Film a crowd of robots over a teacher's training, for the front page (scripts/training_clip.py).
#
# Submit from the repository root; account and partition stay on the command line so they
# never enter the repository:
#   mkdir -p logs/slurm
#   sbatch -A <account> -p <partition> --export=ALL,PIWBC_COMMIT=$(git rev-parse HEAD) \
#       msi/jobs/training_clip.sbatch <final teacher checkpoint>
#
# The controller's own teacher saved no checkpoint between iterations 0 and 200, where the robots
# learn to stay up, so the job repeats its first 200 iterations (same recipe and seed: the task's
# defaults, the finer speed reward at 0.5, seed 1; D-022) and saves every 25. The last clip is
# the final teacher itself. Order: a short film of the final checkpoint, so a filming error shows
# before anything is trained; the repeat; the films.
#
# Output: logs/training_clip/<jobid>/ (one folder of pictures and one .json per checkpoint) and
# logs/training_clip/<jobid>.tar with the same; the repeat's checkpoints in
# logs/rsl_rl/pi_wbc_g1_teacher/slurm-<jobid>-clip/; logs in logs/slurm/piwbc-clip-<jobid>*.
#SBATCH --job-name=piwbc-clip
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
FINAL=${1:?usage: training_clip.sbatch <final teacher checkpoint>}
SIF=${PIWBC_SIF:-$HOME/containers/pi-wbc.sif}
RUN=slurm-${SLURM_JOB_ID}-clip
cd "${SLURM_SUBMIT_DIR}"
[ -f "${FINAL}" ] || { echo "no checkpoint ${FINAL}"; exit 1; }

COMMIT=${PIWBC_COMMIT:-$(git rev-parse HEAD)}
SNAP=logs/snapshots/${SLURM_JOB_ID}
git worktree add --detach --quiet "${SNAP}" "${COMMIT}"
trap 'git worktree remove --force "${SNAP}"' EXIT
export PYTHONPATH="${PWD}/${SNAP}/src${PYTHONPATH:+:${PYTHONPATH}}"
echo "commit ${COMMIT:0:7}, run from a copy at ${SNAP}"
echo "node $(hostname -s), GPU $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"

OUT=logs/training_clip/${SLURM_JOB_ID}
LOG=logs/slurm/piwbc-clip-${SLURM_JOB_ID}
mkdir -p "${OUT}"
run() { apptainer exec --nv "${SIF}" uv run --frozen "$@"; }
film() { run python "${SNAP}/scripts/training_clip.py" film --viz none "$@" physics=newton_mjwarp; }

echo "filming test; $(date '+%T')"
film --checkpoints "${FINAL}" --level 1 --num-envs 16 --seconds 0.4 --out "${OUT}/test" \
    > "${LOG}-test.log" 2>&1 || { tail -30 "${LOG}-test.log"; exit 1; }
[ "$(ls "${OUT}"/test/it*/near-*.jpg | wc -l)" -eq 5 ] || { echo "the test wrote no pictures"; exit 1; }

echo "the first 200 iterations again; $(date '+%T')"
run isaaclab train --rl_library rsl_rl --task PiWbc-G1-Teacher --num_envs 4096 --seed 1 \
    --max_iterations 201 --run_timestamp "${RUN}" physics=newton_mjwarp \
    env.rewards.track_lin_vel_xy_fine.weight=0.5 agent.save_interval=25 \
    > "${LOG}-train.log" 2>&1 || { tail -30 "${LOG}-train.log"; exit 1; }
T=logs/rsl_rl/pi_wbc_g1_teacher/${RUN}

echo "filming; $(date '+%T')"
film --checkpoints "${T}"/model_{0,50,75,100,150,200}.pt --level 0 --out "${OUT}" \
    > "${LOG}-early.log" 2>&1 || { tail -30 "${LOG}-early.log"; exit 1; }
film --checkpoints "${FINAL}" --level 1 --out "${OUT}" \
    > "${LOG}-final.log" 2>&1 || { tail -30 "${LOG}-final.log"; exit 1; }
grep -h '^\[clip\]' "${LOG}-early.log" "${LOG}-final.log"
tar -cf "${OUT}.tar" -C "${OUT}" .
echo "done: ${OUT}.tar, $(du -m "${OUT}.tar" | cut -f1) MB; $(date '+%T')"
