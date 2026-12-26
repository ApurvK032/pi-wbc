#!/bin/bash
# Stage 5, part D: does a larger smallest turn command free our controller of training seed 3,
# which stops short of the table, without hurting the others? (D-075)
#
# Submit from the repository root; account and partition stay on the command line so they
# never enter the repository:
#   mkdir -p logs/slurm
#   sbatch -A <account> -p <partition> --export=ALL,PIWBC_COMMIT=$(git rev-parse HEAD) \
#       msi/jobs/small_turn.sbatch
#
# The scripted expert on development layouts 50000-50095, in normal conditions and with a 50 ms
# delay, at 0.3 rad/s through our three seeds and NVIDIA's, and at 0.15 through seeds 2 and 3:
# 12 runs of 96. Seed 1's and NVIDIA's at 0.15 are in logs/conditions/dev from step 1
# (condition_levels.sbatch). scripts/small_turn.py then prints both side by side and the verdict.
#
# PIWBC_PARALLEL runs (default 2) share the GPU: about an hour in all. Finished runs are skipped,
# so the job can be submitted again. Results: logs/conditions/turn/ and logs/conditions/turn.json;
# logs: logs/slurm/piwbc-turn-<job>.out and logs/slurm/piwbc-turn-<job>/.
#SBATCH --job-name=piwbc-turn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -uo pipefail
SIF=${PIWBC_SIF:-$HOME/containers/pi-wbc.sif}
PARALLEL=${PIWBC_PARALLEL:-2}
STUDENTS=logs/rsl_rl/pi_wbc_g1_student
DEV=logs/conditions/dev
OUT=logs/conditions/turn
cd "${SLURM_SUBMIT_DIR}" || exit 1

folder() { # a controller's run folder (NVIDIA's runs still read our seed 1's configuration)
    case $1 in
        ours-s1 | nvidia) echo "${STUDENTS}/slurm-5628865-full-range-long-r" ;;
        ours-s2) echo "${STUDENTS}/slurm-5571880-full-range-long" ;;
        ours-s3) echo "${STUDENTS}/slurm-5538135-full-range-long" ;;
    esac
}
for controller in ours-s1 ours-s2 ours-s3; do
    file=$(folder "${controller}")/model_2999.pt
    [ -f "${file}" ] || { echo "no checkpoint: ${file}"; exit 1; }
done
[ -d third_party/gr00t_wbc/policy ] || { echo "NVIDIA's policies are not here"; exit 1; }
for name in {ours-s1,nvidia}-{normal,delay-50}; do
    [ -s "${DEV}/${name}.json" ] || { echo "no result of step 1: ${DEV}/${name}.json"; exit 1; }
done

COMMIT=${PIWBC_COMMIT:-$(git rev-parse HEAD)}
SNAP=logs/snapshots/${SLURM_JOB_ID}
git worktree add --detach --quiet "${SNAP}" "${COMMIT}" || exit 1
trap 'git worktree remove --force "${SNAP}"' EXIT
export PYTHONPATH="${PWD}/${SNAP}/src${PYTHONPATH:+:${PYTHONPATH}}"
echo "commit ${COMMIT:0:7}, run from a copy at ${SNAP}"
echo "node $(hostname -s), GPU $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"

LOG=logs/slurm/piwbc-turn-${SLURM_JOB_ID}
FAILED=${LOG}/failed
mkdir -p "${OUT}" "${LOG}"
rm -f "${FAILED}"

expert() { # <controller> <condition> <smallest turn, rad/s>
    local name=$1-$2-$3
    local out=${OUT}/${name}.json log=${LOG}/${name}.log start=${SECONDS}
    [ -s "${out}" ] && { echo "${name}: done before"; return 0; }
    local args=(--run "$(folder "$1")")
    [ "$1" = nvidia ] && args+=(--low-level nvidia)
    if apptainer exec --nv "${SIF}" uv run --frozen python "${SNAP}/scripts/expert_rollout.py" \
        "${args[@]}" --condition "$2" --min-turn "$3" --first-seed 50000 --episodes 96 \
        --num-envs 96 --out "${out}" --viz none > "${log}" 2>&1 && [ -s "${out}" ]; then
        echo "${name}: $(grep -h 'shared judge' "${log}" | sed 's/.*judge: //'), $((SECONDS - start)) s"
    else
        echo "FAILED: ${name}"
        tail -15 "${log}"
        return 1
    fi
}
start() { # as `expert`, in the background, once fewer than PARALLEL are running
    while [ "$(jobs -rp | wc -l)" -ge "${PARALLEL}" ]; do sleep 2; done
    { expert "$@" || touch "${FAILED}"; } &
}

echo "== runs, ${PARALLEL} at a time; $(date '+%T')"
for condition in normal delay-50; do
    for controller in ours-s3 ours-s2 ours-s1 nvidia; do
        start "${controller}" "${condition}" 0.3
    done
    for controller in ours-s3 ours-s2; do start "${controller}" "${condition}" 0.15; done
done
wait
[ -e "${FAILED}" ] && { echo "some runs failed: submit the job again to run only those"; exit 1; }

echo "== verdict; $(date '+%T')"
apptainer exec "${SIF}" uv run --frozen python "${SNAP}/scripts/small_turn.py" \
    --results "${OUT}" --before "${DEV}" --out logs/conditions/turn.json || exit 1
echo "done; $(date '+%T')"
