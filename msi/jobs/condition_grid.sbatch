#!/bin/bash
# Stage 5, part D, step 2 (docs/STAGE5_PART_D.md, D-071 to D-074): the scripted expert on the 256
# validation layouts in normal conditions and the four chosen harder ones.
#
# Submit from the repository root; account and partition stay on the command line so they
# never enter the repository:
#   mkdir -p logs/slurm
#   sbatch -A <account> -p <partition> --export=ALL,PIWBC_COMMIT=$(git rev-parse HEAD) \
#       msi/jobs/condition_grid.sbatch <controller>...
#
#   ours-s1 ours-s2 ours-s3   our final controller, training seeds 1-3: five conditions
#   nvidia                    NVIDIA's: five conditions
#   plain-s1 .. plain-s3      our final recipe without randomization: five conditions (D-074)
#   full-s1 .. full-s3        stage 1's ablation recipe, all randomization: normal only (D-073)
#   none-s1 .. none-s3        the same recipe without randomization: normal only (D-073)
#
# A run is one controller in one condition, about 25 min (ours) or 50 min (NVIDIA's) with
# PIWBC_PARALLEL runs (default 2) sharing the GPU. Finished runs are skipped, so a job can be
# submitted again; two jobs at the same time must not name the same controller. Results:
# logs/conditions/val/<controller>-<condition>.json; logs: logs/slurm/piwbc-grid-<job>.out and
# logs/slurm/piwbc-grid-<job>/.
#SBATCH --job-name=piwbc-grid
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -uo pipefail
HARDER=(kick-0.2 floor-0.2 delay-50 mass-6) # chosen on the development layouts (D-073)
[ $# -gt 0 ] || { echo "usage: condition_grid.sbatch <controller>..."; exit 1; }
SIF=${PIWBC_SIF:-$HOME/containers/pi-wbc.sif}
PARALLEL=${PIWBC_PARALLEL:-2}
STUDENTS=logs/rsl_rl/pi_wbc_g1_student
cd "${SLURM_SUBMIT_DIR}" || exit 1

folder() { # a controller's run folder (NVIDIA's runs still read our seed 1's configuration)
    case $1 in
        ours-s1 | nvidia) echo "${STUDENTS}/slurm-5628865-full-range-long-r" ;;
        ours-s2) echo "${STUDENTS}/slurm-5571880-full-range-long" ;;
        ours-s3) echo "${STUDENTS}/slurm-5538135-full-range-long" ;;
        plain-s[123]) echo "${STUDENTS}/final-plain-${1#plain-}-student" ;;
        full-s[123]) echo "${STUDENTS}/pc-ts-full-student-ramp-${1#full-}-1000it" ;;
        none-s1) echo "${STUDENTS}/pc-abl-none-student-ramp-s1-1000it" ;;
        none-s2) echo "${STUDENTS}/slurm-5335806-abl-none" ;;
        none-s3) echo "${STUDENTS}/slurm-5335807-abl-none" ;;
    esac
}
checkpoint() { case $1 in full-* | none-*) echo model_999.pt ;; *) echo model_2999.pt ;; esac; }

for controller in "$@"; do
    [ -n "$(folder "${controller}")" ] || { echo "unknown controller: ${controller}"; exit 1; }
    file=$(folder "${controller}")/$(checkpoint "${controller}")
    [ -f "${file}" ] || { echo "no checkpoint: ${file}"; exit 1; }
    if [ "${controller}" = nvidia ] && [ ! -d third_party/gr00t_wbc/policy ]; then
        echo "NVIDIA's policies are not here"
        exit 1
    fi
done

COMMIT=${PIWBC_COMMIT:-$(git rev-parse HEAD)}
SNAP=logs/snapshots/${SLURM_JOB_ID}
git worktree add --detach --quiet "${SNAP}" "${COMMIT}" || exit 1
trap 'git worktree remove --force "${SNAP}"' EXIT
export PYTHONPATH="${PWD}/${SNAP}/src${PYTHONPATH:+:${PYTHONPATH}}"
echo "commit ${COMMIT:0:7}, run from a copy at ${SNAP}"
echo "node $(hostname -s), GPU $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"

OUT=logs/conditions/val
LOG=logs/slurm/piwbc-grid-${SLURM_JOB_ID}
FAILED=${LOG}/failed
mkdir -p "${OUT}" "${LOG}"
rm -f "${FAILED}"

expert() { # <controller> <condition>
    local name=$1-$2
    local out=${OUT}/${name}.json log=${LOG}/${name}.log start=${SECONDS}
    [ -s "${out}" ] && { echo "${name}: done before"; return 0; }
    local args=(--run "$(folder "$1")" --checkpoint "$(checkpoint "$1")")
    case $1 in
        nvidia) args+=(--low-level nvidia) ;;
        full-* | none-*) args+=(--history 6) ;;
    esac
    if apptainer exec --nv "${SIF}" uv run --frozen python "${SNAP}/scripts/expert_rollout.py" \
        "${args[@]}" --condition "$2" --first-seed 40000 --episodes 256 --num-envs 64 \
        --out "${out}" --viz none > "${log}" 2>&1 && [ -s "${out}" ]; then
        echo "${name}: $(grep -h 'shared judge' "${log}" | sed 's/.*judge: //'), $((SECONDS - start)) s"
    else
        echo "FAILED: ${name}"
        tail -15 "${log}"
        return 1
    fi
}

echo "== runs, ${PARALLEL} at a time; $(date '+%T')"
for controller in "$@"; do
    conditions=(normal "${HARDER[@]}")
    case ${controller} in full-* | none-*) conditions=(normal) ;; esac
    for condition in "${conditions[@]}"; do
        while [ "$(jobs -rp | wc -l)" -ge "${PARALLEL}" ]; do sleep 2; done
        { expert "${controller}" "${condition}" || touch "${FAILED}"; } &
    done
done
wait
[ -e "${FAILED}" ] && { echo "some runs failed: submit the job again to run only those"; exit 1; }
echo "done; $(date '+%T')"
