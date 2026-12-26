#!/bin/bash
# Stage 5, part D, step 1 (docs/STAGE5_PART_D.md, D-071): check that the harder conditions apply,
# then run the scripted expert at every candidate level, to choose how hard each condition is.
#
# Submit from the repository root; account and partition stay on the command line so they
# never enter the repository:
#   mkdir -p logs/slurm
#   sbatch -A <account> -p <partition> --export=ALL,PIWBC_COMMIT=$(git rev-parse HEAD) \
#       msi/jobs/condition_levels.sbatch
#
# 1. scripts/check_conditions.py: the job stops if any check fails. A controller of stage 1's
#    ablation is loaded too (step 2 needs them); if its weights are missing or do not load, the
#    job says so and goes on.
# 2. Normal conditions on the 256 validation layouts, to compare with the known results of the
#    unchanged code (245 through ours, 243 through NVIDIA's). Step 2 uses these two runs.
# 3. 20 conditions on development layouts 50000-50095 through both controllers, 40 runs (13
#    conditions in the first round, D-071; 7 more in the second, D-072).
# 4. The six controllers of stage 1's ablation recipe (all randomization on, and none; three
#    training seeds each) on the same layouts in normal conditions: can they do the task at all?
# 5. scripts/condition_levels.py prints the table and the level its rule keeps.
#
# PIWBC_PARALLEL runs (default 2) share the GPU. Finished runs are skipped, so the job can be
# submitted again. Results: logs/conditions/{check,val,dev,pilot}/ and logs/conditions/levels.json;
# logs: logs/slurm/piwbc-cond-<job>.out and logs/slurm/piwbc-cond-<job>/.
#SBATCH --job-name=piwbc-cond
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -uo pipefail
SIF=${PIWBC_SIF:-$HOME/containers/pi-wbc.sif}
PARALLEL=${PIWBC_PARALLEL:-2}
STUDENTS=logs/rsl_rl/pi_wbc_g1_student
OURS=${STUDENTS}/slurm-5628865-full-range-long-r  # the final controller, training seed 1
ABLATED=${STUDENTS}/slurm-5335806-abl-none        # no randomization, training seed 2
recipe() { # the run folder of a controller of stage 1's ablation recipe: all randomization, or none
    case $1 in
        full-s[123]) echo "${STUDENTS}/pc-ts-full-student-ramp-${1#full-}-1000it" ;;
        none-s1) echo "${STUDENTS}/pc-abl-none-student-ramp-s1-1000it" ;;
        none-s2) echo "${ABLATED}" ;;
        none-s3) echo "${STUDENTS}/slurm-5335807-abl-none" ;;
    esac
}
cd "${SLURM_SUBMIT_DIR}" || exit 1
for name in {full,none}-s{1,2,3}; do
    [ -f "$(recipe "${name}")/model_999.pt" ] || { echo "no checkpoint for ${name}"; exit 1; }
done
[ -f "${OURS}/model_2999.pt" ] || { echo "no checkpoint in ${OURS}"; exit 1; }
[ -d third_party/gr00t_wbc/policy ] || { echo "NVIDIA's policies are not here"; exit 1; }

COMMIT=${PIWBC_COMMIT:-$(git rev-parse HEAD)}
SNAP=logs/snapshots/${SLURM_JOB_ID}
git worktree add --detach --quiet "${SNAP}" "${COMMIT}" || exit 1
trap 'git worktree remove --force "${SNAP}"' EXIT
export PYTHONPATH="${PWD}/${SNAP}/src${PYTHONPATH:+:${PYTHONPATH}}"
echo "commit ${COMMIT:0:7}, run from a copy at ${SNAP}"
echo "node $(hostname -s), GPU $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"

OUT=logs/conditions
LOG=logs/slurm/piwbc-cond-${SLURM_JOB_ID}
mkdir -p "${OUT}/check" "${OUT}/val" "${OUT}/dev" "${OUT}/pilot" "${LOG}"
run() { apptainer exec --nv "${SIF}" uv run --frozen "$@"; }

check() { # <name> <condition> [arguments]
    local name=$1 condition=$2
    shift 2
    run python "${SNAP}/scripts/check_conditions.py" --condition "${condition}" --viz none \
        --out "${OUT}/check/${name}.json" "$@" > "${LOG}/check-${name}.log" 2>&1
    local status=$?
    grep -q "^\[check\] ${condition}: ok " "${LOG}/check-${name}.log" || status=1
    grep -h '^\[check\]' "${LOG}/check-${name}.log"
    [ ${status} -eq 0 ] || tail -30 "${LOG}/check-${name}.log"
    return ${status}
}

expert() { # <result file> <controller> <condition> <first seed> <episodes> <robots>
    local out=$1 controller=$2 log
    [ -s "${out}" ] && { echo "${out}: done before"; return 0; }
    log=${LOG}/$(basename "$(dirname "${out}")")-$(basename "${out}" .json).log
    local args=(--run "${OURS}")
    [ "${controller}" = nvidia ] && args+=(--low-level nvidia)
    [ "${controller}" = ablated ] && args=(--run "${ABLATED}" --checkpoint model_999.pt --history 6)
    [ -n "$(recipe "${controller}")" ] \
        && args=(--run "$(recipe "${controller}")" --checkpoint model_999.pt --history 6)
    local start=${SECONDS}
    if run python "${SNAP}/scripts/expert_rollout.py" "${args[@]}" --condition "$3" \
        --first-seed "$4" --episodes "$5" --num-envs "$6" --out "${out}" --viz none \
        > "${log}" 2>&1 && [ -s "${out}" ]; then
        echo "$(basename "$(dirname "${out}")")/$(basename "${out}" .json): $(grep -h 'shared judge' "${log}" | sed 's/.*judge: //')," \
            "$((SECONDS - start)) s"
    else
        echo "FAILED: ${out}"
        tail -15 "${log}"
        return 1
    fi
}

echo "== checks; $(date '+%T')"
check normal normal || exit 1
check together kick-1.0+floor-0.1+delay-60+mass-3 --baseline "${OUT}/check/normal.json" || exit 1
if [ -f "${ABLATED}/model_999.pt" ]; then
    expert "${OUT}/check/ablated.json" ablated normal 50000 8 8 \
        || echo "NOTE: the ablation's controller does not load; step 2 needs this fixed"
else
    echo "NOTE: ${ABLATED}/model_999.pt is not here; step 2 needs it or the export"
fi

echo "== runs, ${PARALLEL} at a time; $(date '+%T')"
FAILED=${LOG}/failed
rm -f "${FAILED}"
start() { # as `expert`, in the background, once fewer than PARALLEL are running
    while [ "$(jobs -rp | wc -l)" -ge "${PARALLEL}" ]; do sleep 2; done
    { expert "$@" || touch "${FAILED}"; } &
}
for controller in ours-s1 nvidia; do
    start "${OUT}/val/${controller}-normal.json" "${controller}" normal 40000 256 64
done
for controller in {full,none}-s{1,2,3}; do
    start "${OUT}/pilot/${controller}-normal.json" "${controller}" normal 50000 96 96
done
for condition in normal kick-{0.2,0.3,0.4,0.5,1.0,1.5} floor-{0.4,0.2,0.15,0.1} \
    delay-{20,40,50,60} mass-{2,3,4,6,8}; do
    for controller in ours-s1 nvidia; do
        start "${OUT}/dev/${controller}-${condition}.json" "${controller}" "${condition}" 50000 96 96
    done
done
wait
[ -e "${FAILED}" ] && { echo "some runs failed: submit the job again to run only those"; exit 1; }

echo "== levels; $(date '+%T')"
run python "${SNAP}/scripts/condition_levels.py" --results "${OUT}/dev" --out "${OUT}/levels.json" \
    || exit 1
echo "done; $(date '+%T')"
