#!/bin/bash
# Stage 5, part D (D-074): the final controller's recipe with every randomization group off, one
# training seed per job. Its partner is the final controller of the same seed.
#
# Submit from the repository root; account and partition stay on the command line so they
# never enter the repository:
#   mkdir -p logs/slurm
#   sbatch -A <account> -p <partition> --gres=gpu:l40s:1 \
#       --export=ALL,PIWBC_COMMIT=$(git rev-parse HEAD) msi/jobs/final_recipe_plain.sbatch <seed>
#
# The stages are the final recipe's (D-022, D-024, D-026, D-028):
#   teacher1  3000 PPO iterations with the narrow speed reward; the curriculum sets the level
#   teacher2  7000 more, the level ramped from teacher1's last one to 1 over 300 iterations
#   student   3000 iterations of distillation, 25 past steps, the level warmed up from 0
# then the export. About 3 h 10 min on an L40S (43 + 104 + 42 min for the final seed 3).
#
# Just after each stage starts, scripts/compare_params.py compares their saved
# settings with the final controller's of the same seed: the job stops unless every randomization
# group is off and nothing else differs. For teacher1, which has no saved counterpart here, the
# reference is the later teacher, and the history and curriculum settings may differ.
#
# Output: logs/rsl_rl/pi_wbc_g1_{teacher,student}/final-plain-s<seed>-<stage>/, job log
# logs/slurm/piwbc-plain-<job>.out, training logs logs/slurm/final-plain-s<seed>-<stage>.log.
# Submitted again, the job skips finished stages; an unfinished stage's folder is renamed to
# <name>.stopped-<job> and the stage starts over. One stopped for its settings is renamed to
# <name>.wrong-<job>.
#SBATCH --job-name=piwbc-plain
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=09:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -uo pipefail
SEED=${1:?usage: final_recipe_plain.sbatch <seed 1, 2 or 3>}
case ${SEED} in # the final controller of this seed
    1) FINAL=slurm-5628865-full-range-long-r ;;
    2) FINAL=slurm-5571880-full-range-long ;;
    3) FINAL=slurm-5538135-full-range-long ;;
    *) echo "no final controller has seed ${SEED}"; exit 1 ;;
esac
SIF=${PIWBC_SIF:-$HOME/containers/pi-wbc.sif}
RUNS=logs/rsl_rl
cd "${SLURM_SUBMIT_DIR}" || exit 1
for kind in teacher student; do
    [ -f "${RUNS}/pi_wbc_g1_${kind}/${FINAL}/params/env.yaml" ] \
        || { echo "no settings of ${FINAL}'s ${kind}"; exit 1; }
done

COMMIT=${PIWBC_COMMIT:-$(git rev-parse HEAD)}
SNAP=logs/snapshots/${SLURM_JOB_ID}
git worktree add --detach --quiet "${SNAP}" "${COMMIT}" || exit 1
trap 'git worktree remove --force "${SNAP}"' EXIT
export PYTHONPATH="${PWD}/${SNAP}/src${PYTHONPATH:+:${PYTHONPATH}}"
echo "commit ${COMMIT:0:7}, run from a copy at ${SNAP}"
echo "node $(hostname -s), GPU $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"

run() { apptainer exec --nv "${SIF}" uv run --frozen "$@"; }

OFF=$(run python -c '
from pi_wbc.tasks.g1_robust import ABLATION_OVERRIDES as A
print(" ".join(o for group in A.values() for o in group))') || exit 1
read -r -a OFF <<< "${OFF}"
[ ${#OFF[@]} -ge 9 ] || { echo "the randomization overrides are missing: ${OFF[*]}"; exit 1; }
SPEED=env.rewards.track_lin_vel_xy_fine.weight=0.5
HISTORY=env.observations.policy.history_length=25
LEVELS=env.curriculum.upper_body_level.params
HELD=("${LEVELS}.raise_below=-1.0" "${LEVELS}.lower_above=2.0" "${LEVELS}.ramp_steps=7200")
FULL=(env.commands.body_pose.initial_level=1.0 env.commands.upper_body.initial_level=1.0)
echo "final recipe without randomization, seed ${SEED}; off: ${OFF[*]}"

folder() { echo "${RUNS}/pi_wbc_g1_${1%[12]}/final-plain-s${SEED}-$1"; }
log() { echo "logs/slurm/final-plain-s${SEED}-$1.log"; }
last_level() { # of a stage's training log
    tr '\r' '\n' < "$(log "$1")" | sed 's/\x1b\[[0-9;]*m//g' \
        | awk '/Curriculum\/upper_body_level/{v=$2} END{print v}'
}

stage() { # <stage> <task> <iterations> <last checkpoint> [arguments]
    local name=$1 task=$2 iterations=$3 last=$4 dir start=${SECONDS} settings=ok
    shift 4
    dir=$(folder "${name}")
    [ -f "${dir}/${last}" ] && { echo "$(date +%H:%M) ${name}: done before"; return 0; }
    [ -e "${dir}" ] && mv "${dir}" "${dir}.stopped-${SLURM_JOB_ID}"
    echo "$(date +%H:%M) ${name}: ${iterations} iterations"
    # not through run(): the process started here must be the one that can be stopped below
    apptainer exec --nv "${SIF}" uv run --frozen isaaclab train --rl_library rsl_rl \
        --task "${task}" --num_envs 4096 --seed "${SEED}" \
        --max_iterations "${iterations}" --run_timestamp "$(basename "${dir}")" \
        physics=newton_mjwarp "${OFF[@]}" "${SPEED}" "$@" > "$(log "${name}")" 2>&1 &
    local training=$!
    while kill -0 "${training}" 2> /dev/null && [ ! -s "${dir}/params/agent.yaml" ]; do
        sleep 2
    done
    sleep "${PIWBC_SETTLE:-10}" # until the settings are written in full
    local allow=(env.actions.joint_pos.fixed_delay_steps env.log_dir agent.load_checkpoint)
    # the reference is the 7000-iteration teacher; seed 1's was resumed after a crash (D-028)
    [ "${name}" = student ] || allow+=(agent.max_iterations "${LEVELS}.ramp_from")
    [ "${name}" = teacher1 ] && allow+=("${HISTORY%=*}" "${FULL[@]%=*}" "${HELD[@]%=*}")
    # without saved settings the training died while starting, which is reported below
    [ ! -s "${dir}/params/agent.yaml" ] || run python "${SNAP}/scripts/compare_params.py" --run "${dir}" \
        --reference "${RUNS}/pi_wbc_g1_${name%[12]}/${FINAL}" \
        --overrides "${OFF[@]}" "${SPEED}" --allow "${allow[@]}" || settings=wrong
    if [ "${settings}" = wrong ]; then
        kill "${training}" 2> /dev/null
        wait "${training}" 2> /dev/null
        mv "${dir}" "${dir}.wrong-${SLURM_JOB_ID}" # never taken for a finished stage
        echo "${name}: the settings are not the final recipe's, stopped"
        return 1
    fi
    if wait "${training}" && [ -f "${dir}/${last}" ]; then
        echo "$(date +%H:%M) ${name}: done, $((SECONDS - start)) s"
    else
        echo "$(date +%H:%M) ${name}: FAILED"
        tail -20 "$(log "${name}")"
        return 1
    fi
}

stage teacher1 PiWbc-G1-Teacher 3000 model_2999.pt || exit 1
LEVEL=$(last_level teacher1)
[ -n "${LEVEL}" ] || { echo "no curriculum level in $(log teacher1)"; exit 1; }
echo "teacher1's last level: ${LEVEL}"

stage teacher2 PiWbc-G1-Teacher 7000 model_9998.pt \
    --checkpoint "$(folder teacher1)/model_2999.pt" "${HISTORY}" "${FULL[@]}" "${HELD[@]}" \
    "${LEVELS}.ramp_from=${LEVEL}" || exit 1
stage student PiWbc-G1-Student 3000 model_2999.pt \
    --checkpoint "$(folder teacher2)/model_9998.pt" "${HISTORY}" "${FULL[@]}" "${HELD[@]}" \
    || exit 1

run pi-wbc-export --task PiWbc-G1-Student --checkpoint "$(folder student)/model_2999.pt" \
    physics=newton_mjwarp "${OFF[@]}" "${SPEED}" "${HISTORY}" \
    > "$(log export)" 2>&1 || { echo "export failed"; tail -20 "$(log export)"; exit 1; }
grep -h '^\[export\]' "$(log export)" | sed 's/.*ONNX/ONNX/' | tail -1
echo "done: $(folder student)"
