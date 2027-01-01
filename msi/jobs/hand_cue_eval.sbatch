#!/bin/bash
# Runs 10 and 11, trained with the hand in their instructions (D-096): do they use the hand they are
# told, and if so, is more solved on the validation layouts when it is read from the picture?
#
# Submit from the repository root; account and partition stay on the command line so they
# never enter the repository. The comparison with runs 8 and 9 asks for the A40 those ran on:
#   mkdir -p logs/slurm
#   sbatch -A <account> -p <partition> --gres=gpu:a40:1 \
#       --export=ALL,PIWBC_COMMIT=$(git rev-parse HEAD) msi/jobs/hand_cue_eval.sbatch
#
# Steps, each skipped if its result exists, so a job that was cut off can be submitted again:
#   still     both models asked with both hands on the camera test's still pictures; shown, no rule
#   steer     128 development layouts, each with both hands and the same sampling seed; the rule of
#             scripts/hand_steer.py. If the words do not steer, the job ends here
#   val       256 validation layouts, two passes per model, the hand read from the picture, and
#             the comparison with runs 8 and 9 (scripts/hand_cue_compare.py)
#
# Results: logs/hand_cue/{steer,val}/, steer.json, validation.json; every step's state goes to
# PIWBC_DUMP_ROOT (default ~/pi-wbc-keep/vla-dumps). Log: logs/slurm/piwbc-hand-eval-<job>.out
#SBATCH --job-name=piwbc-hand-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=09:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -uo pipefail
SIF=${PIWBC_SIF:-$HOME/containers/pi-wbc.sif}
GROOT=third_party/Isaac-GR00T-n1d6
OUT=logs/hand_cue
PIC=${PIWBC_PICTURES:-/scratch.global/${USER}/pi-wbc-hand-gate}
DUMPS=${PIWBC_DUMP_ROOT:-$HOME/pi-wbc-keep/vla-dumps}
JOB=${SLURM_JOB_ID}
cd "${SLURM_SUBMIT_DIR}" || exit 1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
model() { # the checkpoint of run10 or run11: where it was trained, or the copy that is kept
    local name=$1-v1-50fps-absarm-corrections-handcue-seed$([ "$1" = run10 ] && echo 42 || echo 43) d
    for d in "logs/groot/${name}/${name}" "${HOME}/pi-wbc-keep/groot/${name}/${name}"; do
        [ -s "$d/checkpoint-20000/config.json" ] && { echo "$d/checkpoint-20000"; return; }
    done
}
for m in run10 run11; do
    [ -n "$(model ${m})" ] || { echo "no checkpoint 20000 of ${m}"; exit 1; }
done
grep -qs '"ready": true' "${OUT}/reader.json" || { echo "no reader that is ready in ${OUT}"; exit 1; }

COMMIT=${PIWBC_COMMIT:-$(git rev-parse HEAD)}
SNAP=logs/snapshots/${JOB}
git worktree add --detach --quiet "${SNAP}" "${COMMIT}" || exit 1
trap 'git worktree remove --force "${SNAP}"' EXIT
export PYTHONPATH="${PWD}/${SNAP}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PIWBC_CODE=${SNAP} PIWBC_HAND_READER=${OUT}/reader.pt
echo "commit ${COMMIT:0:7}, run from a copy at ${SNAP}"
mkdir -p "${OUT}/steer" "${OUT}/val" "${DUMPS}/hand-steer" "${DUMPS}/hand-val" || exit 1
BIND="$(readlink -f "$(model run10)"),$(readlink -f "$(model run11)")"
[ -d "${PIC}" ] && BIND+=",${PIC}"
export APPTAINER_BIND="${BIND}${APPTAINER_BIND:+,${APPTAINER_BIND}}"
ours() { apptainer exec "${SIF}" .venv/bin/python "${SNAP}/scripts/$1" "${@:2}"; }

STILL=(--prompt)
for m in run10 run11; do
    f=${OUT}/still-${m}.json.gz
    if [ ! -s "$f" ] && [ -s "${PIC}/natural.zip" ]; then
        echo "== still pictures, ${m}; $(date '+%T')"
        apptainer exec --nv "${SIF}" "${GROOT}/.venv/bin/python" "${SNAP}/scripts/hand_prompt.py" \
            --model "$(model "${m}")" --name "${m}" --scenes logs/hand_gate/scenes --pictures "${PIC}" \
            --out "$f" > "${OUT}/still-${m}.log" 2>&1 || tail -5 "${OUT}/still-${m}.log"
    fi
    [ -s "$f" ] && STILL+=("$f")
done

N=0
passes() { # folder, model, how the hand is named, sampling seeds, layouts
    N=$((N + 1))
    echo "== $1, $2, hand: $3; $(date '+%T')"
    # its own port for every server: the last one may still hold the old
    SLURM_JOB_ID=$((JOB + N)) PIWBC_POLICY_SEEDS=$4 PIWBC_DUMP_ROOT=${DUMPS}/hand-$1 \
        bash "${SNAP}/msi/jobs/groot_closed_loop.sbatch" "$(model "$2")" --fps 50 --execute 15 \
        --num-envs 32 --seeds "$5" --low-level ours --hand-cue "$3" --out "${OUT}/$1/$2-$3.json" \
        || { echo "FAILED: $1, $2, $3"; exit 1; }
}
if [ ! -s "${OUT}/steer.json" ]; then
    for m in run10 run11; do
        for h in left right; do passes steer "$m" "$h" 1 50500-50627; done
    done
    ours hand_steer.py --folder "${OUT}/steer" --dumps "${DUMPS}/hand-steer" --models run10 run11 \
        "${STILL[@]}" --out "${OUT}/steer.json" || exit 1
fi
if ! grep -qE '^  "steers": true' "${OUT}/steer.json"; then  # the outermost one: two spaces
    echo "STOP: the named hand does not steer, so there is no validation; $(date '+%T')"
    exit 0
fi
for m in run10 run11; do passes val "$m" read "1 2" 40000-40255; done
ours hand_cue_compare.py --stage validation --old "${SNAP}/results/walk_fix/validation" \
    --new "${OUT}/val" --out "${OUT}/validation.json" || exit 1
echo "done; $(date '+%T')"
