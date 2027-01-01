#!/bin/bash
# Everything the named-hand training needs (D-096), and the checks that say whether to start it.
#
# Submit from the repository root; account and partition stay on the command line so they
# never enter the repository. It needs a GPU with 48 GB (A40 or L40S):
#   mkdir -p logs/slurm
#   sbatch -A <account> -p <partition> --export=ALL,PIWBC_COMMIT=$(git rev-parse HEAD) \
#       msi/jobs/hand_cue_prepare.sbatch
#
# Steps, each skipped if its result exists, so a job that was cut off can be submitted again:
#   words     both training datasets again, with the hand in their instructions; videos are links
#   check     GR00T's own loader on 40 episodes of each: the right words in every frame
#   sampler   which frames the trainings will draw: must be those of runs 8 and 9
#   scenes    still scenes from all along the way to the table, and their pictures
#   calls     what a policy would be asked in 200 demonstrations
#   trial     the reader on 64 pictures per set, to fail early if something is wrong
#   reader    the reader (scripts/hand_reader.py) and its rule
#   loop      four robots for 15 seconds with run 8, its server and the reader, as the evaluation
#             runs them; only that it works is checked, and the layouts are development ones
#
# The camera test's pictures are used again; those that are gone from scratch are rendered anew.
# Results: logs/hand_cue/, the datasets in logs/export/*_handcue; pictures on PIWBC_PICTURES
# (default: scratch, the camera test's folder). Log: logs/slurm/piwbc-hand-prepare-<job>.out
#SBATCH --job-name=piwbc-hand-prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -uo pipefail
SIF=${PIWBC_SIF:-$HOME/containers/pi-wbc.sif}
GROOT=third_party/Isaac-GR00T-n1d6
OUT=logs/hand_cue
GATE=logs/hand_gate/scenes
PIC=${PIWBC_PICTURES:-/scratch.global/${USER}/pi-wbc-hand-gate}
DEMOS=logs/export/pi_wbc_g1_pick_place_train_v1_50fps
CLIPS=logs/export/pi_wbc_g1_corrections_v1_50fps
RECORDINGS=logs/dataset/train-v1
cd "${SLURM_SUBMIT_DIR}" || exit 1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
[ -x "${GROOT}/.venv/bin/python" ] || { echo "no GR00T environment at ${GROOT}/.venv"; exit 1; }
for f in "${DEMOS}/meta/relative_stats.json" "${CLIPS}/meta/relative_stats.json" \
    "${GATE}/train.json.gz" "${GATE}/pairs.json.gz" "${GATE}/natural.json.gz"; do
    [ -s "$f" ] || { echo "missing: $f"; exit 1; }
done
[ -d "${RECORDINGS}" ] || { echo "missing: ${RECORDINGS}"; exit 1; }
model() { # the checkpoint of one run: where it was trained, or the copy that is kept
    local r=$1 d
    for d in "logs/groot/$r/$r/checkpoint-20000" "${HOME}/pi-wbc-keep/groot/$r/$r/checkpoint-20000"; do
        [ -s "$d/config.json" ] && { echo "$d"; return; }
    done
}
RUN8=$(model run8-v1-50fps-absarm-corrections-seed42)
RUN9=$(model run9-v1-50fps-absarm-corrections-seed43)
[ -n "${RUN8}" ] && [ -n "${RUN9}" ] || { echo "run 8 or run 9 was not found"; exit 1; }

COMMIT=${PIWBC_COMMIT:-$(git rev-parse HEAD)}
SNAP=logs/snapshots/${SLURM_JOB_ID}
git worktree add --detach --quiet "${SNAP}" "${COMMIT}" || exit 1
trap 'git worktree remove --force "${SNAP}"' EXIT
export PYTHONPATH="${PWD}/${SNAP}/src${PYTHONPATH:+:${PYTHONPATH}}"
echo "commit ${COMMIT:0:7}, run from a copy at ${SNAP}; GR00T $(git -C "${GROOT}" rev-parse --short HEAD)"
echo "node $(hostname -s), GPU $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
echo "models ${RUN8} and ${RUN9}"
mkdir -p "${OUT}/scenes" "${PIC}" || exit 1
# Folders on scratch, also behind links, which the container does not see by itself. Only those: a
# folder at home that is bound once more is a mount of its own, and no hard link leaves a mount.
BIND=${PIC}
HOME_IS=$(readlink -f "${HOME}")
for d in "${RUN8}" "${RUN9}" "${DEMOS}" "${CLIPS}" "${RECORDINGS}"; do
    d=$(readlink -f "$d")
    [[ "$d" = "${HOME_IS}"/* ]] || BIND+=",$d"
done
echo "bound into the container: ${BIND}"
export APPTAINER_BIND="${BIND}${APPTAINER_BIND:+,${APPTAINER_BIND}}"
apptainer exec "${SIF}" sh -c 'for f; do [ -e "$f" ] || { echo "the container does not see $f"; exit 1; }; done' \
    sh "${RUN8}/config.json" "${RUN9}/config.json" "${DEMOS}/meta" "${CLIPS}/meta" "${RECORDINGS}" \
    "${PIC}" || exit 1

ours() { apptainer exec --nv "${SIF}" .venv/bin/python "${SNAP}/scripts/$1" "${@:2}"; }
groot() { apptainer exec --nv "${SIF}" "${GROOT}/.venv/bin/python" "${SNAP}/scripts/$1" "${@:2}"; }
step() { # name, the file it must write, what to show of its log, then the command
    local name=$1 made=$2 show=$3 log="${OUT}/$1.log"
    echo "== ${name}; $(date '+%T')"
    if [ -s "${made}" ]; then
        echo "kept from an earlier job"
    elif ! "${@:4}" > "${log}" 2>&1 || [ ! -s "${made}" ]; then
        echo "FAILED: the last lines of ${log}"
        tail -30 "${log}"
        exit 1
    fi
    [ -s "${log}" ] && grep -hE "${show}" "${log}" | tail -20
}
aside() { # a dataset left unfinished by a job that was cut off is moved aside, not deleted
    [ -e "$1" ] && [ ! -s "$1/meta/pi_wbc.json" ] && mv "$1" "$1-unfinished-${SLURM_JOB_ID}"
    return 0
}

aside "${DEMOS}_handcue"
aside "${CLIPS}_handcue"
step words-demos "${DEMOS}_handcue/meta/pi_wbc.json" '^\[cue\]' \
    ours hand_cue_dataset.py --dataset "${DEMOS}" --recordings "${RECORDINGS}" --out "${DEMOS}_handcue"
step words-clips "${CLIPS}_handcue/meta/pi_wbc.json" '^\[cue\]' \
    ours hand_cue_dataset.py --dataset "${CLIPS}" --out "${CLIPS}_handcue"
step check-demos "${OUT}/check-demos.json" '^\[groot\] [0-9]+ episodes passed' \
    groot check_groot_dataset.py --dataset "${DEMOS}_handcue" --episodes 40 --out "${OUT}/check-demos.json"
step check-clips "${OUT}/check-clips.json" '^\[groot\] [0-9]+ episodes passed' \
    groot check_groot_dataset.py --dataset "${CLIPS}_handcue" --episodes 40 --out "${OUT}/check-clips.json"
step sampler "${OUT}/sampler.json" '^\[sampler\]' \
    groot groot_sampler_trace.py --dataset "${DEMOS}_handcue" "${CLIPS}_handcue" --seeds 42 43 \
    --out "${OUT}/sampler.json"
apptainer exec "${SIF}" .venv/bin/python -c 'import json, sys
new, old = (json.load(open(p))["runs"] for p in sys.argv[1:])
sys.exit(None if new == old else "STOP: the trainings would not draw the frames of runs 8 and 9")' \
    "${OUT}/sampler.json" "${SNAP}/results/walk_fix/corrections-sampler.json" || exit 1

step scenes "${OUT}/scenes/walk.json.gz" '^\[reader\]' ours hand_reader.py scenes --out "${OUT}/scenes"
for set in walk train pairs natural; do
    from=${GATE}
    [ "${set}" = walk ] && from=${OUT}/scenes
    step "pictures-${set}" "${PIC}/${set}.json" '^\[pictures\]' \
        ours render_hand_scenes.py --viz none --scenes "${from}/${set}.json.gz" --out "${PIC}/${set}.zip"
done
step calls "${OUT}/calls.json.gz" '^\[reader\]' \
    ours hand_reader.py calls --dataset "${DEMOS}" --recordings "${RECORDINGS}" \
    --pictures "${PIC}/calls.zip" --out "${OUT}/calls.json.gz"
[ -s "${PIC}/calls.zip" ] || { echo "the calls' pictures are gone: delete ${OUT}/calls.json.gz"; exit 1; }
reader() { # its output, then other options
    groot hand_reader.py train --model "${RUN8}" --same-encoder "${RUN9}" \
        --scenes "${GATE}" "${OUT}/scenes" --pictures "${PIC}" --calls "${OUT}/calls.json.gz" \
        --out "$1" "${@:2}"
}
step trial "${OUT}/trial.json" '^\[reader\] asked as' \
    reader "${OUT}/trial.pt" --limit 64 --finder-steps 20 --reader-steps 20 --ranger-layouts 200 --seeds 0
step reader "${OUT}/reader.json" '^(\[reader\]|HAND READER)' reader "${OUT}/reader.pt"
grep -q '"ready": true' "${OUT}/reader.json" || { echo "STOP: the reader is not ready; no training"; exit 1; }
loop() {
    # the evaluation waits for ever for a server that has died, so it gets half an hour
    PIWBC_HAND_READER="${OUT}/reader.pt" PIWBC_CODE="${SNAP}" \
        timeout 30m bash "${SNAP}/msi/jobs/groot_closed_loop.sbatch" \
        "${RUN8}" --fps 50 --execute 15 --num-envs 4 --seeds 50100-50103 --low-level ours --max-s 15 \
        --hand-cue read --policy-seed 1 --out "${OUT}/loop.json"
}
step loop "${OUT}/loop.json" '^\[vla\]' loop
grep -q '"read": "' "${OUT}/loop.json" || { echo "STOP: no robot was told a hand in the trial loop"; exit 1; }
echo "NAMED HAND: ready to train; $(date '+%T')"
