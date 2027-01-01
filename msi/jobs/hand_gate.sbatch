#!/bin/bash
# The camera test (D-094): can the head camera show GR00T which hand to use, and does a GR00T that
# was never told about hands already follow "with your left hand"? No training of GR00T.
#
# Submit from the repository root; account and partition stay on the command line so they
# never enter the repository. It needs a GPU with 48 GB (A40 or L40S):
#   mkdir -p logs/slurm
#   sbatch -A <account> -p <partition> --export=ALL,PIWBC_COMMIT=$(git rev-parse HEAD) \
#       msi/jobs/hand_gate.sbatch
#
# Steps, each skipped if its result exists, so a job that was cut off can be submitted again:
#   scenes    three sets of still scenes, from layouts no one has used (scripts/hand_gate.py)
#   trial     64 of them rendered and read, to fail in the first minutes if something is wrong
#   pictures  the head camera's pictures, one zip per set
#   probe     the small classifier on run 8's own picture features
#   prompt    runs 8 and 9 asked with "left hand" and "right hand" on the same pictures
#   verdict   the rule of D-094
#
# Results: logs/hand_gate/*.json(.gz) and sheet.png; the pictures (some GB) go to
# PIWBC_PICTURES (default: scratch). Log: logs/slurm/piwbc-hand-gate-<job>.out
#SBATCH --job-name=piwbc-hand-gate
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
OUT=logs/hand_gate
PIC=${PIWBC_PICTURES:-/scratch.global/${USER}/pi-wbc-hand-gate}
cd "${SLURM_SUBMIT_DIR}" || exit 1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
[ -x "${GROOT}/.venv/bin/python" ] || { echo "no GR00T environment at ${GROOT}/.venv"; exit 1; }
[ -e "${OUT}/verdict.json" ] && { echo "the camera test has its verdict: it is run once"; exit 1; }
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
mkdir -p "${OUT}" "${PIC}" || exit 1
# logs/groot can be a link to scratch storage, which the container does not see by itself
BIND=(-B "${PIC}" -B "$(readlink -f "${RUN8}")" -B "$(readlink -f "${RUN9}")")
apptainer exec "${BIND[@]}" "${SIF}" \
    sh -c '[ -s "$1/config.json" ] && [ -s "$2/config.json" ]' sh "${RUN8}" "${RUN9}" \
    || { echo "the container does not see run 8 or run 9"; exit 1; }

ours() { apptainer exec --nv "${SIF}" .venv/bin/python "${SNAP}/scripts/$1" "${@:2}"; }
groot() {
    apptainer exec --nv "${BIND[@]}" "${SIF}" \
        "${GROOT}/.venv/bin/python" "${SNAP}/scripts/$1" "${@:2}"
}
draw() { # a set of scenes, then the renderer's other options
    apptainer exec --nv -B "${PIC}" "${SIF}" .venv/bin/python "${SNAP}/scripts/render_hand_scenes.py" \
        --scenes "${OUT}/scenes/$1.json.gz" --viz none "${@:2}"
}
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

step scenes "${OUT}/scenes/natural.json.gz" '^\[scenes\]' \
    ours hand_gate.py scenes --out "${OUT}/scenes"
T=${PIC}/trial
for set in train pairs natural; do
    step "trial-${set}" "${T}/${set}.json" '^\[pictures\]' \
        draw "${set}" --limit 64 --out "${T}/${set}.zip"
done
step trial-probe "${OUT}/trial-probe.json.gz" '^\[probe\] .*pictures of' \
    groot hand_probe.py --model "${RUN8}" --scenes "${OUT}/scenes" --pictures "${T}" \
    --limit 64 --finder-steps 20 --reader-steps 20 --seeds 0 --out "${OUT}/trial-probe.json.gz"
step trial-prompt "${OUT}/trial-prompt.json.gz" '^\[prompt\]' \
    groot hand_prompt.py --model "${RUN8}" --name trial --scenes "${OUT}/scenes" \
    --pictures "${T}" --count 16 --noise 2 --out "${OUT}/trial-prompt.json.gz"
for set in train pairs natural; do
    step "pictures-${set}" "${PIC}/${set}.json" '^\[pictures\]' \
        draw "${set}" --sheet "${OUT}/sheet-${set}.png" --out "${PIC}/${set}.zip"
    cp "${PIC}/${set}.json" "${OUT}/pictures-${set}.json"
done
step probe "${OUT}/probe.json.gz" '^\[probe\]' \
    groot hand_probe.py --model "${RUN8}" --scenes "${OUT}/scenes" --pictures "${PIC}" \
    --out "${OUT}/probe.json.gz"
step prompt-run8 "${OUT}/prompt-run8.json.gz" '^\[prompt\]' \
    groot hand_prompt.py --model "${RUN8}" --name run8 --scenes "${OUT}/scenes" \
    --pictures "${PIC}" --out "${OUT}/prompt-run8.json.gz"
step prompt-run9 "${OUT}/prompt-run9.json.gz" '^\[prompt\]' \
    groot hand_prompt.py --model "${RUN9}" --name run9 --scenes "${OUT}/scenes" \
    --pictures "${PIC}" --out "${OUT}/prompt-run9.json.gz"
step verdict "${OUT}/verdict.json" '.' \
    ours hand_gate.py verdict --scenes "${OUT}/scenes" --probe "${OUT}/probe.json.gz" \
    --prompt "${OUT}/prompt-run8.json.gz" "${OUT}/prompt-run9.json.gz" --out "${OUT}/verdict.json"
echo "done; $(date '+%T')"
