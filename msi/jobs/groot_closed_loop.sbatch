#!/bin/bash
# Closed-loop evaluation of a GR00T N1.6 checkpoint in the pick-place task (stage 4): GR00T's
# policy server (GR00T's own environment, as in groot_finetune.sbatch; started through
# scripts/groot_server.py, which adds a `seed` endpoint) and scripts/vla_eval.py (the project's
# environment, which needs the `vla` dependency group: `uv sync --frozen`) run side by side on
# one GPU, both in the cluster image. Episodes are judged by the shared judge (D-052). The
# first argument is a checkpoint-<step> folder; the rest go to vla_eval.py.
#
#   mkdir -p logs/slurm
#   sbatch -A <account> -p <gpu partition> --gres=gpu:1 msi/jobs/groot_closed_loop.sbatch \
#       logs/groot/<run>/<run>/checkpoint-<step> --fps 50 --execute 15 --num-envs 32 \
#       --seeds 40000-40255 --out logs/vla/<name>.json
#
# Stage 5 (D-066) runs every layout once per sampling seed and keeps every control step's state:
#   PIWBC_POLICY_SEEDS="1 2"         one evaluation per seed; --out <name>.json becomes
#                                    <name>-p1.json and <name>-p2.json, and each pass saves its
#                                    per-step state (vla_eval.py --dump, no pictures) in
#                                    <name>-p<seed>-dump
#   PIWBC_DUMP_ROOT=<folder>         where those dump folders go (default: beside --out); they
#                                    are a few hundred MB per pass, so scratch storage is meant
#   PIWBC_STANCE_RECORDINGS=<folder> the expert's recordings of the same layouts: each pass's
#                                    stance table (scripts/vla_stance.py) is written beside its
#                                    result as <name>-p<seed>-stance.json
# A pass whose result file exists already is skipped, so a job can be submitted again.
#
# Job log: logs/slurm/piwbc-closed-loop-<job>.out
#SBATCH --job-name=piwbc-closed-loop
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -uo pipefail
MODEL=${1:?usage: groot_closed_loop.sbatch <checkpoint folder> [vla_eval.py arguments]}
shift
SIF=${PIWBC_SIF:-$HOME/containers/pi-wbc.sif}
GROOT=third_party/Isaac-GR00T-n1d6
PORT=$((20000 + SLURM_JOB_ID % 10000))
CODE=${PIWBC_CODE:-.}  # another checkout of this repository whose scripts to run
cd "${SLURM_SUBMIT_DIR}" || exit 1
export HF_HUB_OFFLINE=1
[ -d "${MODEL}" ] || { echo "no checkpoint at ${MODEL}"; exit 1; }
echo "code $(git rev-parse --short HEAD); GR00T $(git -C "${GROOT}" rev-parse --short HEAD);" \
    "model ${MODEL}; node $(hostname -s); $(date '+%F %T')"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
apptainer exec --nv "${SIF}" "${GROOT}/.venv/bin/python" "${CODE}/scripts/groot_server.py" \
    --model-path "${MODEL}" --embodiment-tag UNITREE_G1 --host 127.0.0.1 --port "${PORT}" &
SERVER=$!
trap 'kill ${SERVER} 2>/dev/null' EXIT
for _ in $(seq 120); do  # up once its port answers (loading the model takes about a minute)
    (exec 3<>"/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null && break
    kill -0 "${SERVER}" 2>/dev/null || { echo "the GR00T server exited"; exit 1; }
    sleep 5
done
evaluate() {
    apptainer exec --nv "${SIF}" .venv/bin/python "${CODE}/scripts/vla_eval.py" --policy groot \
        --host 127.0.0.1 --port "${PORT}" --viz none "$@"
}
if [ -z "${PIWBC_POLICY_SEEDS:-}" ]; then
    evaluate "$@"
    exit $?
fi
ARGS=("$@")
OUT_AT=-1
for i in "${!ARGS[@]}"; do
    [ "${ARGS[$i]}" = "--out" ] && OUT_AT=$((i + 1))
done
if [ "${OUT_AT}" -lt 1 ] || [ "${OUT_AT}" -ge "${#ARGS[@]}" ]; then
    echo "with PIWBC_POLICY_SEEDS, vla_eval.py's --out <file> must be given"
    exit 1
fi
OUT=${ARGS[$OUT_AT]}
STATUS=0
for P in ${PIWBC_POLICY_SEEDS}; do
    NAME=$(basename "${OUT%.json}")-p${P}
    RESULT=$(dirname "${OUT}")/${NAME}.json
    DUMP=${PIWBC_DUMP_ROOT:-$(dirname "${OUT}")}/${NAME}-dump
    if [ -e "${RESULT}" ]; then
        echo "${RESULT} exists already: pass ${P} skipped"
        continue
    fi
    ARGS[$OUT_AT]=${RESULT}
    echo "pass with sampling seed ${P}: ${RESULT}; per-step state in ${DUMP}; $(date '+%F %T')"
    evaluate "${ARGS[@]}" --policy-seed "${P}" --dump "${DUMP}" --dump-images 0 || { STATUS=1; continue; }
    if [ -n "${PIWBC_STANCE_RECORDINGS:-}" ]; then
        apptainer exec "${SIF}" .venv/bin/python "${CODE}/scripts/vla_stance.py" --result "${RESULT}" \
            --dump "${DUMP}" --recordings "${PIWBC_STANCE_RECORDINGS}" \
            --out "$(dirname "${OUT}")/${NAME}-stance.json" || STATUS=1
    fi
done
exit ${STATUS}
