#!/bin/bash
# W7 (11.12.2026): lädt ego_moflow auf den Cluster, prüft Code, Daten, Ausgangs-Student und Tests dort und reicht die
# W7-Läufe ein: Feinabstimmung im geschlossenen Kreis (CAT-K) mit der Mitte der 20 Kandidaten als Verlustziel
# (``--loss-target mean``), Ankergewicht 1,0, je Lauf ein eigenes k. Festlegung: docs/W7_Vorabfestlegung_2026-12-11.md.
# Abgeleitet von submit_finetune.sh (W6b, unverändert).
#
#   CHECK_ONLY=1 bash ego_moflow/server/submit_w7.sh               # nur hochladen und prüfen, nichts einreichen
#   bash ego_moflow/server/submit_w7.sh                            # w7_h1_seed42 (k = 15) und w7_h1_k10_seed42 (k = 10)
#   RESUME=1 bash ego_moflow/server/submit_w7.sh                   # nach Zeitlimit/Abbruch: Unfertiges fortsetzen
#
# Einstellbar über Umgebungsvariablen:
#   RUN_LABEL     Ordner unter outputs/ego_moflow/ (Standard ego_moflow_w7_20261211)
#   RUNS          Läufe als name:k (Standard "w7_h1:15 w7_h1_k10:10"); Laufordner <name>_seed<SEED>
#   START_LABEL   Reihe des Ausgangs-Students (Standard ego_moflow_20261205), nur gelesen
#   ANCHOR_WEIGHT 1.0   LOSS_TARGET mean   SEED 42   EPOCHS 16   EXTRA_ARGS (für alle Jobs)
#   DEVICE cuda   GPU_GRES (leer = wie im Job: gpu:1,gpu_mem:12G,ccc:75)   TIME (leer = wie im Job: 8 h)
#   RESUME 0      1 = vorhandene Läufe fortsetzen statt abbrechen (Fertiges wird nicht neu eingereicht)
# Die SSH-Verbindung fragt einmal nach dem Passwort.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow}"
REMOTE_PYTHON="${MOFLOW_REMOTE_PYTHON:-/work/benutzer/moflow-env/bin/python}"
RUN_LABEL="${RUN_LABEL:-ego_moflow_w7_20261211}"
START_LABEL="${START_LABEL:-ego_moflow_20261205}"
RUNS="${RUNS:-w7_h1:15 w7_h1_k10:10}"
ANCHOR_WEIGHT="${ANCHOR_WEIGHT:-1.0}"
LOSS_TARGET="${LOSS_TARGET:-mean}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-16}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
DEVICE="${DEVICE:-cuda}"
GPU_GRES="${GPU_GRES:-}"
TIME="${TIME:-}"
CHECK_ONLY="${CHECK_ONLY:-0}"
RESUME="${RESUME:-0}"
CONTROL_SOCKET="/tmp/ego-moflow-w7-${USER}-$$"
LOCAL_PYTHON="${PROJECT_DIR}/.venv/bin/python"
[[ -x "${LOCAL_PYTHON}" ]] || LOCAL_PYTHON="python3"

for label in "${RUN_LABEL}" "${START_LABEL}"; do
  [[ "${label}" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "RUN_LABEL/START_LABEL nur aus Buchstaben, Ziffern, _ . -" >&2; exit 2; }
done
[[ "${RUN_LABEL}" != "${START_LABEL}" ]] || { echo "RUN_LABEL muss sich von START_LABEL unterscheiden" >&2; exit 2; }
for value in "${SEED}" "${EPOCHS}"; do
  [[ "${value}" =~ ^[0-9]+$ ]] || { echo "Keine ganze Zahl: ${value}" >&2; exit 2; }
done
for run in ${RUNS}; do
  [[ "${run}" =~ ^[a-z0-9_]+:[0-9]+$ ]] || { echo "RUNS als name:k, zum Beispiel w7_h1:15" >&2; exit 2; }
  (( ${run##*:} >= 1 && ${run##*:} <= 20 )) || { echo "k zwischen 1 und 20: ${run}" >&2; exit 2; }
done
[[ "${ANCHOR_WEIGHT}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "ANCHOR_WEIGHT keine Zahl" >&2; exit 2; }
[[ "${LOSS_TARGET}" == "mean" || "${LOSS_TARGET}" == "winner" ]] || { echo "LOSS_TARGET mean oder winner" >&2; exit 2; }
[[ "${EXTRA_ARGS}" != *","* && "${EXTRA_ARGS}" != *"'"* ]] || { echo "EXTRA_ARGS ohne Komma und Hochkomma" >&2; exit 2; }

run_name() { echo "${1%%:*}"; }
run_k() { echo "${1##*:}"; }
run_dir() { echo "outputs/ego_moflow/${RUN_LABEL}/$(run_name "$1")_seed${SEED}"; }
job_name() { echo "egomf-$(run_name "$1")-${RUN_LABEL}-s${SEED}"; }

START_DIR="outputs/ego_moflow/${START_LABEL}/student_seed${SEED}/checkpoints"
START="${START_DIR}/last.pt"

cd "${PROJECT_DIR}"
echo "Lokale Prüfung: eingefrorener Code unverändert, Tests, Schalter, Ausgangs-Student ..."
if git rev-parse --git-dir >/dev/null 2>&1; then
  git diff --quiet HEAD -- agent_based_pedestrians moflow_official moflow_objectives/__init__.py \
    || { echo "agent_based_pedestrians, moflow_official oder moflow_objectives/__init__.py weichen vom Commit ab; erst klären." >&2; exit 1; }
fi
for name in last.pt score_last.pt; do
  [[ -f "${START_DIR}/${name}" ]] || { echo "Lokal fehlt ${START_DIR}/${name}" >&2; exit 1; }
done
"${LOCAL_PYTHON}" -m pytest -q -p no:cacheprovider -p no:warnings ego_moflow/tests
for run in ${RUNS}; do
  "${LOCAL_PYTHON}" - "${EXTRA_ARGS}" "${ANCHOR_WEIGHT}" "${LOSS_TARGET}" "$(run_k "${run}")" <<'PY'
import shlex, sys
from ego_moflow.finetune import FinetuneConfig, parse_args
extra, weight, target, k = sys.argv[1:]
args = parse_args(["--run-dir", "x", "--start", "s", "--anchor-weight", weight, "--loss-target", target,
                   "--k-rollout", k, *shlex.split(extra)])
FinetuneConfig(**{name: getattr(args, name) for name in FinetuneConfig.__dataclass_fields__ if hasattr(args, name)})
PY
done
MOFLOW_FILES="$("${LOCAL_PYTHON}" -m ego_moflow.training --moflow-files | tr '\n' ' ')"
LOCAL_SUMS="$(cd moflow_official && shasum -a 256 ${MOFLOW_FILES} | awk '{print $1 "  " $2}')"
LOCAL_INIT_SUM="$(shasum -a 256 moflow_objectives/__init__.py | awk '{print $1}')"
LOCAL_START_SUMS="$(cd "${START_DIR}" && shasum -a 256 last.pt score_last.pt | awk '{print $1 "  " $2}')"

close_connection() {
  ssh -S "${CONTROL_SOCKET}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true
  rm -f "${CONTROL_SOCKET}"
}
trap close_connection EXIT

echo "SSH-Verbindung zu ${REMOTE_HOST} öffnen ..."
echo "Hinweis: Bei der Passworteingabe werden keine Zeichen angezeigt."
ssh -M -S "${CONTROL_SOCKET}" -o ControlPersist=600 -fnNT "${REMOTE_HOST}"
remote() { ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" "$@"; }

echo "Cluster prüfen: Projektordner, Umgebung, Slurm, Daten ..."
remote "test -d '${REMOTE_DIR}' && test -x '${REMOTE_PYTHON}' && command -v sbatch >/dev/null && \
  test -f '${REMOTE_DIR}/data/interim/moflow_bi2009/original/bi2009/bi2009_train.pkl' && \
  test -f '${REMOTE_DIR}/data/interim/moflow_bi2009/original/bi2009/bi2009_val.pkl' && \
  test -f '${REMOTE_DIR}/moflow_objectives/__init__.py'"

echo "Ausgangs-Student vergleichen (lokal gegen Server, ${START_DIR}) ..."
REMOTE_START_SUMS="$(remote "cd '${REMOTE_DIR}/${START_DIR}' && sha256sum last.pt score_last.pt" | awk '{print $1 "  " $2}')" \
  || { echo "Auf dem Server fehlt der Ausgangs-Student in ${START_DIR}." >&2; exit 1; }
if [[ "${LOCAL_START_SUMS}" != "${REMOTE_START_SUMS}" ]]; then
  echo "Der Ausgangs-Student weicht ab (links lokal, rechts Server); nichts eingereicht:" >&2
  diff <(echo "${LOCAL_START_SUMS}") <(echo "${REMOTE_START_SUMS}") >&2 || true
  exit 1
fi
echo "  gleich."

RUNTIME="${REMOTE_DIR}/ego_moflow_runtime/${START_LABEL}/moflow_official"
JOBS_FILE="${REMOTE_DIR}/ego_moflow_runtime/${RUN_LABEL}/jobs.txt"
if remote "test -e '${JOBS_FILE}'" && [[ "${RESUME}" != "1" ]]; then
  echo "Aus der Reihe ${RUN_LABEL} wurden schon Jobs eingereicht; RESUME=1 setzt fort, sonst anderen RUN_LABEL wählen." >&2
  exit 1
fi
echo "Prüfsummen von moflow_official vergleichen (lokal gegen die Kopie der Ausgangsreihe, nur lesen) ..."
REMOTE_SUMS="$(remote "cd '${RUNTIME}' && sha256sum ${MOFLOW_FILES}" | awk '{print $1 "  " $2}')" \
  || { echo "Die Kopie ${RUNTIME} fehlt oder ist unvollständig." >&2; exit 1; }
if [[ "${LOCAL_SUMS}" != "${REMOTE_SUMS}" ]]; then
  echo "moflow_official weicht ab (links lokal, rechts ${RUNTIME}); nichts eingereicht:" >&2
  diff <(echo "${LOCAL_SUMS}") <(echo "${REMOTE_SUMS}") >&2 || true
  exit 1
fi
REMOTE_INIT_SUM="$(remote "sha256sum '${REMOTE_DIR}/moflow_objectives/__init__.py'" | awk '{print $1}')"
[[ "${LOCAL_INIT_SUM}" == "${REMOTE_INIT_SUM}" ]] \
  || { echo "moflow_objectives/__init__.py weicht auf dem Server ab; nichts eingereicht." >&2; exit 1; }
echo "  gleich."

QUEUED="$(remote "squeue -u \$USER -h -o '%j'")"
for run in ${RUNS}; do
  if grep -Eqx "[[:space:]]*$(job_name "${run}")[[:space:]]*" <<<"${QUEUED}"; then
    echo "Job $(job_name "${run}") wartet oder läuft schon (squeue); nichts eingereicht." >&2
    exit 1
  fi
done

echo "Eingefrorene Pakete auf dem Server mit dem lokalen Stand vergleichen ..."
remote "mkdir -p '${REMOTE_DIR}/ego_moflow' '${REMOTE_DIR}/agent_flow' '${REMOTE_DIR}/agent_based_pedestrians' '${REMOTE_DIR}/logs'"
for package in agent_based_pedestrians agent_flow; do
  CHANGED="$(rsync -azn --checksum --itemize-changes --exclude '__pycache__/' --exclude '*.pyc' \
    -e "ssh -S ${CONTROL_SOCKET}" "./${package}/" "${REMOTE_HOST}:${REMOTE_DIR}/${package}/" | grep -v '/$' || true)"
  if [[ -n "${CHANGED}" ]]; then
    echo "  ${package}: diese Dateien weichen ab und werden mit dem lokalen (eingefrorenen) Stand überschrieben:"
    echo "${CHANGED}" | sed 's/^/    /'
  else
    echo "  ${package}: gleich."
  fi
done

echo "Hochladen: ego_moflow, agent_flow, agent_based_pedestrians ..."
for package in ego_moflow agent_flow agent_based_pedestrians; do
  rsync -az --checksum --exclude '__pycache__/' --exclude '*.pyc' -e "ssh -S ${CONTROL_SOCKET}" \
    "./${package}/" "${REMOTE_HOST}:${REMOTE_DIR}/${package}/"
done

echo "Auf dem Cluster prüfen: Pakete, Tests, Jobdatei ..."
remote "cd '${REMOTE_DIR}' && export MOFLOW_OFFICIAL_DIR='${RUNTIME}' && \
  bash -n ego_moflow/server/finetune.job && \
  '${REMOTE_PYTHON}' -c 'import moflow_objectives, torch; from models.flow_matching import FlowMatcher; \
print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available())' && \
  { if '${REMOTE_PYTHON}' -c 'import pytest' 2>/dev/null; then \
      '${REMOTE_PYTHON}' -m pytest -q -p no:cacheprovider -p no:warnings ego_moflow/tests; \
    else echo 'pytest fehlt auf dem Server: Tests übersprungen'; fi; } && \
  '${REMOTE_PYTHON}' -m ego_moflow.finetune --help >/dev/null && echo 'Server bereit.'"

if [[ "${CHECK_ONLY}" == "1" ]]; then
  echo "CHECK_ONLY=1: nichts eingereicht."
  exit 0
fi

EXTRA_SBATCH=""
[[ -n "${GPU_GRES}" ]] && EXTRA_SBATCH="${EXTRA_SBATCH} --gres=${GPU_GRES}"
[[ -n "${TIME}" ]] && EXTRA_SBATCH="${EXTRA_SBATCH} --time=${TIME}"
remote "mkdir -p '$(dirname "${JOBS_FILE}")' && echo 'moflow_official: ${RUNTIME}' > '$(dirname "${JOBS_FILE}")/quelle.txt'"
for run in ${RUNS}; do
  RUN_DIR="$(run_dir "${run}")"
  STATE="$(remote "cd '${REMOTE_DIR}' && MOFLOW_OFFICIAL_DIR='${RUNTIME}' '${REMOTE_PYTHON}' -m ego_moflow.finetune --zustand \
    --run-dir '${RUN_DIR}' --epochs ${EPOCHS}")"
  echo "$(run_name "${run}"): Stand auf dem Server ${STATE} (${RUN_DIR})"
  if [[ "${STATE}" == "fertig" ]]; then
    continue
  fi
  if [[ "${STATE}" != "leer" && "${RESUME}" != "1" ]]; then
    echo "In ${RUN_DIR} gibt es schon einen Lauf; nichts eingereicht. Fortsetzen mit RESUME=1 RUN_LABEL=${RUN_LABEL}." >&2
    exit 1
  fi
  JOB="$(remote "cd '${REMOTE_DIR}' && EXTRA_ARGS='${EXTRA_ARGS}' sbatch --parsable --job-name=$(job_name "${run}") ${EXTRA_SBATCH} \
    --export=ALL,RUN_DIR=${RUN_DIR},START=${START},ANCHOR_WEIGHT=${ANCHOR_WEIGHT},LOSS_TARGET=${LOSS_TARGET},MOFLOW_DIR=${RUNTIME},SEED=${SEED},EPOCHS=${EPOCHS},K_ROLLOUT=$(run_k "${run}"),DEVICE=${DEVICE} \
    ego_moflow/server/finetune.job")"
  remote "echo '$(run_name "${run}") k=$(run_k "${run}") ${JOB} $(date +%Y-%m-%dT%H:%M:%S)' >> '${JOBS_FILE}'"
  echo "  $(run_name "${run}") (Verlustziel ${LOSS_TARGET}, Anker ${ANCHOR_WEIGHT}, k = $(run_k "${run}")): Job ${JOB}   Log: ${REMOTE_DIR}/logs/$(job_name "${run}")-${JOB}.out"
done

echo
echo "Eingereicht -> outputs/ego_moflow/${RUN_LABEL}"
echo "Status:   ssh ${REMOTE_HOST} 'squeue -u \$USER -o \"%.10i %.36j %.8T %.10M %R\"'"
echo "Abholen:  RUN_LABEL=${RUN_LABEL} bash ego_moflow/server/download.sh"
echo "Nach Zeitlimit oder Abbruch: RESUME=1 RUN_LABEL=${RUN_LABEL}${GPU_GRES:+ GPU_GRES=${GPU_GRES}} bash ego_moflow/server/submit_w7.sh"
