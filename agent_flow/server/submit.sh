#!/bin/bash
# Lädt agent_flow auf den Cluster, prüft dort Daten, Pakete und Tests und reicht die Läufe des Ego-Agenten ein.
#
#   CHECK_ONLY=1 bash agent_flow/server/submit.sh        # nur hochladen und prüfen, nichts einreichen
#   bash agent_flow/server/submit.sh                      # V1, V2 und V3 mit den Seeds 42, 43, 44
#
# Einstellbar über Umgebungsvariablen (Standard = Bauplan docs/Gemini_Rueckfrage_Ego_Agent_2026-12-03.md mit
# Geminis und ChatGPTs Änderungen, docs/gemini_einarbeitung_2026-11-25/vorschlaege/2026-12-03_rueckmeldung_ego_agent.md):
#   RUN_LABEL     Ordner unter outputs/agent_flow/ (Standard ego_flow_<Datum>)
#   RUNS          "V1 V2 V3"     V3 = Policy-Kern + Flow-Kopf
#   SEEDS         "42 43 44"
#   EPOCHS 96   VAL_EVERY 8   VAL_WORLDS 5   LR 5e-4   WEIGHT_DECAY 0.01
#   T_SCHEDULE uniform   (logit_normal mit T_MEAN 0.0 und T_STD 1.0 wahlweise)   DRAWS 8
#   EXTRA_ARGS    weitere Schalter für agent_flow.run_train, zum Beispiel "--width 128"
#   DEVICE cuda   GPU_GRES (leer = wie im Job)   TIME (leer = wie im Job, 10 h)
#   SKIP_EXISTING 0               1 = vorhandene oder schon wartende/laufende Läufe überspringen statt abbrechen
#
# Je Lauf entsteht outputs/agent_flow/<RUN_LABEL>/<RUN>_seed<SEED>; ein vorhandener Laufordner wird nie
# überschrieben, und ein Lauf, dessen Job (agentflow-<RUN>_seed<SEED>) noch wartet oder läuft, nie doppelt eingereicht. agent_based_pedestrians wird mit hochgeladen (wie bei der Policy), weil agent_flow daraus Szenen,
# Ego-Anker und das Vorrücken importiert; geänderte Dateien werden vorher angezeigt. Die SSH-Verbindung fragt einmal
# nach dem Passwort.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow}"
REMOTE_PYTHON="${MOFLOW_REMOTE_PYTHON:-/work/benutzer/moflow-env/bin/python}"
RUN_LABEL="${RUN_LABEL:-ego_flow_$(date +%Y%m%d)}"
RUNS="${RUNS:-V1 V2 V3}"
SEEDS="${SEEDS:-42 43 44}"
EPOCHS="${EPOCHS:-96}"
VAL_EVERY="${VAL_EVERY:-8}"
VAL_WORLDS="${VAL_WORLDS:-5}"
LR="${LR:-5e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
T_SCHEDULE="${T_SCHEDULE:-uniform}"
T_MEAN="${T_MEAN:-0.0}"
T_STD="${T_STD:-1.0}"
DRAWS="${DRAWS:-8}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
DEVICE="${DEVICE:-cuda}"
GPU_GRES="${GPU_GRES:-}"
TIME="${TIME:-}"
CHECK_ONLY="${CHECK_ONLY:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
CONTROL_SOCKET="/tmp/agent-flow-${USER}-$$"
LOCAL_PYTHON="${PROJECT_DIR}/.venv/bin/python"
[[ -x "${LOCAL_PYTHON}" ]] || LOCAL_PYTHON="python3"

for run in ${RUNS}; do
  case "${run}" in V1|V2|V3) ;; *) echo "Unbekannter Lauf: ${run} (erlaubt: V1, V2, V3)" >&2; exit 2 ;; esac
done
for seed in ${SEEDS}; do
  [[ "${seed}" =~ ^[0-9]+$ ]] || { echo "SEEDS müssen Zahlen sein: ${seed}" >&2; exit 2; }
done
[[ "${EPOCHS}" =~ ^[1-9][0-9]*$ && "${VAL_EVERY}" =~ ^[1-9][0-9]*$ && "${VAL_WORLDS}" =~ ^[1-9][0-9]*$ \
   && "${DRAWS}" =~ ^[1-9][0-9]*$ ]] || { echo "EPOCHS, VAL_EVERY, VAL_WORLDS und DRAWS müssen Zahlen sein" >&2; exit 2; }
case "${T_SCHEDULE}" in logit_normal|uniform) ;; *) echo "T_SCHEDULE: logit_normal oder uniform" >&2; exit 2 ;; esac
for value in "${LR}" "${WEIGHT_DECAY}" "${T_MEAN}" "${T_STD}"; do
  [[ "${value}" =~ ^-?[0-9.]+(e-?[0-9]+)?$ ]] || { echo "Keine Zahl: ${value}" >&2; exit 2; }
done
[[ "${EXTRA_ARGS}" != *","* && "${EXTRA_ARGS}" != *"'"* ]] || { echo "EXTRA_ARGS ohne Komma und Hochkomma" >&2; exit 2; }

cd "${PROJECT_DIR}"
echo "Lokale Prüfung: eingefrorener Code unverändert, Tests ..."
if git rev-parse --git-dir >/dev/null 2>&1; then
  git diff --quiet HEAD -- agent_based_pedestrians moflow_official \
    || { echo "agent_based_pedestrians oder moflow_official weichen vom Commit ab; erst klären." >&2; exit 1; }
fi
"${LOCAL_PYTHON}" -m pytest -q -p no:cacheprovider -p no:warnings agent_flow/tests
"${LOCAL_PYTHON}" -m agent_flow.run_train --help >/dev/null
# Einmal ohne Rechnen: Steht die Kombination der Schalter? (Fehler hier sind billiger als auf dem Cluster.)
# shellcheck disable=SC2086
"${LOCAL_PYTHON}" - ${EXTRA_ARGS} <<'PY'
import sys
from agent_flow.run_train import parse_args
parse_args(["--run-dir", "x", *sys.argv[1:]])
PY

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
  test -d '${REMOTE_DIR}/moflow_objectives'"

# Ein Job, der noch wartet, hat seinen Laufordner noch nicht angelegt. Deshalb auch die Warteschlange prüfen (Jobname
# agentflow-<Lauf>, gleich welcher RUN_LABEL); sonst schrieben zwei Jobs in denselben Ordner.
QUEUED="$(remote "squeue -u \$USER -h -o '%j'")"
EXISTING=" "
PLANNED=0
for run in ${RUNS}; do for seed in ${SEEDS}; do
  name="${run}_seed${seed}"
  target="outputs/agent_flow/${RUN_LABEL}/${name}"
  reason=""
  if grep -Eqx "[[:space:]]*agentflow-${name}[[:space:]]*" <<<"${QUEUED}"; then
    reason="Job agentflow-${name} wartet oder läuft schon (squeue)"
  elif remote "test -e '${REMOTE_DIR}/${target}'"; then
    reason="es gibt schon ${target}"
  fi
  if [[ -n "${reason}" ]]; then
    if [[ "${SKIP_EXISTING}" != "1" ]]; then
      echo "Auf dem Server: ${reason}. Nichts eingereicht." >&2
      echo "Schon eingereicht? Sonst anderen RUN_LABEL wählen oder SKIP_EXISTING=1 setzen (überspringt solche Läufe)." >&2
      exit 1
    fi
    EXISTING="${EXISTING}${name} "
    echo "  ${reason}, wird übersprungen: ${name}"
  else
    PLANNED=$((PLANNED + 1))
  fi
done; done
if (( PLANNED == 0 )); then
  echo "Alle gewählten Läufe gibt es schon in ${RUN_LABEL}; nichts einzureichen."
  exit 0
fi
echo "Neu einzureichen: ${PLANNED} Läufe."

echo "Policy-Dateien auf dem Server mit dem lokalen Stand vergleichen ..."
remote "mkdir -p '${REMOTE_DIR}/agent_flow' '${REMOTE_DIR}/agent_based_pedestrians' '${REMOTE_DIR}/logs'"
CHANGED="$(rsync -azn --checksum --itemize-changes --exclude '__pycache__/' --exclude '*.pyc' \
  -e "ssh -S ${CONTROL_SOCKET}" ./agent_based_pedestrians/ "${REMOTE_HOST}:${REMOTE_DIR}/agent_based_pedestrians/" \
  | grep -v '/$' || true)"
if [[ -n "${CHANGED}" ]]; then
  echo "  Diese Dateien weichen auf dem Server ab und werden mit dem lokalen (eingefrorenen) Stand überschrieben:"
  echo "${CHANGED}" | sed 's/^/    /'
else
  echo "  gleich."
fi

echo "Hochladen: agent_flow, agent_based_pedestrians ..."
rsync -az --exclude '__pycache__/' --exclude '*.pyc' -e "ssh -S ${CONTROL_SOCKET}" \
  ./agent_flow/ "${REMOTE_HOST}:${REMOTE_DIR}/agent_flow/"
rsync -az --checksum --exclude '__pycache__/' --exclude '*.pyc' -e "ssh -S ${CONTROL_SOCKET}" \
  ./agent_based_pedestrians/ "${REMOTE_HOST}:${REMOTE_DIR}/agent_based_pedestrians/"

echo "Auf dem Cluster prüfen: Pakete, Tests (mit dem Abgleich der Merkmale gegen den Loader dort), Jobdatei ..."
remote "cd '${REMOTE_DIR}' && { test -d moflow_objectives_runtime/moflow_official && export MOFLOW_OFFICIAL_DIR='${REMOTE_DIR}/moflow_objectives_runtime/moflow_official' || true; } && bash -n agent_flow/server/train.job && '${REMOTE_PYTHON}' -c \
  'import moflow_objectives; from data.dataloader_juelich import _fit_channel_stats, _velocity; \
from utils.normalization import normalize_min_max; from moflow_objectives.flow_matcher import quantile_time_grid; \
import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available())' && \
  { if '${REMOTE_PYTHON}' -c 'import pytest' 2>/dev/null; then \
      '${REMOTE_PYTHON}' -m pytest -q -p no:cacheprovider -p no:warnings agent_flow/tests; \
    else echo 'pytest fehlt auf dem Server: Tests übersprungen'; fi; } && \
  '${REMOTE_PYTHON}' -m agent_flow.run_train --help >/dev/null && echo 'Server bereit.'"

if [[ "${CHECK_ONLY}" == "1" ]]; then
  echo "CHECK_ONLY=1: nichts eingereicht."
  exit 0
fi

EXTRA_SBATCH=""
[[ -n "${GPU_GRES}" ]] && EXTRA_SBATCH="${EXTRA_SBATCH} --gres=${GPU_GRES}"
[[ -n "${TIME}" ]] && EXTRA_SBATCH="${EXTRA_SBATCH} --time=${TIME}"
JOBS=()
for run in ${RUNS}; do for seed in ${SEEDS}; do
  name="${run}_seed${seed}"
  [[ "${EXISTING}" == *" ${name} "* ]] && continue
  job_id="$(remote "cd '${REMOTE_DIR}' && EXTRA_ARGS='${EXTRA_ARGS}' sbatch --parsable --job-name=agentflow-${name} ${EXTRA_SBATCH} \
    --export=ALL,VARIANT=${run},SEED=${seed},EPOCHS=${EPOCHS},VAL_EVERY=${VAL_EVERY},VAL_WORLDS=${VAL_WORLDS},LR=${LR},WEIGHT_DECAY=${WEIGHT_DECAY},T_SCHEDULE=${T_SCHEDULE},T_MEAN=${T_MEAN},T_STD=${T_STD},DRAWS=${DRAWS},DEVICE=${DEVICE},RUN_DIR=outputs/agent_flow/${RUN_LABEL}/${name} \
    agent_flow/server/train.job")"
  JOBS+=("${name}:${job_id}")
  echo "  ${name}: Job ${job_id}   Log: ${REMOTE_DIR}/logs/agentflow-${name}-${job_id}.out"
done; done

echo
echo "Eingereicht: ${#JOBS[@]} Läufe -> outputs/agent_flow/${RUN_LABEL}"
echo "Status:      ssh ${REMOTE_HOST} 'squeue -u \$USER -o \"%.10i %.30j %.8T %.10M %R\"'"
echo "Abholen:     RUN_LABEL=${RUN_LABEL} bash agent_flow/server/download.sh"
