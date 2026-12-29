#!/bin/bash
# Lädt die Baselines auf den Cluster und reicht zwei GPU-Jobs ein: MoFlow-Original (scene) und Solo-MoFlow (solo).
#
#   CHECK_ONLY=1 bash moflow_baseline/server/submit.sh   # hochladen und prüfen, nichts einreichen
#   bash moflow_baseline/server/submit.sh                # hochladen, prüfen, beide Jobs einreichen
#   bash moflow_baseline/server/download.sh              # Ergebnisse abholen (auch zwischendurch)
#
# Alles landet in einem eigenen Serverordner (Standard /work/benutzer/MoFlow_baseline); die übrigen Ordner bleiben
# unberührt. Hochgeladen werden nur moflow_baseline/ sowie bi2009 train und val, nie der Testsatz. Der Code muss in Git
# gesichert sein, damit später feststeht, womit trainiert wurde. Noch einmal aufrufen setzt fort: Fertige Schritte
# bleiben, ein schon wartender oder laufender Job wird nicht doppelt eingereicht.
#
# Variablen: VIEWS ("scene solo"), SEED (42), RUN_LABEL (bi2009_20261226), GPU_GRES (gpu:rtx_6000ada:1),
# MOFLOW_REMOTE_HOST, MOFLOW_REMOTE_DIR, MOFLOW_ENV_DIR, CHECK_ONLY. Das Passwort wird einmal abgefragt.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow_baseline}"
REMOTE_ENV="${MOFLOW_ENV_DIR:-/work/benutzer/moflow-env}"
RUN_LABEL="${RUN_LABEL:-bi2009_20261226}"
VIEWS="${VIEWS:-scene solo}"
SEED="${SEED:-42}"
GPU_GRES="${GPU_GRES:-gpu:rtx_6000ada:1}"
CHECK_ONLY="${CHECK_ONLY:-0}"
LOCAL_PYTHON="${PROJECT_DIR}/.venv/bin/python"

if [[ ! "${REMOTE_HOST}" =~ ^[A-Za-z0-9_.@-]+$ ]] || [[ ! "${REMOTE_DIR}" =~ ^/work/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] ||
   [[ ! "${REMOTE_ENV}" =~ ^/[A-Za-z0-9_./-]+$ ]] || [[ ! "${RUN_LABEL}" =~ ^[A-Za-z0-9_.-]+$ ]] ||
   [[ ! "${SEED}" =~ ^[0-9]+$ ]] || [[ ! "${GPU_GRES}" =~ ^[A-Za-z0-9_:,]+$ ]] || [[ ! "${CHECK_ONLY}" =~ ^[01]$ ]]; then
  echo "Ungültiger Wert in einer der Variablen." >&2
  exit 2
fi
for view in ${VIEWS}; do
  [[ "${view}" == "scene" || "${view}" == "solo" ]] || { echo "VIEWS nur scene und solo" >&2; exit 2; }
done
case "$(basename "${REMOTE_DIR}")" in
  MoFlow|MoFlow_abschluss|MoFlow_kreis) echo "Bitte einen eigenen Serverordner nehmen, nicht ${REMOTE_DIR}." >&2; exit 2 ;;
esac

cd "${PROJECT_DIR}"
if [[ -n "$(git status --porcelain -- moflow_baseline)" ]]; then
  echo "moflow_baseline/ ist nicht vollständig in Git gesichert; erst sichern." >&2
  git status --short -- moflow_baseline >&2
  exit 1
fi

STAGE="$(mktemp -d)"
CONTROL_SOCKET="$(mktemp -u /tmp/moflow-baseline-ssh.XXXXXXXX)"
close_connection() {
  ssh -S "${CONTROL_SOCKET}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true
  rm -f "${CONTROL_SOCKET}"
  rm -rf "${STAGE}"
}
trap close_connection EXIT

echo "Lokal prüfen (etwa 10 Sekunden) ..."
PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 "${LOCAL_PYTHON}" -m moflow_baseline.check
{
  # nur was das Training braucht; Auswertung und Texte im selben Ordner ändern den Stand auf dem Server nicht
  (cd moflow_baseline && git ls-files -- original original.sha256 __init__.py juelich_encoder.py network.py data.py \
    run.py check.py server/baseline.job) | sed 's#^#moflow_baseline/#'
  echo "data/interim/moflow_bi2009/original/bi2009/bi2009_train.pkl"
  echo "data/interim/moflow_bi2009/original/bi2009/bi2009_val.pkl"
} > "${STAGE}/dateien.txt"
if grep -q "_test\.pkl" "${STAGE}/dateien.txt"; then
  echo "Der Testsatz darf nicht hochgeladen werden." >&2
  exit 1
fi
while IFS= read -r file; do shasum -a 256 "${file}"; done < "${STAGE}/dateien.txt" > "${STAGE}/upload_manifest.sha256"
echo "Git: $(git rev-parse HEAD)   hochgeladen: $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${STAGE}/upload_info.txt"

echo "SSH-Verbindung zu ${REMOTE_HOST} öffnen ..."
echo "Hinweis: Bei der Passworteingabe werden keine Zeichen angezeigt."
ssh -M -S "${CONTROL_SOCKET}" -o ControlPersist=600 -fnNT "${REMOTE_HOST}"
remote() { ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" "$@"; }

remote "test -x '${REMOTE_ENV}/bin/python' && command -v sbatch >/dev/null && command -v sha256sum >/dev/null"
# scipy und matplotlib braucht nur der Autorencode, nicht unser eigener
if ! remote "PYTHONNOUSERSITE=1 '${REMOTE_ENV}/bin/python' -c 'import accelerate, easydict, einops, ema_pytorch, git, matplotlib, scipy, tensorboardX, torch, tqdm, yaml'"; then
  echo "In ${REMOTE_ENV} fehlt ein Paket (siehe die Meldung oben); nichts hochgeladen." >&2
  exit 1
fi
QUEUED="$(remote "squeue -h -u \"\${USER}\" -o '%j %i %T'")"
BUSY=""
for view in ${VIEWS}; do
  if grep -q "^moflow-base-${view}-s${SEED} " <<<"${QUEUED}"; then
    echo "Job für ${view} wartet oder läuft schon: $(grep "^moflow-base-${view}-s${SEED} " <<<"${QUEUED}")"
    BUSY="${BUSY} ${view}"
  fi
done
if remote "test -f '${REMOTE_DIR}/upload_manifest.sha256'" &&
   ! remote "cat '${REMOTE_DIR}/upload_manifest.sha256'" | cmp -s - "${STAGE}/upload_manifest.sha256"; then
  if [[ -n "${BUSY}" ]] || [[ "$(remote "find '${REMOTE_DIR}/outputs' -name 'checkpoint_*.pt' 2>/dev/null | wc -l" | tr -d ' ')" != "0" ]]; then
    echo "Auf dem Server liegt ein anderer Stand, und es gibt dort schon Läufe; nichts ersetzt." >&2
    echo "Für einen neuen Stand einen anderen MOFLOW_REMOTE_DIR wählen." >&2
    exit 1
  fi
  echo "Früherer Upload ohne Läufe wird erneuert."
fi

echo "Hochladen nach ${REMOTE_DIR} ..."
remote "mkdir -p '${REMOTE_DIR}/logs'"
rsync -az --checksum --files-from="${STAGE}/dateien.txt" -e "ssh -S ${CONTROL_SOCKET}" ./ "${REMOTE_HOST}:${REMOTE_DIR}/"
rsync -az -e "ssh -S ${CONTROL_SOCKET}" "${STAGE}/upload_manifest.sha256" "${STAGE}/upload_info.txt" "${REMOTE_HOST}:${REMOTE_DIR}/"

echo "Auf dem Server prüfen: Prüfsummen, Jobdatei, Rechnung gegen den Autorencode ..."
remote "cd '${REMOTE_DIR}' && sha256sum --quiet -c upload_manifest.sha256 && bash -n moflow_baseline/server/baseline.job && \
  PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MPLCONFIGDIR='${REMOTE_DIR}/.mpl-cache' \
  '${REMOTE_ENV}/bin/python' -m moflow_baseline.check"

for view in ${VIEWS}; do
  [[ " ${BUSY} " == *" ${view} "* ]] && continue
  RUN_DIR="outputs/moflow_baseline/${RUN_LABEL}/${view}_seed${SEED}"
  if remote "ls ${REMOTE_DIR}/${RUN_DIR}/student/*/models/checkpoint_last.pt >/dev/null 2>&1"; then
    echo "${view} ist schon fertig."
    continue
  fi
  OPTIONS="--job-name=moflow-base-${view}-s${SEED} --gres=${GPU_GRES} --export=ALL,VIEW=${view},RUN_DIR=${RUN_DIR},BASE_DIR=${REMOTE_DIR},SEED=${SEED},ENV_DIR=${REMOTE_ENV}"
  remote "cd '${REMOTE_DIR}' && sbatch --test-only ${OPTIONS} moflow_baseline/server/baseline.job" 2>&1
  if [[ "${CHECK_ONLY}" == "1" ]]; then
    echo "CHECK_ONLY=1: ${view} nicht eingereicht."
    continue
  fi
  JOB="$(remote "cd '${REMOTE_DIR}' && sbatch --parsable ${OPTIONS} moflow_baseline/server/baseline.job")"
  remote "echo '${view} ${JOB} $(date +%Y-%m-%dT%H:%M:%S)' >> '${REMOTE_DIR}/jobs.txt'"
  echo "Eingereicht: ${view} als Job ${JOB}   Log: ${REMOTE_DIR}/logs/moflow-base-${view}-s${SEED}-${JOB}.out"
done
echo
echo "Status:   ssh ${REMOTE_HOST} 'squeue -u \$USER'"
echo "Abholen:  bash moflow_baseline/server/download.sh"
