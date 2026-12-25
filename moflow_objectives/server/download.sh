#!/bin/bash
# Holt die Läufe des neuen Teacher-Ziels und ihre Job-Logs vom Cluster.
#
#   RUN_LABEL=bi2009_20261103 bash moflow_objectives/server/download.sh
#   INCLUDE_EPOCHS=1 RUN_LABEL=… bash moflow_objectives/server/download.sh   # auch checkpoint_epoch_*.pt
#   EPOCHS="48" RUN_LABEL=… bash moflow_objectives/server/download.sh        # nur diese Epochen dazu
#   NO_CHECKPOINTS=1 RUN_LABEL=… bash moflow_objectives/server/download.sh   # nur Logs, JSON, TensorBoard
#
# Ohne INCLUDE_EPOCHS kommen je Lauf checkpoint_best.pt, checkpoint_best_avg.pt,
# checkpoint_last.pt, alle JSON-Dateien, Logs und TensorBoard-Dateien (je Checkpoint ~55 MB).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow}"
: "${RUN_LABEL:?RUN_LABEL fehlt, zum Beispiel RUN_LABEL=bi2009_20261103}"
CONTROL_SOCKET="/tmp/moflow-objectives-download-${USER}-$$"
TARGET="${PROJECT_DIR}/outputs/moflow_objectives/${RUN_LABEL}"

close_connection() {
  ssh -S "${CONTROL_SOCKET}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true
  rm -f "${CONTROL_SOCKET}"
}
trap close_connection EXIT

EXCLUDES=(--exclude 'samples/')
# EPOCHS="48" holt nur diese Epochen-Checkpoints dazu (z. B. für die Rauschgrenze in PILOT_V4.md).
for epoch in ${EPOCHS:-}; do
  [[ "${epoch}" =~ ^[0-9]+$ ]] || { echo "EPOCHS nur Zahlen, bekommen: ${epoch}" >&2; exit 2; }
  EXCLUDES+=(--include "checkpoint_epoch_${epoch}.pt")
done
[[ "${INCLUDE_EPOCHS:-0}" == "1" ]] || EXCLUDES+=(--exclude 'checkpoint_epoch_*.pt')
# NO_CHECKPOINTS=1: nur Logs, JSON und TensorBoard (wenige MB), um erst zu schauen, welche Epochen sich lohnen.
[[ "${NO_CHECKPOINTS:-0}" == "1" ]] && EXCLUDES+=(--exclude '*.pt')

echo "SSH-Verbindung zu ${REMOTE_HOST} öffnen ..."
ssh -M -S "${CONTROL_SOCKET}" -o ControlPersist=600 -fnNT "${REMOTE_HOST}"
mkdir -p "${TARGET}/logs"
rsync -az --progress "${EXCLUDES[@]}" -e "ssh -S ${CONTROL_SOCKET}" \
  "${REMOTE_HOST}:${REMOTE_DIR}/outputs/moflow_objectives/${RUN_LABEL}/" "${TARGET}/"
# Kreuzungsläufe (submit_cross90.sh) heißen moflow-obj-c90-*; ihre Kalibrierung liegt im Laufordner.
LOG_PATTERN='moflow-obj-*.out'
[[ "${RUN_LABEL}" == cross90* ]] && LOG_PATTERN='moflow-obj-c90-*.out'
rsync -az -e "ssh -S ${CONTROL_SOCKET}" --include "${LOG_PATTERN}" --exclude '*' \
  "${REMOTE_HOST}:${REMOTE_DIR}/logs/" "${TARGET}/logs/"
echo "Abgelegt in ${TARGET}"
echo "Auswerten: .venv/bin/python -m moflow_objectives.evaluate --runs outputs/moflow_objectives/${RUN_LABEL}"
