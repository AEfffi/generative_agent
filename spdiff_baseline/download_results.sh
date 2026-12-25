#!/bin/bash
# Holt einen SPDiff-Lauf vom Cluster. Jeder Download ist ein neuer Snapshot unter
# downloads/spdiff_baseline/; lokale Ergebnisse werden nie ersetzt.
#
#   bash spdiff_baseline/download_results.sh pilot_seed42
#   bash spdiff_baseline/download_results.sh full_seed42
#   bash spdiff_baseline/download_results.sh alle
set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow}"
RUN_NAME="${1:-full_seed42}"
if [[ ! "${RUN_NAME}" =~ ^[A-Za-z0-9_-]+$ ]] ||
   [[ ! "${REMOTE_HOST}" =~ ^[A-Za-z0-9_.@-]+$ ]] ||
   [[ ! "${REMOTE_DIR}" =~ ^/[A-Za-z0-9_./-]+$ ]]; then
  echo "Ungültiger Laufname, Host oder Serverpfad." >&2
  exit 2
fi
mkdir -p "${PROJECT_DIR}/downloads/spdiff_baseline"
TARGET="$(mktemp -d "${PROJECT_DIR}/downloads/spdiff_baseline/$(date -u +%Y%m%dT%H%M%S)_${RUN_NAME}.XXXXXXXX")"
if [ "${RUN_NAME}" = "alle" ]; then
  rsync -av --progress "${REMOTE_HOST}:${REMOTE_DIR}/outputs/spdiff_baseline/" "${TARGET}/"
else
  rsync -av --progress "${REMOTE_HOST}:${REMOTE_DIR}/outputs/spdiff_baseline/${RUN_NAME}/" "${TARGET}/"
fi
echo "Heruntergeladen (neuer Snapshot): ${TARGET}"
