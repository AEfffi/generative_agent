#!/bin/bash
# Ergebnisse eines Social-GRU-Clusterlaufs und die MoFlow-Referenz herunterladen.
#
#   ./download_simple_social_step.sh full_seed42
#   ./download_simple_social_step.sh alle        # alle Laeufe auf einmal
#
# Ziel: downloads/simple_social_step/ (lokale Pilotlaeufe unter
# outputs/simple_social_step/ werden nicht ueberschrieben).

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="/work/benutzer/MoFlow/outputs/simple_social_step"
TARGET="${SCRIPT_DIR}/downloads/simple_social_step"
mkdir -p "${TARGET}"
if [ "${1:-}" = "alle" ]; then
  # Alle Social-GRU-Laeufe in einem Durchgang (ein Passwort).
  rsync -av --progress --exclude 'smoke_*' "${REMOTE_HOST}:${REMOTE_DIR}/" "${TARGET}/"
  echo "Fertig: ${TARGET}"
  exit 0
fi
RUN_NAME="${1:-full_seed42}"
rsync -av --progress "${REMOTE_HOST}:${REMOTE_DIR}/${RUN_NAME}" "${TARGET}/"
# Die MoFlow-Referenz liegt je Lauf unter <Lauf>/moflow_reference.
echo "Fertig: ${TARGET}/${RUN_NAME}"
