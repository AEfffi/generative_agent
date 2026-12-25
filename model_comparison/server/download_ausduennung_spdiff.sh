#!/bin/bash
# Ergebnisse der SPDiff-Ausdünnung vom Cluster holen (auch zwischendurch, während der Job noch läuft).
#
#   bash model_comparison/server/download_ausduennung_spdiff.sh
#
# Ziel: outputs/abschluss_20261115/ausduennung_10/ (lauf_spdiff.json, teile/spdiff/, logs/spdiff_*.log,
# logs/slurm/) und ausduennung_10_probe/. Fertige Szenen-Dateien werden nie überschrieben (sie ändern sich
# nach dem Schreiben nicht mehr); halbe Dateien (*.tmp.npz) bleiben auf dem Server. Liegt lokal schon ein
# lauf_spdiff.json mit anderem Stempel, bricht das Skript ab. lauf_schnell.json und die lokalen Logs der
# schnellen Modelle werden nicht angefasst. Das Passwort wird einmal abgefragt.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow_abschluss}"
ZIEL="outputs/abschluss_20261115/ausduennung_10"
PROBE="outputs/abschluss_20261115/ausduennung_10_probe"
if [[ ! "${REMOTE_HOST}" =~ ^[A-Za-z0-9_.@-]+$ ]] || [[ ! "${REMOTE_DIR}" =~ ^/[A-Za-z0-9_./-]+$ ]]; then
  echo "Ungültiger Host oder Serverpfad." >&2
  exit 2
fi
cd "${PROJECT_DIR}"
STAGE="$(mktemp -d)"
CONTROL_SOCKET="$(mktemp -u /tmp/moflow-abschluss-ssh.XXXXXXXX)"
close_connection() {
  ssh -S "${CONTROL_SOCKET}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true
  rm -f "${CONTROL_SOCKET}"
  rm -rf "${STAGE}"
}
trap close_connection EXIT

echo "SSH-Verbindung zu ${REMOTE_HOST} öffnen ..."
echo "Hinweis: Bei der Passworteingabe werden keine Zeichen angezeigt."
ssh -M -S "${CONTROL_SOCKET}" -o ControlPersist=600 -fnNT "${REMOTE_HOST}"
fetch() { rsync -az -e "ssh -S ${CONTROL_SOCKET}" "$@"; }

fetch "${REMOTE_HOST}:${REMOTE_DIR}/${ZIEL}/lauf_spdiff.json" "${STAGE}/lauf_spdiff.json"
if [[ -f "${ZIEL}/lauf_spdiff.json" ]] && ! cmp -s "${ZIEL}/lauf_spdiff.json" "${STAGE}/lauf_spdiff.json"; then
  echo "Lokales ${ZIEL}/lauf_spdiff.json gehört zu einem anderen Lauf; nichts geholt." >&2
  exit 1
fi
mkdir -p "${ZIEL}/teile/spdiff" "${ZIEL}/logs/slurm" "${PROBE}"
cp -n "${STAGE}/lauf_spdiff.json" "${ZIEL}/lauf_spdiff.json"
fetch --ignore-existing --include 'szene_*.npz' --exclude '*.tmp.npz' --exclude '*' \
  "${REMOTE_HOST}:${REMOTE_DIR}/${ZIEL}/teile/spdiff/" "${ZIEL}/teile/spdiff/"
fetch --include 'spdiff_*.log' --exclude '*' "${REMOTE_HOST}:${REMOTE_DIR}/${ZIEL}/logs/" "${ZIEL}/logs/"
fetch --include 'ausduennung-spdiff-*.out' --exclude '*' "${REMOTE_HOST}:${REMOTE_DIR}/logs/" "${ZIEL}/logs/slurm/"
fetch --ignore-existing --exclude '*.tmp.npz' "${REMOTE_HOST}:${REMOTE_DIR}/${PROBE}/" "${PROBE}/"
DONE="$(find "${ZIEL}/teile/spdiff" -name 'szene_*.npz' ! -name '*.tmp.npz' | wc -l | tr -d ' ')"
echo "Lokal vorhanden: ${DONE} von 125 SPDiff-Szenen in ${ZIEL}/teile/spdiff."
