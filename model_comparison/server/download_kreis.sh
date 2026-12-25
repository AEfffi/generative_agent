#!/bin/bash
# Ergebnisse von Auftrag 4 (MoFlow im geschlossenen Kreis) vom Cluster holen (auch zwischendurch, während der Job läuft).
#
#   bash model_comparison/server/download_kreis.sh
#
# Ziel: outputs/abschluss_20261115/kreis/ (lauf_*.json, teile/<modell>/<satz>/, pruefungen/, weltbaukasten/,
# logs/, logs/slurm/). Fertige Szenen-Dateien und Weltbaukasten-Ergebnisse werden nie überschrieben (sie ändern sich
# nach dem Schreiben nicht mehr); halbe Dateien (*.tmp.npz) bleiben auf dem Server. Liegt lokal schon ein
# lauf_*.json mit anderem Inhalt, bricht das Skript ab, bevor es etwas holt. Danach lokal:
#   .venv/bin/python -m model_comparison.closed_loop_sides
#   .venv/bin/python -m model_comparison.closed_loop_report
# Das Passwort wird einmal abgefragt.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow_kreis}"
ZIEL="outputs/abschluss_20261115/kreis"
if [[ ! "${REMOTE_HOST}" =~ ^[A-Za-z0-9_.@-]+$ ]] || [[ ! "${REMOTE_DIR}" =~ ^/[A-Za-z0-9_./-]+$ ]]; then
  echo "Ungültiger Host oder Serverpfad." >&2
  exit 2
fi
cd "${PROJECT_DIR}"
STAGE="$(mktemp -d)"
CONTROL_SOCKET="$(mktemp -u /tmp/moflow-kreis-ssh.XXXXXXXX)"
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

mkdir -p "${STAGE}/stempel"
fetch --include 'lauf_*.json' --exclude '*' "${REMOTE_HOST}:${REMOTE_DIR}/${ZIEL}/" "${STAGE}/stempel/"
shopt -s nullglob
STAMPS=("${STAGE}"/stempel/lauf_*.json)
[[ ${#STAMPS[@]} -gt 0 ]] || { echo "Auf dem Server liegen noch keine Laufstempel; nichts geholt." >&2; exit 1; }
for stamp in "${STAMPS[@]}"; do
  local_stamp="${ZIEL}/$(basename "${stamp}")"
  if [[ -f "${local_stamp}" ]] && ! cmp -s "${local_stamp}" "${stamp}"; then
    echo "Lokales ${local_stamp} gehört zu einem anderen Lauf; nichts geholt." >&2
    exit 1
  fi
done
mkdir -p "${ZIEL}/teile" "${ZIEL}/pruefungen" "${ZIEL}/weltbaukasten" "${ZIEL}/logs/slurm"
for stamp in "${STAMPS[@]}"; do
  cp -n "${stamp}" "${ZIEL}/$(basename "${stamp}")"
done
fetch --ignore-existing --prune-empty-dirs --exclude '*.tmp.npz' --include '*/' --include 'szene_*.npz' --exclude '*' \
  "${REMOTE_HOST}:${REMOTE_DIR}/${ZIEL}/teile/" "${ZIEL}/teile/"
fetch --ignore-existing --include 'frontal_kreis_*.json' --exclude '*' \
  "${REMOTE_HOST}:${REMOTE_DIR}/${ZIEL}/weltbaukasten/" "${ZIEL}/weltbaukasten/"
# Prüfdateien und Logs schreibt jeder neue Start eines Prozesses neu; sie dürfen nachgeführt werden.
fetch --include '*.json' --exclude '*' "${REMOTE_HOST}:${REMOTE_DIR}/${ZIEL}/pruefungen/" "${ZIEL}/pruefungen/" || true
fetch --include '*.log' --include 'aufgaben_*.txt' --exclude '*' "${REMOTE_HOST}:${REMOTE_DIR}/${ZIEL}/logs/" "${ZIEL}/logs/"
fetch --include 'kreis-moflow-*.out' --exclude '*' "${REMOTE_HOST}:${REMOTE_DIR}/logs/" "${ZIEL}/logs/slurm/"

"${PROJECT_DIR}/.venv/bin/python" - "${ZIEL}" <<'PY'
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])
for stamp in sorted(folder.glob("lauf_*.json")):
    data = json.loads(stamp.read_text(encoding="utf-8"))
    done = [path for path in (folder / "teile" / data["modell"] / data["satz"]).glob("szene_*.npz")
            if not path.name.endswith(".tmp.npz")]
    print(f"lokal {data['modell']:15s} {data['satz']:6s} {len(done):4d} von {len(data['auswahl'])} Szenen")
for name in ("teacher_d1_s42", "teacher_d1_s43", "student"):
    print(f"lokal Weltbaukasten {name}: {'da' if (folder / 'weltbaukasten' / f'frontal_kreis_{name}.json').exists() else 'fehlt noch'}")
PY
