#!/bin/bash
# Ergebnisse von H6 bei t+1 vom Cluster holen (auch zwischendurch, während der Job läuft).
#
#   bash model_comparison/server/download_explain_t1.sh
#
# Ziel: outputs/abschluss_20261115/erklaerung_t1/ (lauf.json, teile/<modell>/, pruefungen/, logs/, logs/slurm/).
# Fertige Szenen-Dateien werden nie überschrieben (sie ändern sich nach dem Schreiben nicht mehr); halbe Dateien
# (*.tmp.npz) bleiben auf dem Server. Liegt lokal schon ein lauf.json mit anderem Inhalt, bricht das Skript ab, bevor
# es etwas holt. Das Passwort wird einmal abgefragt.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow_h6t1}"
ZIEL="outputs/abschluss_20261115/erklaerung_t1"
if [[ ! "${REMOTE_HOST}" =~ ^[A-Za-z0-9_.@-]+$ ]] || [[ ! "${REMOTE_DIR}" =~ ^/[A-Za-z0-9_./-]+$ ]]; then
  echo "Ungültiger Host oder Serverpfad." >&2
  exit 2
fi
cd "${PROJECT_DIR}"
STAGE="$(mktemp -d)"
CONTROL_SOCKET="$(mktemp -u /tmp/moflow-h6t1-ssh.XXXXXXXX)"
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

fetch "${REMOTE_HOST}:${REMOTE_DIR}/${ZIEL}/lauf.json" "${STAGE}/lauf.json" ||
  { echo "Auf dem Server liegt noch kein lauf.json; nichts geholt." >&2; exit 1; }
if [[ -f "${ZIEL}/lauf.json" ]] && ! cmp -s "${ZIEL}/lauf.json" "${STAGE}/lauf.json"; then
  echo "Lokales ${ZIEL}/lauf.json gehört zu einem anderen Lauf; nichts geholt." >&2
  exit 1
fi
mkdir -p "${ZIEL}/teile" "${ZIEL}/pruefungen" "${ZIEL}/logs/slurm"
cp -n "${STAGE}/lauf.json" "${ZIEL}/lauf.json"
fetch --ignore-existing --prune-empty-dirs --exclude '*.tmp.npz' --include '*/' --include 'szene_*.npz' --exclude '*' \
  "${REMOTE_HOST}:${REMOTE_DIR}/${ZIEL}/teile/" "${ZIEL}/teile/"
# Prüfdateien und Logs schreibt jeder neue Start eines Prozesses neu; sie dürfen nachgeführt werden.
fetch --include '*.json' --exclude '*' "${REMOTE_HOST}:${REMOTE_DIR}/${ZIEL}/pruefungen/" "${ZIEL}/pruefungen/" || true
fetch --include '*.log' --include 'aufgaben_*.txt' --exclude '*' "${REMOTE_HOST}:${REMOTE_DIR}/${ZIEL}/logs/" "${ZIEL}/logs/"
fetch --include 'h6-t1-*.out' --exclude '*' "${REMOTE_HOST}:${REMOTE_DIR}/logs/" "${ZIEL}/logs/slurm/"

"${PROJECT_DIR}/.venv/bin/python" - "${ZIEL}" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

folder = Path(sys.argv[1])
planned = len(json.loads((folder / "lauf.json").read_text(encoding="utf-8"))["indizes"])
for name in ("student", "teacher_d1_s42", "teacher_d1_s43", "gru", "agent_s42", "agent_s43", "agent_s44",
             "agent_s45", "agent_s46"):
    done = sorted(path for path in (folder / "teile" / name).glob("szene_*.npz") if not path.name.endswith(".tmp.npz"))
    worst = [json.loads(str(np.load(path)["meta"])).get("abgleich") for path in done]
    worst = [max(value for key, value in entry.items() if key.endswith("_m")) for entry in worst if entry and entry.get("paare")]
    note = (f", Abgleich mit dem alten H6-Lauf ({len(worst)} Szene{'' if len(worst) == 1 else 'n'}): höchstens "
            f"{1e6 * max(worst):.1f} µm" if worst else "")
    print(f"lokal {name:15s} {len(done):3d} von {planned} Szenen{note}")
PY
