#!/bin/bash
# Ergebnisse der SPDiff-Nachbarrose vom Cluster holen (auch zwischendurch, während der Job läuft).
#
#   bash model_comparison/server/download_nachbarrose_spdiff.sh
#
# Ziel: outputs/abschluss_20261115/nachbarrose_t1_punkt/ (derselbe Lauf wie am 27.11.), nur teile/spdiff/,
# pruefungen/spdiff_*.json und die Logs (nach logs/server_spdiff/, damit die Logs vom 27.11. bleiben, wie sie sind).
# Fertige Szenen-Dateien werden nie überschrieben; halbe Dateien (*.tmp.npz) bleiben auf dem Server. Das lauf.json
# des Servers muss dem lokalen genau gleichen, sonst holt das Skript nichts. Danach wird jede geholte Datei geprüft
# (Stempel, Modell, Checkpoint) und Szene 12 gegen die lokale Referenz verglichen. Das Passwort wird einmal abgefragt.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow_rose_spdiff}"
ZIEL="outputs/abschluss_20261115/nachbarrose_t1_punkt"
REFERENZ="outputs/abschluss_20261115/nachbarrose_t1_punkt_spdiff_referenz"
if [[ ! "${REMOTE_HOST}" =~ ^[A-Za-z0-9_.@-]+$ ]] || [[ ! "${REMOTE_DIR}" =~ ^/[A-Za-z0-9_./-]+$ ]]; then
  echo "Ungültiger Host oder Serverpfad." >&2
  exit 2
fi
cd "${PROJECT_DIR}"
test -f "${ZIEL}/lauf.json" || { echo "Lokales ${ZIEL}/lauf.json fehlt." >&2; exit 1; }
STAGE="$(mktemp -d)"
CONTROL_SOCKET="$(mktemp -u /tmp/moflow-rose-ssh.XXXXXXXX)"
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
if ! cmp -s "${ZIEL}/lauf.json" "${STAGE}/lauf.json"; then
  echo "lauf.json auf dem Server weicht vom lokalen ${ZIEL}/lauf.json ab; nichts geholt." >&2
  exit 1
fi
mkdir -p "${ZIEL}/teile/spdiff" "${ZIEL}/pruefungen" "${ZIEL}/logs/server_spdiff/slurm"
fetch --ignore-existing --exclude '*.tmp.npz' --include 'szene_*.npz' --exclude '*' \
  "${REMOTE_HOST}:${REMOTE_DIR}/${ZIEL}/teile/spdiff/" "${ZIEL}/teile/spdiff/" || true
# Prüfdateien und Logs schreibt jeder neue Start eines Prozesses neu; sie dürfen nachgeführt werden.
fetch --include 'spdiff_*.json' --exclude '*' "${REMOTE_HOST}:${REMOTE_DIR}/${ZIEL}/pruefungen/" "${ZIEL}/pruefungen/" || true
fetch --include '*spdiff*.log' --include 'aufgaben_*.txt' --exclude '*' \
  "${REMOTE_HOST}:${REMOTE_DIR}/${ZIEL}/logs/" "${ZIEL}/logs/server_spdiff/" || true
fetch --include 'nachbarrose-t1-*.out' --exclude '*' "${REMOTE_HOST}:${REMOTE_DIR}/logs/" "${ZIEL}/logs/server_spdiff/slurm/" || true

PYTHONPATH="${PROJECT_DIR}:${PROJECT_DIR}/src" "${PROJECT_DIR}/.venv/bin/python" - "${ZIEL}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from model_comparison.thinning_run import CHECKPOINTS

folder = Path(sys.argv[1])
stamp = json.loads((folder / "lauf.json").read_text(encoding="utf-8"))
frozen = hashlib.sha256(Path(CHECKPOINTS["spdiff"]).read_bytes()).hexdigest()  # E1: SPDiff v1 eingefroren
done = sorted(path for path in (folder / "teile" / "spdiff").glob("szene_*.npz") if not path.name.endswith(".tmp.npz"))
bad = []
for path in done:
    meta = json.loads(str(np.load(path)["meta"]))
    if meta["stamp"] != stamp["stamp_id"] or meta["modell"] != "spdiff" or meta["checkpoint"]["sha256"] != frozen:
        bad.append(path.name)
print(f"lokal spdiff {len(done):3d} von {len(stamp['indizes'])} Szenen" + (f", FALSCH: {bad}" if bad else ", Stempel und Checkpoint gleich"))
if bad:
    sys.exit(1)
PY
if [[ -f "${ZIEL}/teile/spdiff/szene_0012.npz" ]]; then
  PYTHONPATH="${PROJECT_DIR}:${PROJECT_DIR}/src" "${PROJECT_DIR}/.venv/bin/python" -m model_comparison.server.rose_probe_check \
    --referenz "${REFERENZ}" --probe "${ZIEL}" --modell spdiff --szene 12 | tail -n 1
fi
