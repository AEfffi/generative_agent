#!/bin/bash
# Holt eine Reihe des Ego-MoFlow vom Cluster nach outputs/ego_moflow/<RUN_LABEL>/.
#   RUN_LABEL=ego_moflow_20261205 bash ego_moflow/server/download.sh
#   TABLES=1 RUN_LABEL=… bash ego_moflow/server/download.sh      # auch teacher_tables.pt (etwa 110 MB)
# Kopiert je Lauf config.json, manifest.json, metrics.jsonl, z_probe.json und alle Checkpoints (last.pt, epoch_XXX.pt,
# score_last.pt) sowie die Job-Logs dieser Reihe; überschreibt nichts Lokales, was neuer ist (rsync --update).
# Am Ende steht je Lauf der Stand und das letzte val-Log (nur zur Beobachtung; ausgewertet wird last.pt).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow}"
: "${RUN_LABEL:?RUN_LABEL fehlt, zum Beispiel RUN_LABEL=ego_moflow_20261205}"
[[ "${RUN_LABEL}" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "RUN_LABEL nur aus Buchstaben, Ziffern, _ . -" >&2; exit 2; }
TABLES="${TABLES:-0}"
CONTROL_SOCKET="/tmp/ego-moflow-download-${USER}-$$"
LOCAL_PYTHON="${PROJECT_DIR}/.venv/bin/python"
[[ -x "${LOCAL_PYTHON}" ]] || LOCAL_PYTHON="python3"

close_connection() {
  ssh -S "${CONTROL_SOCKET}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true
  rm -f "${CONTROL_SOCKET}"
}
trap close_connection EXIT

echo "SSH-Verbindung zu ${REMOTE_HOST} öffnen ..."
echo "Hinweis: Bei der Passworteingabe werden keine Zeichen angezeigt."
ssh -M -S "${CONTROL_SOCKET}" -o ControlPersist=600 -fnNT "${REMOTE_HOST}"

source_dir="${REMOTE_DIR}/outputs/ego_moflow/${RUN_LABEL}"
target="${PROJECT_DIR}/outputs/ego_moflow/${RUN_LABEL}"
if ! ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" "test -d '${source_dir}'"; then
  echo "Auf dem Server gibt es ${source_dir} nicht." >&2
  exit 1
fi
mkdir -p "${target}/logs"
exclude=(--exclude '*.tmp')
[[ "${TABLES}" == "1" ]] || exclude+=(--exclude 'teacher_tables.pt')
rsync -az --update --stats "${exclude[@]}" -e "ssh -S ${CONTROL_SOCKET}" "${REMOTE_HOST}:${source_dir}/" "${target}/"
rsync -az --update -e "ssh -S ${CONTROL_SOCKET}" --include "egomf-*-${RUN_LABEL}-s*.out" --exclude '*' \
  "${REMOTE_HOST}:${REMOTE_DIR}/logs/" "${target}/logs/" || echo "Job-Logs nicht kopiert."

"${LOCAL_PYTHON}" - "${target}" <<'PY'
import json
import sys
from pathlib import Path

for run in sorted(path for path in Path(sys.argv[1]).iterdir() if (path / "config.json").is_file()):
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    epochs = config["train"]["epochs"]
    metrics = run / "metrics.jsonl"
    rows = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines() if line] if metrics.is_file() else []
    done = [row for row in rows if row.get("stufe", "student" if "chamfer_m" in row else "teacher") != "kopf"]
    heads = [row for row in rows if row.get("stufe") == "kopf"]
    checked = [row for row in rows if row.get("val")]
    text = f"  {run.name}: {done[-1]['epoch'] if done else 0}/{epochs} Epochen"
    if heads:
        text += f", Kopf {heads[-1]['epoch']}/{config['train'].get('score_epochs', '?')}"
    if checked:
        val = checked[-1]["val"]
        text += (f"; letztes val: top-1 {val['top1_cm']:.2f} cm, min-of-20 {val['min_of_20_cm']:.2f} cm, "
                 f"K_eff gewählt {val['k_eff_gewaehlt']:.2f}")
        if "k_eff_gewinner" in val:
            text += f" / gewinnend {val['k_eff_gewinner']:.2f}"
        if "chamfer_teacher_cm" in val:
            text += f", Chamfer zum Teacher {val['chamfer_teacher_cm']:.2f} cm"
    if (run / "z_probe.json").is_file():
        text += "; z-Probe da"
    print(text)
PY
