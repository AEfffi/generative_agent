#!/bin/bash
# Holt die Läufe einer oder mehrerer Reihen vom Cluster nach outputs/agent_based_pedestrians/<RUN_LABEL>/.
#   RUN_LABEL=schritt_20261114 bash agent_based_pedestrians/server/download.sh
#   RUN_LABEL="schritt_20261114 reihe_20261114" bash agent_based_pedestrians/server/download.sh
# Kopiert je Lauf Konfiguration, Manifest, metrics.jsonl, best.pt und last.pt sowie die Job-Logs genau dieser
# Läufe; überschreibt nichts Lokales, was neuer ist (rsync --update). Eine SSH-Verbindung für alles: Das Passwort
# wird einmal abgefragt. Am Ende steht je Lauf, wie viele Epochen fertig sind.
# Nur Optionen, die auch das rsync von macOS (openrsync) kennt.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow}"
: "${RUN_LABEL:?RUN_LABEL fehlt, zum Beispiel RUN_LABEL=schritt_20261114}"
CONTROL_SOCKET="/tmp/agent-ped-download-${USER}-$$"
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

for label in ${RUN_LABEL}; do
  source_dir="${REMOTE_DIR}/outputs/agent_based_pedestrians/${label}"
  target="${PROJECT_DIR}/outputs/agent_based_pedestrians/${label}"
  echo
  echo "== ${label}"
  if ! ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" "test -d '${source_dir}'"; then
    echo "Auf dem Server gibt es ${source_dir} nicht." >&2
    continue
  fi
  mkdir -p "${target}/logs"
  rsync -az --update --stats -e "ssh -S ${CONTROL_SOCKET}" "${REMOTE_HOST}:${source_dir}/" "${target}/"
  filter=()  # Job-Logs nur der Läufe dieser Reihe: agent-<Lauf>-<Job>.out
  for run in "${target}"/*/; do
    [[ -d "${run}" ]] || continue
    name="$(basename "${run}")"
    [[ "${name}" == "logs" ]] || filter+=(--include "agent-${name}-*.out")
  done
  if (( ${#filter[@]} )); then
    rsync -az --update -e "ssh -S ${CONTROL_SOCKET}" "${filter[@]}" --exclude '*' \
      "${REMOTE_HOST}:${REMOTE_DIR}/logs/" "${target}/logs/" || echo "Job-Logs nicht kopiert."
  fi
  "${LOCAL_PYTHON}" - "${target}" <<'PY'
import json
import sys
from pathlib import Path

# Nur Laufordner (mit config.json); lokale Ordner wie auswertung/ oder eingaben/ gehören nicht in den Bericht.
for run in sorted(path for path in Path(sys.argv[1]).iterdir() if (path / "config.json").is_file()):
    try:
        epochs = json.loads((run / "config.json").read_text(encoding="utf-8"))["train"]["epochs"]
        lines = (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
    except (OSError, ValueError, KeyError) as error:
        print(f"  {run.name}: noch keine Messzeilen ({error.__class__.__name__})")
        continue
    checked = [row["val"]["JADE_m"] for row in rows if row.get("val")]
    best = f", bester val JADE {min(checked):.3f} m" if checked else ""
    state = "fertig" if len(rows) >= epochs else "läuft noch oder abgebrochen"
    print(f"  {run.name}: {len(rows)}/{epochs} Epochen, {state}{best}")
PY
done
