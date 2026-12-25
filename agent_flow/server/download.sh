#!/bin/bash
# Holt die Läufe einer oder mehrerer Reihen des Ego-Agenten vom Cluster nach outputs/agent_flow/<RUN_LABEL>/.
#   RUN_LABEL=ego_flow_20261203 bash agent_flow/server/download.sh
# Kopiert je Lauf config.json, manifest.json, metrics.jsonl und checkpoints/last.pt sowie die Job-Logs genau dieser
# Läufe; überschreibt nichts Lokales, was neuer ist (rsync --update). Am Ende steht je Lauf, wie viele Epochen fertig
# sind, und der letzte val-Stand (nur zur Beobachtung; ausgewertet wird last.pt).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow}"
: "${RUN_LABEL:?RUN_LABEL fehlt, zum Beispiel RUN_LABEL=ego_flow_20261203}"
CONTROL_SOCKET="/tmp/agent-flow-download-${USER}-$$"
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
  source_dir="${REMOTE_DIR}/outputs/agent_flow/${label}"
  target="${PROJECT_DIR}/outputs/agent_flow/${label}"
  echo
  echo "== ${label}"
  if ! ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" "test -d '${source_dir}'"; then
    echo "Auf dem Server gibt es ${source_dir} nicht." >&2
    continue
  fi
  mkdir -p "${target}/logs"
  rsync -az --update --stats -e "ssh -S ${CONTROL_SOCKET}" "${REMOTE_HOST}:${source_dir}/" "${target}/"
  filter=()
  for run in "${target}"/*/; do
    [[ -d "${run}" ]] || continue
    name="$(basename "${run}")"
    [[ "${name}" == "logs" ]] || filter+=(--include "agentflow-${name}-*.out")
  done
  if (( ${#filter[@]} )); then
    rsync -az --update -e "ssh -S ${CONTROL_SOCKET}" "${filter[@]}" --exclude '*' \
      "${REMOTE_HOST}:${REMOTE_DIR}/logs/" "${target}/logs/" || echo "Job-Logs nicht kopiert."
  fi
  "${LOCAL_PYTHON}" - "${target}" <<'PY'
import json
import sys
from pathlib import Path

for run in sorted(path for path in Path(sys.argv[1]).iterdir() if (path / "config.json").is_file()):
    try:
        epochs = json.loads((run / "config.json").read_text(encoding="utf-8"))["train"]["epochs"]
        rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line]
    except (OSError, ValueError, KeyError) as error:
        print(f"  {run.name}: noch keine Messzeilen ({error.__class__.__name__})")
        continue
    checked = [row for row in rows if row.get("val")]
    last = ""
    if checked:
        val = checked[-1]["val"]
        last = (f", val nach Epoche {checked[-1]['epoch'] + 1}: JADE_avg {val['JADE_avg_m']:.3f} m, "
                f"minJADE {val['minJADE_m']:.3f} m (K = {val['worlds']})")
    state = "fertig" if len(rows) >= epochs else "läuft noch oder abgebrochen"
    print(f"  {run.name}: {len(rows)}/{epochs} Epochen, {state}{last}")
PY
done
