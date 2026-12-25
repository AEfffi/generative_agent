#!/bin/bash
# Laufstempel von Auftrag 4 schreiben (oder prüfen) und ausgeben, eine Zeile je Lauf: "lauf_<modell>_<satz> <stempel>".
#
#   bash model_comparison/server/kreis_stempel.sh PYTHON AUSGABEORDNER GLEICHZEITIG [weitere Argumente]
#
# Die Läufe stehen in kreis_laeufe.txt daneben. GLEICHZEITIG 1: alle Läufe parallel (im Job, lokal), 0: einer nach
# dem anderen (Anmeldeknoten des Clusters). Weitere Argumente gehen an closed_loop_run (nur für Probeläufe, etwa
# --max-szenen 4). Liegt ein Stempel mit anderem Inhalt schon im Ordner, bricht closed_loop_run ab und hier mit ihm.
# Muss im Projektordner aufgerufen werden, PYTHONPATH zeigt auf diesen Ordner und src.
set -eo pipefail
[[ $# -ge 3 ]] || { echo "Aufruf: kreis_stempel.sh PYTHON AUSGABEORDNER GLEICHZEITIG [Argumente]" >&2; exit 2; }
PYTHON=$1
ZIEL=$2
GLEICHZEITIG=$3
shift 3
[[ "${GLEICHZEITIG}" =~ ^[01]$ ]] || { echo "GLEICHZEITIG muss 0 oder 1 sein" >&2; exit 2; }
LISTE="$(cd "$(dirname "$0")" && pwd)/kreis_laeufe.txt"
LOGS="$(mktemp -d)"
trap 'rm -rf "${LOGS}"' EXIT

ANZAHL=0
PIDS=()
while read -r modell satz jede teile; do
  [[ -z "${modell}" || "${modell}" == \#* ]] && continue
  ANZAHL=$((ANZAHL + 1))
  log="${LOGS}/${ANZAHL}.log"
  if [[ "${GLEICHZEITIG}" == 1 ]]; then
    "${PYTHON}" -m model_comparison.closed_loop_run --modell "${modell}" --satz "${satz}" --jede "${jede}" \
      --output-dir "${ZIEL}" --nur-stempel "$@" > "${log}" 2>&1 &
    PIDS+=($!)
  elif ! "${PYTHON}" -m model_comparison.closed_loop_run --modell "${modell}" --satz "${satz}" --jede "${jede}" \
      --output-dir "${ZIEL}" --nur-stempel "$@" > "${log}" 2>&1; then
    echo "Stempel ${modell} ${satz} fehlgeschlagen:" >&2
    tail -n 15 "${log}" >&2
    exit 1
  fi
done < "${LISTE}"
FEHLER=0
for pid in ${PIDS[@]+"${PIDS[@]}"}; do
  wait "${pid}" || FEHLER=1
done
GEFUNDEN="$(sed -n 's/^\(lauf_[a-z0-9_]*\)\.json: Stempel \([0-9a-f]\{16\}\) .*/\1 \2/p' "${LOGS}"/*.log | sort)"
if [[ "${FEHLER}" != 0 ]] || [[ "$(printf '%s\n' "${GEFUNDEN}" | grep -c .)" != "${ANZAHL}" ]]; then
  echo "Nicht alle ${ANZAHL} Stempel geschrieben:" >&2
  tail -n 15 "${LOGS}"/*.log >&2
  exit 1
fi
printf '%s\n' "${GEFUNDEN}"
