#!/bin/bash
# Holt die Baselines vom Cluster nach outputs/moflow_baseline/<RUN_LABEL>/: je Lauf die Checkpoints best und last,
# Einstellungen, Protokolle und Job-Logs. Zwischenstände, gezogene Zukünfte und Tensorboard bleiben auf dem Server.
#   bash moflow_baseline/server/download.sh
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow_baseline}"
RUN_LABEL="${RUN_LABEL:-bi2009_20261226}"
[[ "${RUN_LABEL}" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "RUN_LABEL nur aus Buchstaben, Ziffern, _ . -" >&2; exit 2; }
CONTROL_SOCKET="$(mktemp -u /tmp/moflow-baseline-ssh.XXXXXXXX)"
close_connection() {
  ssh -S "${CONTROL_SOCKET}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true
  rm -f "${CONTROL_SOCKET}"
}
trap close_connection EXIT

echo "SSH-Verbindung zu ${REMOTE_HOST} öffnen ..."
echo "Hinweis: Bei der Passworteingabe werden keine Zeichen angezeigt."
ssh -M -S "${CONTROL_SOCKET}" -o ControlPersist=600 -fnNT "${REMOTE_HOST}"

TARGET="${PROJECT_DIR}/outputs/moflow_baseline/${RUN_LABEL}"
mkdir -p "${TARGET}/logs"
ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" "squeue -u \"\${USER}\" -o '%.10i %.28j %.8T %.10M %R'" || true
rsync -az --update --exclude 'samples/' --exclude 'tb/' --exclude 'tb_eval/' --exclude 'checkpoint_epoch_*' \
  -e "ssh -S ${CONTROL_SOCKET}" "${REMOTE_HOST}:${REMOTE_DIR}/outputs/moflow_baseline/${RUN_LABEL}/" "${TARGET}/"
rsync -az --update -e "ssh -S ${CONTROL_SOCKET}" --include 'moflow-base-*.out' --exclude '*' \
  "${REMOTE_HOST}:${REMOTE_DIR}/logs/" "${TARGET}/logs/"
for file in upload_manifest.sha256 upload_info.txt jobs.txt; do
  rsync -az -e "ssh -S ${CONTROL_SOCKET}" "${REMOTE_HOST}:${REMOTE_DIR}/${file}" "${TARGET}/" || echo "${file} fehlt noch."
done

echo
for run in "${TARGET}"/*_seed*; do
  [[ -d "${run}" ]] || continue
  for phase in teacher student; do
    log="$(ls "${run}/${phase}"/*/log/log.txt 2>/dev/null | head -1 || true)"
    if [[ -z "${log}" ]]; then
      echo "$(basename "${run}") ${phase}: noch nicht begonnen"
      continue
    fi
    done="läuft noch oder abgebrochen"
    ls "${run}/${phase}"/*/models/checkpoint_last.pt >/dev/null 2>&1 && done="fertig"
    epochs="$(grep -c 'Start recording validation set' "${log}" || true)"
    best="$(grep 'Current best ADE_MIN' "${log}" | tail -1 | sed 's/.*: //' || true)"
    echo "$(basename "${run}") ${phase}: ${done}, ${epochs} Epochen, bester minADE auf val ${best:-noch keiner} m"
  done
done
