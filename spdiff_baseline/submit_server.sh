#!/bin/bash
# Lädt ausschließlich spdiff_baseline/ auf den Cluster und reicht den Job ein.
# Teacher/Student, Social-GRU und alle vorhandenen Quelldateien, Daten und
# Checkpoints bleiben unberührt: Nur dieser Paketordner wird geschrieben, die
# Ergebnisse landen in outputs/spdiff_baseline/<RUN_NAME>.
#
#   bash spdiff_baseline/submit_server.sh pilot     # zuerst: Zeitmessung + erste Lernkurve (35 min Training)
#   bash spdiff_baseline/submit_server.sh full      # regulärer Lauf, danach Dreiervergleich auf Val
#   bash spdiff_baseline/submit_server.sh resume    # full nach Zeitlimit fortsetzen
#   bash spdiff_baseline/submit_server.sh analysis  # nur Auswertung des Best-Checkpoints
#   bash spdiff_baseline/submit_server.sh smoke     # nur Technik prüfen (4 Updates)
#
# Optionen als Umgebungsvariablen: SEED, RUN_NAME, PROFILE (nur resume/analysis),
# CONFIG (z. B. spdiff_baseline/config_v2.yaml; leer = config.yaml wie bisher; mit
# CONFIG ist RUN_NAME Pflicht, und resume braucht dieselbe CONFIG),
# FINAL_TEST=1 (zusätzlich Test), MAX_MINUTES, UPDATE_SOURCES=1, GRU_CHECKPOINT,
# MOFLOW_CHECKPOINT (relativ zum Serverprojekt), MOFLOW_KIND=student|teacher,
# DATA_DIR und DATA_SUBSET (Standard data/interim/moflow_bi2009 und bi2009; andere
# Daten vorher mit scripts/prepare_dataset.py bauen und auf den Server hochladen).
# Das Passwort wird einmal abgefragt.
set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow}"
REMOTE_ENV="${MOFLOW_ENV_DIR:-/work/benutzer/moflow-env}"
REMOTE_PYTHON="${REMOTE_ENV}/bin/python"
MODE="${1:-pilot}"
SEED="${SEED:-42}"
FINAL_TEST="${FINAL_TEST:-0}"
UPDATE_SOURCES="${UPDATE_SOURCES:-0}"
MAX_MINUTES="${MAX_MINUTES:-}"
GRU_CHECKPOINT="${GRU_CHECKPOINT:-}"
MOFLOW_CHECKPOINT="${MOFLOW_CHECKPOINT:-}"
MOFLOW_KIND="${MOFLOW_KIND:-student}"
DATA_DIR="${DATA_DIR:-data/interim/moflow_bi2009}"
DATA_SUBSET="${DATA_SUBSET:-bi2009}"
CONFIG="${CONFIG:-}"
RESUME=0
ANALYSIS_ONLY=0
EVAL_PARTIAL=0

if [[ ! "${REMOTE_HOST}" =~ ^[A-Za-z0-9_.@-]+$ ]] ||
   [[ ! "${REMOTE_DIR}" =~ ^/[A-Za-z0-9_./-]+$ ]] ||
   [[ ! "${REMOTE_ENV}" =~ ^/[A-Za-z0-9_./-]+$ ]] ||
   [[ ! "${SEED}" =~ ^[0-9]+$ ]] ||
   [[ ! "${FINAL_TEST}" =~ ^[01]$ ]] ||
   [[ ! "${UPDATE_SOURCES}" =~ ^[01]$ ]] ||
   [[ -n "${MAX_MINUTES}" && ! "${MAX_MINUTES}" =~ ^[0-9]+$ ]] ||
   [[ -n "${GRU_CHECKPOINT}" && ! "${GRU_CHECKPOINT}" =~ ^[A-Za-z0-9_./-]+$ ]] ||
   [[ -n "${MOFLOW_CHECKPOINT}" && ! "${MOFLOW_CHECKPOINT}" =~ ^[A-Za-z0-9_./-]+$ ]] ||
   [[ ! "${MOFLOW_KIND}" =~ ^(student|teacher)$ ]] ||
   [[ ! "${DATA_DIR}" =~ ^[A-Za-z0-9_./-]+$ ]] ||
   [[ ! "${DATA_SUBSET}" =~ ^[A-Za-z0-9_]+$ ]] ||
   [[ -n "${CONFIG}" && ! "${CONFIG}" =~ ^spdiff_baseline/[A-Za-z0-9_.-]+\.yaml$ ]]; then
  echo "Ungültiger Host, Serverpfad, Seed, Flag, Minutenwert, Checkpointpfad, MOFLOW_KIND, DATA_DIR, DATA_SUBSET oder CONFIG." >&2
  exit 2
fi
if [ -n "${CONFIG}" ]; then
  [ -f "${PROJECT_DIR}/${CONFIG}" ] || { echo "CONFIG nicht gefunden: ${CONFIG}" >&2; exit 2; }
  # Eigene Konfiguration nie unter dem Standardnamen eines config.yaml-Laufs ablegen.
  [ -n "${RUN_NAME:-}" ] || { echo "Mit CONFIG bitte RUN_NAME angeben (z. B. v2a_full_seed42)." >&2; exit 2; }
fi
case "${MODE}" in
  smoke|pilot) PROFILE="${MODE}"; EVAL_PARTIAL=1 ;;   # Pilot/Smoke enden absichtlich am Zeitlimit
  full) PROFILE=full ;;
  resume) PROFILE="${PROFILE:-full}"; RESUME=1 ;;
  analysis) PROFILE="${PROFILE:-full}"; ANALYSIS_ONLY=1 ;;
  *) echo "Verwendung: bash spdiff_baseline/submit_server.sh [smoke|pilot|full|resume|analysis]" >&2; exit 2 ;;
esac
case "${PROFILE}" in smoke|pilot|full) ;; *) echo "Ungültiges PROFILE" >&2; exit 2 ;; esac
RUN_NAME="${RUN_NAME:-${PROFILE}_seed${SEED}}"
[[ "${RUN_NAME}" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Ungültiger RUN_NAME" >&2; exit 2; }

CONTROL_SOCKET="$(mktemp -u /tmp/moflow-spdiff-ssh.XXXXXXXX)"
VERIFY_SCRIPT="$(mktemp /tmp/moflow-spdiff-verify.XXXXXXXX)"
close_connection() {
  ssh -S "${CONTROL_SOCKET}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true
  rm -f "${CONTROL_SOCKET}" "${VERIFY_SCRIPT}"
}
trap close_connection EXIT
cd "${PROJECT_DIR}"

# Lokale Tests zuerst, falls die lokale Umgebung vorhanden ist (wenige Sekunden).
if [ -x .venv/bin/python ]; then
  .venv/bin/python -m pytest spdiff_baseline/tests -q -p no:cacheprovider
fi

# Prüfskript: vergleicht den Serverordner Datei für Datei (SHA-256) mit dem lokalen Stand.
python3 - "${SCRIPT_DIR}" > "${VERIFY_SCRIPT}" <<'PY'
import hashlib
import pathlib
import sys
root = pathlib.Path(sys.argv[1])
extensions = {'.py', '.yaml', '.md', '.sh', '.job'}
skip = {'__pycache__', '.pytest_cache'}
expected = {
    path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in sorted(root.rglob('*'))
    if path.is_file() and path.suffix in extensions and not any(part in skip for part in path.parts)
}
print('import hashlib, pathlib, sys')
print('expected = ' + repr(expected))
print("root = pathlib.Path('spdiff_baseline')")
print("remote = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and p.suffix in {'.py', '.yaml', '.md', '.sh', '.job'} and not any(part in {'__pycache__', '.pytest_cache'} for part in p.parts)}")
print("if not remote: print('ABSENT'); sys.exit(0)")
print("bad = sorted(name for name in expected if remote.get(name) != expected[name])")
print("extra = sorted(name for name in remote if name not in expected)")
print("print('SAME' if not (bad or extra) else 'DIFFERENT ' + repr(bad + extra))")
PY

ssh -M -S "${CONTROL_SOCKET}" -o ControlPersist=240 -fnNT "${REMOTE_HOST}"
ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" \
  "test -d '${REMOTE_DIR}/simple_social_step' && test -d '${REMOTE_DIR}/moflow_official' && test -x '${REMOTE_PYTHON}' && mkdir -p '${REMOTE_DIR}/spdiff_baseline' '${REMOTE_DIR}/logs'"

# Vorhandenen Serverstand nie stillschweigend ersetzen: Ein späteres Fortsetzen prüft die
# Quellcode-Hashes des Laufs und verweigert sich nach einer Änderung.
STATE="$(ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" "cd '${REMOTE_DIR}' && '${REMOTE_PYTHON}' -" < "${VERIFY_SCRIPT}")"
echo "Serverstand spdiff_baseline: ${STATE}"
if [[ "${STATE}" == DIFFERENT* ]] && [ "${UPDATE_SOURCES}" != 1 ]; then
  echo "Der Serverordner weicht vom lokalen Stand ab; nichts wurde ersetzt." >&2
  echo "Bewusst aktualisieren: UPDATE_SOURCES=1 (ein früherer Lauf lässt sich danach nicht mehr fortsetzen)." >&2
  exit 1
fi
rsync -av -e "ssh -S ${CONTROL_SOCKET}" \
  --exclude '__pycache__/' --exclude '.pytest_cache/' \
  --include '*/' --include '*.py' --include '*.yaml' --include '*.md' --include '*.sh' --include '*.job' --exclude '*' \
  "${SCRIPT_DIR}/" "${REMOTE_HOST}:${REMOTE_DIR}/spdiff_baseline/"
STATE="$(ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" "cd '${REMOTE_DIR}' && '${REMOTE_PYTHON}' -" < "${VERIFY_SCRIPT}")"
[ "${STATE}" = SAME ] || { echo "Serverstand nach dem Upload nicht identisch: ${STATE}" >&2; exit 1; }
echo "spdiff_baseline: SHA-256 stimmt für alle Dateien überein."
ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" \
  "cd '${REMOTE_DIR}' && bash -n spdiff_baseline/cluster.job && bash -n spdiff_baseline/submit_server.sh && PYTHONDONTWRITEBYTECODE=1 '${REMOTE_PYTHON}' -m pytest spdiff_baseline/tests -q -p no:cacheprovider"

# Daten prüfen, bevor etwas eingereicht wird: Dieses Skript lädt keine Daten hoch.
ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" "test -f '${REMOTE_DIR}/${DATA_DIR}/original/${DATA_SUBSET}/${DATA_SUBSET}_train.pkl'" || {
  echo "Daten fehlen auf dem Server: ${DATA_DIR} (Subset ${DATA_SUBSET}). Zuerst hochladen, z. B.:" >&2
  echo "  rsync -av ${DATA_DIR}/ ${REMOTE_HOST}:${REMOTE_DIR}/${DATA_DIR}/" >&2
  exit 1
}

# Laufnamen prüfen, bevor etwas eingereicht wird.
if [ "${RESUME}" = 1 ] || [ "${ANALYSIS_ONLY}" = 1 ]; then
  checkpoint=checkpoint_last.pt
  if [ "${ANALYSIS_ONLY}" = 1 ]; then checkpoint=checkpoint_best.pt; fi
  ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" "test -f '${REMOTE_DIR}/outputs/spdiff_baseline/${RUN_NAME}/${checkpoint}'" || {
    echo "Lauf ${RUN_NAME} hat auf dem Server keine ${checkpoint}." >&2
    exit 1
  }
else
  ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" "test ! -e '${REMOTE_DIR}/outputs/spdiff_baseline/${RUN_NAME}'" || {
    echo "Lauf ${RUN_NAME} existiert bereits. RUN_NAME ändern oder resume wählen." >&2
    exit 1
  }
fi
EXPORTS="ALL,MOFLOW_REMOTE_DIR='${REMOTE_DIR}',MOFLOW_ENV_DIR='${REMOTE_ENV}',PROFILE='${PROFILE}',RUN_NAME='${RUN_NAME}',SEED='${SEED}',RESUME='${RESUME}',ANALYSIS_ONLY='${ANALYSIS_ONLY}',FINAL_TEST='${FINAL_TEST}',EVAL_PARTIAL='${EVAL_PARTIAL}',MOFLOW_KIND='${MOFLOW_KIND}',DATA_DIR='${DATA_DIR}',DATA_SUBSET='${DATA_SUBSET}'"
if [ -n "${MAX_MINUTES}" ]; then EXPORTS="${EXPORTS},MAX_MINUTES='${MAX_MINUTES}'"; fi
if [ -n "${GRU_CHECKPOINT}" ]; then EXPORTS="${EXPORTS},GRU_CHECKPOINT='${GRU_CHECKPOINT}'"; fi
if [ -n "${MOFLOW_CHECKPOINT}" ]; then EXPORTS="${EXPORTS},MOFLOW_CHECKPOINT='${MOFLOW_CHECKPOINT}'"; fi
if [ -n "${CONFIG}" ]; then EXPORTS="${EXPORTS},CONFIG='${CONFIG}'"; fi
echo "Einreichen: ${RUN_NAME} (Profil ${PROFILE}, Seed ${SEED}, Konfiguration ${CONFIG:-spdiff_baseline/config.yaml}, RESUME=${RESUME}, ANALYSIS_ONLY=${ANALYSIS_ONLY}, FINAL_TEST=${FINAL_TEST})"
ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" \
  "cd '${REMOTE_DIR}' && sbatch --export=${EXPORTS} spdiff_baseline/cluster.job"
echo "Status:  ssh ${REMOTE_HOST} squeue -u ${REMOTE_HOST%%@*}"
echo "Log:     ${REMOTE_DIR}/logs/spdiff-baseline-JOBID.out"
echo "Holen:   bash spdiff_baseline/download_results.sh ${RUN_NAME}"
