#!/bin/bash
# Lädt ego_moflow auf den Cluster, prüft Code, Daten und Tests dort und reicht den Ego-Teacher und den
# Student-Folgejob ein (der Student startet erst, wenn der Teacher erfolgreich fertig ist).
#
#   CHECK_ONLY=1 bash ego_moflow/server/submit.sh                    # nur hochladen und prüfen, nichts einreichen
#   bash ego_moflow/server/submit.sh                                  # Teacher + Student-Folgejob, Seed 42
#   RESUME=1 RUN_LABEL=<Reihe> bash ego_moflow/server/submit.sh       # nach Zeitlimit/Abbruch: Unfertiges fortsetzen
#
# Einstellbar über Umgebungsvariablen (Standard = Bauplan docs/Gemini_Rueckfrage_Ego_MoFlow_2026-12-05.md mit den
# Entscheidungen in docs/gemini_einarbeitung_2026-11-25/vorschlaege/2026-12-05_rueckmeldung_ego_moflow.md, Abschnitt 7):
#   RUN_LABEL        Ordner unter outputs/ego_moflow/ (Standard ego_moflow_<Datum>)
#   SEED 42   TEACHER_EPOCHS 50   STUDENT_EPOCHS 50   SCORE_EPOCHS 20   CLS_WEIGHT 0.02   NUM_TO_GEN 4
#   TEACHER_EXTRA_ARGS / STUDENT_EXTRA_ARGS   weitere Schalter, unverändert durchgereicht
#   DEVICE cuda   GPU_GRES (leer = wie im Job: gpu:1,gpu_mem:12G,ccc:75)   TIME (leer = wie im Job: 24 h)
#   RESUME 0      1 = vorhandene Läufe fortsetzen statt abbrechen (Fertiges wird nicht neu eingereicht)
#
# moflow_official: Je Reihe eine eingefrorene Kopie des lokalen Stands unter ego_moflow_runtime/<RUN_LABEL>/ (wie
# moflow_objectives seit 26.11.); die Jobs lesen nur diese. Die gemeinsame Kopie moflow_objectives_runtime/moflow_official
# und laufende Jobs anderer Versuche berührt das nicht. Aus einer Kopie, aus der schon Jobs eingereicht wurden
# (jobs.txt), wird nie neu geschrieben; mit RESUME=1 wird sie nur gegen den lokalen Stand geprüft (Prüfsummen).
# agent_flow und agent_based_pedestrians (nur importiert) werden mit hochgeladen; Abweichungen werden vorher angezeigt.
# Ein Lauf, dessen Job noch wartet oder läuft, wird nie doppelt eingereicht. Die SSH-Verbindung fragt einmal nach dem
# Passwort.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow}"
REMOTE_PYTHON="${MOFLOW_REMOTE_PYTHON:-/work/benutzer/moflow-env/bin/python}"
RUN_LABEL="${RUN_LABEL:-ego_moflow_$(date +%Y%m%d)}"
SEED="${SEED:-42}"
TEACHER_EPOCHS="${TEACHER_EPOCHS:-50}"
STUDENT_EPOCHS="${STUDENT_EPOCHS:-50}"
SCORE_EPOCHS="${SCORE_EPOCHS:-20}"
CLS_WEIGHT="${CLS_WEIGHT:-0.02}"
NUM_TO_GEN="${NUM_TO_GEN:-4}"
TEACHER_EXTRA_ARGS="${TEACHER_EXTRA_ARGS:-}"
STUDENT_EXTRA_ARGS="${STUDENT_EXTRA_ARGS:-}"
DEVICE="${DEVICE:-cuda}"
GPU_GRES="${GPU_GRES:-}"
TIME="${TIME:-}"
CHECK_ONLY="${CHECK_ONLY:-0}"
RESUME="${RESUME:-0}"
CONTROL_SOCKET="/tmp/ego-moflow-${USER}-$$"
LOCAL_PYTHON="${PROJECT_DIR}/.venv/bin/python"
[[ -x "${LOCAL_PYTHON}" ]] || LOCAL_PYTHON="python3"

[[ "${RUN_LABEL}" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "RUN_LABEL nur aus Buchstaben, Ziffern, _ . -" >&2; exit 2; }
for value in "${SEED}" "${TEACHER_EPOCHS}" "${STUDENT_EPOCHS}" "${SCORE_EPOCHS}" "${NUM_TO_GEN}"; do
  [[ "${value}" =~ ^[0-9]+$ ]] || { echo "Keine ganze Zahl: ${value}" >&2; exit 2; }
done
[[ "${CLS_WEIGHT}" =~ ^[0-9.]+(e-?[0-9]+)?$ ]] || { echo "CLS_WEIGHT ist keine Zahl: ${CLS_WEIGHT}" >&2; exit 2; }
for value in "${TEACHER_EXTRA_ARGS}" "${STUDENT_EXTRA_ARGS}"; do
  [[ "${value}" != *","* && "${value}" != *"'"* ]] || { echo "EXTRA_ARGS ohne Komma und Hochkomma" >&2; exit 2; }
done

TEACHER_DIR="outputs/ego_moflow/${RUN_LABEL}/teacher_seed${SEED}"
STUDENT_DIR="outputs/ego_moflow/${RUN_LABEL}/student_seed${SEED}"
TEACHER_NAME="egomf-T-${RUN_LABEL}-s${SEED}"
STUDENT_NAME="egomf-S-${RUN_LABEL}-s${SEED}"

cd "${PROJECT_DIR}"
echo "Lokale Prüfung: eingefrorener Code unverändert, Tests, Schalter ..."
if git rev-parse --git-dir >/dev/null 2>&1; then
  git diff --quiet HEAD -- agent_based_pedestrians moflow_official moflow_objectives/__init__.py \
    || { echo "agent_based_pedestrians, moflow_official oder moflow_objectives/__init__.py weichen vom Commit ab; erst klären." >&2; exit 1; }
fi
"${LOCAL_PYTHON}" -m pytest -q -p no:cacheprovider -p no:warnings ego_moflow/tests
# shellcheck disable=SC2086
"${LOCAL_PYTHON}" -m ego_moflow.train_teacher --help >/dev/null
"${LOCAL_PYTHON}" - "${TEACHER_EXTRA_ARGS}" "${STUDENT_EXTRA_ARGS}" <<'PY'
import shlex, sys
from ego_moflow.train_student import parse_args as student
from ego_moflow.train_teacher import parse_args as teacher
teacher(["--run-dir", "x", *shlex.split(sys.argv[1])])
student(["--teacher", "t", "--run-dir", "x", *shlex.split(sys.argv[2])])
PY
MOFLOW_FILES="$("${LOCAL_PYTHON}" -m ego_moflow.training --moflow-files | tr '\n' ' ')"
LOCAL_SUMS="$(cd moflow_official && shasum -a 256 ${MOFLOW_FILES} | awk '{print $1 "  " $2}')"
LOCAL_INIT_SUM="$(shasum -a 256 moflow_objectives/__init__.py | awk '{print $1}')"

close_connection() {
  ssh -S "${CONTROL_SOCKET}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true
  rm -f "${CONTROL_SOCKET}"
}
trap close_connection EXIT

echo "SSH-Verbindung zu ${REMOTE_HOST} öffnen ..."
echo "Hinweis: Bei der Passworteingabe werden keine Zeichen angezeigt."
ssh -M -S "${CONTROL_SOCKET}" -o ControlPersist=600 -fnNT "${REMOTE_HOST}"
remote() { ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" "$@"; }

echo "Cluster prüfen: Projektordner, Umgebung, Slurm, Daten ..."
remote "test -d '${REMOTE_DIR}' && test -x '${REMOTE_PYTHON}' && command -v sbatch >/dev/null && \
  test -f '${REMOTE_DIR}/data/interim/moflow_bi2009/original/bi2009/bi2009_train.pkl' && \
  test -f '${REMOTE_DIR}/data/interim/moflow_bi2009/original/bi2009/bi2009_val.pkl' && \
  test -f '${REMOTE_DIR}/moflow_objectives/__init__.py'"

CODE_RUNTIME="ego_moflow_runtime/${RUN_LABEL}"
RUNTIME="${REMOTE_DIR}/${CODE_RUNTIME}/moflow_official"
if remote "test -e '${REMOTE_DIR}/${CODE_RUNTIME}/jobs.txt'"; then
  if [[ "${RESUME}" != "1" ]]; then
    echo "Aus ${CODE_RUNTIME} wurden schon Jobs eingereicht; RESUME=1 setzt fort, sonst anderen RUN_LABEL wählen." >&2
    exit 1
  fi
  echo "moflow_official: vorhandene Kopie der Reihe (${CODE_RUNTIME}) wird weiterbenutzt, nicht neu geschrieben."
else
  echo "moflow_official: eingefrorene Kopie des lokalen Stands nach ${CODE_RUNTIME} hochladen ..."
  remote "mkdir -p '${RUNTIME}'"
  rsync -az --checksum --delete --exclude '__pycache__/' --exclude '*.pyc' --exclude 'images/' \
    -e "ssh -S ${CONTROL_SOCKET}" ./moflow_official/ "${REMOTE_HOST}:${RUNTIME}/"
fi
echo "Prüfsummen der benötigten Dateien von moflow_official vergleichen (lokal gegen ${CODE_RUNTIME}) ..."
REMOTE_SUMS="$(remote "cd '${RUNTIME}' && sha256sum ${MOFLOW_FILES}" | awk '{print $1 "  " $2}')" \
  || { echo "In ${CODE_RUNTIME} fehlen Dateien von moflow_official." >&2; exit 1; }
if [[ "${LOCAL_SUMS}" != "${REMOTE_SUMS}" ]]; then
  echo "moflow_official weicht ab (links lokal, rechts ${CODE_RUNTIME}); nichts eingereicht:" >&2
  diff <(echo "${LOCAL_SUMS}") <(echo "${REMOTE_SUMS}") >&2 || true
  exit 1
fi
REMOTE_INIT_SUM="$(remote "sha256sum '${REMOTE_DIR}/moflow_objectives/__init__.py'" | awk '{print $1}')"
[[ "${LOCAL_INIT_SUM}" == "${REMOTE_INIT_SUM}" ]] \
  || { echo "moflow_objectives/__init__.py weicht auf dem Server ab; nichts eingereicht." >&2; exit 1; }
echo "  gleich."

QUEUED="$(remote "squeue -u \$USER -h -o '%j'")"
for name in "${TEACHER_NAME}" "${STUDENT_NAME}"; do
  if grep -Eqx "[[:space:]]*${name}[[:space:]]*" <<<"${QUEUED}"; then
    echo "Job ${name} wartet oder läuft schon (squeue); nichts eingereicht." >&2
    exit 1
  fi
done

echo "Eingefrorene Pakete auf dem Server mit dem lokalen Stand vergleichen ..."
remote "mkdir -p '${REMOTE_DIR}/ego_moflow' '${REMOTE_DIR}/agent_flow' '${REMOTE_DIR}/agent_based_pedestrians' '${REMOTE_DIR}/logs'"
for package in agent_based_pedestrians agent_flow; do
  CHANGED="$(rsync -azn --checksum --itemize-changes --exclude '__pycache__/' --exclude '*.pyc' \
    -e "ssh -S ${CONTROL_SOCKET}" "./${package}/" "${REMOTE_HOST}:${REMOTE_DIR}/${package}/" | grep -v '/$' || true)"
  if [[ -n "${CHANGED}" ]]; then
    echo "  ${package}: diese Dateien weichen ab und werden mit dem lokalen (eingefrorenen) Stand überschrieben:"
    echo "${CHANGED}" | sed 's/^/    /'
  else
    echo "  ${package}: gleich."
  fi
done

echo "Hochladen: ego_moflow, agent_flow, agent_based_pedestrians ..."
for package in ego_moflow agent_flow agent_based_pedestrians; do
  rsync -az --checksum --exclude '__pycache__/' --exclude '*.pyc' -e "ssh -S ${CONTROL_SOCKET}" \
    "./${package}/" "${REMOTE_HOST}:${REMOTE_DIR}/${package}/"
done

echo "Auf dem Cluster prüfen: Pakete, Tests (Ego == Original gegen die Kopie dort, Merkmale gegen den Loader), Jobdateien ..."
remote "cd '${REMOTE_DIR}' && export MOFLOW_OFFICIAL_DIR='${RUNTIME}' && \
  bash -n ego_moflow/server/teacher.job && bash -n ego_moflow/server/student.job && \
  '${REMOTE_PYTHON}' -c 'import moflow_objectives, torch; from models.flow_matching import FlowMatcher; \
print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available())' && \
  { if '${REMOTE_PYTHON}' -c 'import pytest' 2>/dev/null; then \
      '${REMOTE_PYTHON}' -m pytest -q -p no:cacheprovider -p no:warnings ego_moflow/tests; \
    else echo 'pytest fehlt auf dem Server: Tests übersprungen'; fi; } && \
  '${REMOTE_PYTHON}' -m ego_moflow.train_teacher --help >/dev/null && echo 'Server bereit.'"

if [[ "${CHECK_ONLY}" == "1" ]]; then
  echo "CHECK_ONLY=1: nichts eingereicht."
  exit 0
fi

status() {  # leer | teilweise | fertig
  remote "cd '${REMOTE_DIR}' && MOFLOW_OFFICIAL_DIR='${RUNTIME}' '${REMOTE_PYTHON}' -m ego_moflow.status $*"
}
TEACHER_STATE="$(status --run-dir "${TEACHER_DIR}" --kind teacher --epochs "${TEACHER_EPOCHS}")"
STUDENT_STATE="$(status --run-dir "${STUDENT_DIR}" --kind student --epochs "${STUDENT_EPOCHS}" --score-epochs "${SCORE_EPOCHS}")"
echo "Stand auf dem Server: Teacher ${TEACHER_STATE}, Student ${STUDENT_STATE}"
if [[ "${RESUME}" != "1" && ( "${TEACHER_STATE}" != "leer" || "${STUDENT_STATE}" != "leer" ) ]]; then
  echo "Es gibt schon Läufe in outputs/ego_moflow/${RUN_LABEL}; nichts eingereicht." >&2
  echo "Fortsetzen mit RESUME=1 RUN_LABEL=${RUN_LABEL}, sonst anderen RUN_LABEL wählen." >&2
  exit 1
fi
if [[ "${TEACHER_STATE}" == "fertig" && "${STUDENT_STATE}" == "fertig" ]]; then
  echo "Teacher und Student sind schon fertig; nichts einzureichen."
  exit 0
fi

EXTRA_SBATCH=""
[[ -n "${GPU_GRES}" ]] && EXTRA_SBATCH="${EXTRA_SBATCH} --gres=${GPU_GRES}"
[[ -n "${TIME}" ]] && EXTRA_SBATCH="${EXTRA_SBATCH} --time=${TIME}"
TEACHER_JOB=""
if [[ "${TEACHER_STATE}" != "fertig" ]]; then
  TEACHER_JOB="$(remote "cd '${REMOTE_DIR}' && EXTRA_ARGS='${TEACHER_EXTRA_ARGS}' sbatch --parsable --job-name=${TEACHER_NAME} ${EXTRA_SBATCH} \
    --export=ALL,RUN_DIR=${TEACHER_DIR},MOFLOW_DIR=${RUNTIME},SEED=${SEED},EPOCHS=${TEACHER_EPOCHS},CLS_WEIGHT=${CLS_WEIGHT},DEVICE=${DEVICE} \
    ego_moflow/server/teacher.job")"
  remote "echo 'teacher ${TEACHER_JOB} $(date +%Y-%m-%dT%H:%M:%S)' >> '${REMOTE_DIR}/${CODE_RUNTIME}/jobs.txt'"
  echo "  Teacher: Job ${TEACHER_JOB}   Log: ${REMOTE_DIR}/logs/${TEACHER_NAME}-${TEACHER_JOB}.out"
fi
DEPENDENCY=""
[[ -n "${TEACHER_JOB}" ]] && DEPENDENCY="--dependency=afterok:${TEACHER_JOB} --kill-on-invalid-dep=yes"
STUDENT_JOB="$(remote "cd '${REMOTE_DIR}' && EXTRA_ARGS='${STUDENT_EXTRA_ARGS}' sbatch --parsable --job-name=${STUDENT_NAME} ${DEPENDENCY} ${EXTRA_SBATCH} \
  --export=ALL,RUN_DIR=${STUDENT_DIR},TEACHER_DIR=${TEACHER_DIR},MOFLOW_DIR=${RUNTIME},TEACHER_EPOCHS=${TEACHER_EPOCHS},SEED=${SEED},EPOCHS=${STUDENT_EPOCHS},NUM_TO_GEN=${NUM_TO_GEN},SCORE_EPOCHS=${SCORE_EPOCHS},DEVICE=${DEVICE} \
  ego_moflow/server/student.job")"
remote "echo 'student ${STUDENT_JOB} $(date +%Y-%m-%dT%H:%M:%S)' >> '${REMOTE_DIR}/${CODE_RUNTIME}/jobs.txt'"
echo "  Student: Job ${STUDENT_JOB}${TEACHER_JOB:+ (startet nach Job ${TEACHER_JOB})}   Log: ${REMOTE_DIR}/logs/${STUDENT_NAME}-${STUDENT_JOB}.out"

echo
echo "Eingereicht -> outputs/ego_moflow/${RUN_LABEL}"
echo "Status:   ssh ${REMOTE_HOST} 'squeue -u \$USER -o \"%.10i %.36j %.8T %.10M %R\"'"
echo "Abholen:  RUN_LABEL=${RUN_LABEL} bash ego_moflow/server/download.sh"
echo "Nach Zeitlimit oder Abbruch: RESUME=1 RUN_LABEL=${RUN_LABEL}${GPU_GRES:+ GPU_GRES=${GPU_GRES}} bash ego_moflow/server/submit.sh"
