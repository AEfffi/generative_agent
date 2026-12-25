#!/bin/bash
# Destilliert auf dem Cluster einen MoFlow-Student (IMLE) aus einem Teacher des neuen Trainingsziels.
#
#   CHECK_ONLY=1 RUN_LABEL=student_d1_20261115 bash moflow_objectives/server/submit_student.sh   # nur prüfen
#   RUN_LABEL=student_d1_20261115 bash moflow_objectives/server/submit_student.sh                # einreichen
#       # Standard: Teacher D1 (Seed 42) aus bi2009_d1_20261113, checkpoint_last (wie im Endvergleich)
#   TEACHER_LABEL=bi2009_v0d1_seed43_20261113 RUN_LABEL=student_d1_seed43_20261115 bash …        # D1 Seed 43
#   # Gegenprobe mit anderem Seed (03.12.): derselbe Teacher, Seed für Teacher-Ziele und Training; große Karte wie 15.11.
#   SEED=422 GPU_GRES=gpu:rtx_6000ada:1 RUN_LABEL=student_d1_seed422_20261203 bash …
#   # Student v2 aus Teacher D2 (27.11.): eigene Konfiguration; M = 16 braucht die große Karte
#   VARIANT=D2 TEACHER_LABEL=bi2009_d2_20261126 CHECKPOINT=best_avg GPU_GRES=gpu:rtx_6000ada:1 \
#     BASE_CONFIG=moflow_objectives/configs/student_bi2009_v2.yml RUN_LABEL=student_d2_<datum> bash …
#
# Einstellbar: BASE_CONFIG (unter moflow_objectives/), EPOCHS, LR, NUM_TO_GEN, BATCH_SIZE, SEED (ohne Angabe: Standard
# von student.py und BASE_CONFIG, Seed 42), GPU_GRES. Braucht der Student bei 143 Personen mehr als eine 12-GB-Karte hergibt
# (Schätzung aus der Messung vom 27.11., student.memory_estimate_gib), bricht es ohne GPU_GRES ab. Ebenso, solange
# auf dem Cluster moflow-obj-Jobs warten oder laufen: Sie laden moflow_objectives aus demselben Ordner, den dieses
# Skript überschreibt (ALLOW_SHARED_UPLOAD=1 nur, wenn sich für sie sicher nichts ändert).
#
# Der Teacher liegt schon auf dem Server (dort trainiert); er muss dieselbe Prüfsumme haben wie die lokale
# Kopie. Hochgeladen werden dieses Paket und eine eingefrorene Kopie des lokalen moflow_official nach
# moflow_objectives_runtime/<RUN_LABEL>/. Die bi2009-Daten nimmt der Job aus moflow_objectives_runtime/data
# (von submit.sh hochgeladen; student.py prüft sie gegen die Kalibrierung). Nichts Vorhandenes wird
# überschrieben: Gibt es outputs/moflow_objectives/<RUN_LABEL> oder dessen Teacher-Ziele schon, bricht es ab.
# Ergebnis: outputs/moflow_objectives/<RUN_LABEL>/ (abholen mit download.sh und demselben RUN_LABEL).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow}"
REMOTE_PYTHON="${MOFLOW_REMOTE_PYTHON:-/work/benutzer/moflow-env/bin/python}"
TEACHER_LABEL="${TEACHER_LABEL:-bi2009_d1_20261113}"
VARIANT="${VARIANT:-D1}"
CHECKPOINT="${CHECKPOINT:-last}"
RUN_LABEL="${RUN_LABEL:-student_$(printf '%s' "${VARIANT}" | tr '[:upper:]' '[:lower:]')_$(date +%Y%m%d)}"
GPU_GRES="${GPU_GRES:-}"
CHECK_ONLY="${CHECK_ONLY:-0}"
BASE_CONFIG="${BASE_CONFIG:-moflow_objectives/configs/student_bi2009_base.yml}"
EPOCHS="${EPOCHS:-}"
LR="${LR:-}"
NUM_TO_GEN="${NUM_TO_GEN:-}"
BATCH_SIZE="${BATCH_SIZE:-}"
SEED="${SEED:-}"
ALLOW_SHARED_UPLOAD="${ALLOW_SHARED_UPLOAD:-0}"
RUNTIME="moflow_objectives_runtime"
STUDENT_RUNTIME="${RUNTIME}/${RUN_LABEL}"
TEACHER_DIR="outputs/moflow_objectives/${TEACHER_LABEL}/teacher_${VARIANT}"
OUTPUT_ROOT="outputs/moflow_objectives/${RUN_LABEL}"
CONTROL_SOCKET="/tmp/moflow-student-${USER}-$$"
LOCAL_PYTHON="${PROJECT_DIR}/.venv/bin/python"
[[ -x "${LOCAL_PYTHON}" ]] || LOCAL_PYTHON="python3"

[[ "${CHECKPOINT}" =~ ^(last|best|best_avg)$ ]] || { echo "CHECKPOINT muss last, best oder best_avg sein" >&2; exit 2; }
[[ "${RUN_LABEL}" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "RUN_LABEL nur Buchstaben, Ziffern, _ . -: ${RUN_LABEL}" >&2; exit 2; }
# Hochgeladen wird nur ./moflow_objectives/: Die Konfiguration muss dort liegen, als Pfad ab dem Projektordner.
if [[ ! "${BASE_CONFIG}" =~ ^moflow_objectives/[A-Za-z0-9_./-]+\.ya?ml$ || "${BASE_CONFIG}" == *..* ]]; then
  echo "BASE_CONFIG muss unter moflow_objectives/ liegen (ab dem Projektordner, ohne ..): ${BASE_CONFIG}" >&2; exit 2
fi
for pair in "EPOCHS=${EPOCHS}" "NUM_TO_GEN=${NUM_TO_GEN}" "BATCH_SIZE=${BATCH_SIZE}" "SEED=${SEED}"; do
  [[ "${pair#*=}" =~ ^[0-9]*$ ]] || { echo "${pair%%=*} nur Ziffern: ${pair#*=}" >&2; exit 2; }
done
[[ "${LR}" =~ ^[0-9.eE+-]*$ ]] || { echo "LR als Zahl, zum Beispiel 1e-4: ${LR}" >&2; exit 2; }
[[ "${GPU_GRES}" =~ ^[A-Za-z0-9_:,.-]*$ ]] || { echo "GPU_GRES unerwartet: ${GPU_GRES}" >&2; exit 2; }

cd "${PROJECT_DIR}"
[[ -f "${BASE_CONFIG}" ]] || { echo "BASE_CONFIG fehlt: ${BASE_CONFIG}" >&2; exit 2; }
# Schalter für student.py; ohne Angabe gelten der Standard von student.py und die Werte aus BASE_CONFIG.
STUDENT_OPTS=(--base-config "${BASE_CONFIG}")
EXPORTS="RUN_LABEL=${RUN_LABEL},TEACHER_RUN=${TEACHER_DIR},CHECKPOINT=${CHECKPOINT},BASE_CONFIG=${BASE_CONFIG}"
for pair in "EPOCHS=--epochs" "LR=--lr" "NUM_TO_GEN=--num-to-gen" "BATCH_SIZE=--batch-size" "SEED=--seed"; do
  name="${pair%%=*}"
  if [[ -n "${!name}" ]]; then
    STUDENT_OPTS+=("${pair#*=}" "${!name}")
    EXPORTS+=",${name}=${!name}"
  fi
done
STAGE="$(mktemp -d)"
close_connection() {
  ssh -S "${CONTROL_SOCKET}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true
  rm -f "${CONTROL_SOCKET}"
  rm -rf "${STAGE}"
}
trap close_connection EXIT

echo "Lokale Prüfung: Teacher, Daten, Tests ..."
TEACHER_SHA="$("${LOCAL_PYTHON}" - "${TEACHER_DIR}" "${CHECKPOINT}" <<'PY'
import hashlib, sys
from pathlib import Path

hits = sorted(Path(sys.argv[1]).glob(f"*/models/checkpoint_{sys.argv[2]}.pt"))
if len(hits) != 1:
    sys.exit(f"Erwartet genau einen lokalen Teacher-Checkpoint unter {sys.argv[1]}, gefunden: {[str(h) for h in hits]}")
digest = hashlib.sha256()
with open(hits[0], "rb") as handle:
    for block in iter(lambda: handle.read(1 << 20), b""):
        digest.update(block)
print(digest.hexdigest())
PY
)"
echo "Teacher: ${TEACHER_DIR} checkpoint_${CHECKPOINT}, SHA-256 ${TEACHER_SHA:0:12}"
"${LOCAL_PYTHON}" -m moflow_objectives.student --step samples --dry-run --teacher-run "${TEACHER_DIR}" \
  --checkpoint "${CHECKPOINT}" --expect-teacher-sha "${TEACHER_SHA}" --output-root "${OUTPUT_ROOT}" \
  --imle-data-dir "${STAGE}/probe_data" "${STUDENT_OPTS[@]}"
MEMORY="$("${LOCAL_PYTHON}" - "${BASE_CONFIG}" "${BATCH_SIZE}" "${NUM_TO_GEN}" <<'PY'
import sys
from types import SimpleNamespace

import yaml

from moflow_objectives import student

base = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
args = SimpleNamespace(batch_size=int(sys.argv[2]) if sys.argv[2] else None,
                       num_to_gen=int(sys.argv[3]) if sys.argv[3] else None)
student.resolve_from_config(args, base)
gib, _ = student.memory_estimate_gib(base, args.batch_size, args.num_to_gen)
print(f"{gib:.1f} {int(gib > student.SMALL_CARD_GIB)}")
PY
)"
if [[ "${MEMORY#* }" == "1" && -z "${GPU_GRES}" ]]; then
  echo "Etwa ${MEMORY% *} GiB bei 143 Personen: zu viel für die 12-GB-Karte, die train_student.job sonst bekommt." >&2
  echo "Große Karte anfordern, zum Beispiel: GPU_GRES=gpu:rtx_6000ada:1 … bash $0" >&2
  exit 2
fi
"${LOCAL_PYTHON}" -m pytest -q -p no:cacheprovider moflow_objectives/tests
"${LOCAL_PYTHON}" - "${STAGE}" <<'PY'
import hashlib, sys
from pathlib import Path

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

lines = [f"{sha256(path)}  {path}" for path in sorted(Path("moflow_official").rglob("*.py"))
         if "__pycache__" not in path.parts]
(Path(sys.argv[1]) / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
{
  echo "Hochgeladen: $(date -u +%Y-%m-%dT%H:%M:%SZ) von $(hostname)"
  echo "Git: $(git rev-parse HEAD 2>/dev/null || echo unbekannt)"
  echo "Teacher: ${TEACHER_DIR} checkpoint_${CHECKPOINT} ${TEACHER_SHA}"
  echo "Student-Schalter: ${STUDENT_OPTS[*]}; GPU: ${GPU_GRES:-wie in train_student.job}"
  echo "Lokale Änderungen in moflow_official und moflow_objectives:"
  git status --short -- moflow_official moflow_objectives 2>/dev/null || true
} > "${STAGE}/upload_info.txt"

echo "SSH-Verbindung zu ${REMOTE_HOST} öffnen ..."
echo "Hinweis: Bei der Passworteingabe werden keine Zeichen angezeigt."
ssh -M -S "${CONTROL_SOCKET}" -o ControlPersist=600 -fnNT "${REMOTE_HOST}"
remote() { ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" "$@"; }
upload() { rsync -az --exclude '__pycache__/' --exclude '*.pyc' -e "ssh -S ${CONTROL_SOCKET}" "$@"; }

# Teacher-, Student- und Kreuzungsjobs (moflow-obj-*) laden moflow_objectives aus ${REMOTE_DIR}/moflow_objectives,
# auch in späteren Schritten mit neuem Python-Prozess. Dorthin lädt dieses Skript gleich hoch.
echo "Cluster prüfen: warten oder laufen noch moflow-obj-Jobs? ..."
QUEUE="$(remote "squeue -u \"\$USER\" -h -o '%i %j %T'")" || { echo "squeue auf dem Cluster ging nicht." >&2; exit 1; }
BUSY="$(printf '%s\n' "${QUEUE}" | awk '$2 ~ /^moflow-obj/')"
if [[ -n "${BUSY}" ]]; then
  echo "Diese Jobs laden moflow_objectives aus ${REMOTE_DIR}/moflow_objectives:" >&2
  printf '%s\n' "${BUSY}" >&2
  if [[ "${ALLOW_SHARED_UPLOAD}" != "1" ]]; then
    echo "Hochladen änderte ihren Code mitten im Lauf. Erst nach ihrem Ende einreichen (auch CHECK_ONLY=1)." >&2
    exit 1
  fi
  echo "ALLOW_SHARED_UPLOAD=1: trotzdem hochladen." >&2
fi

echo "Cluster prüfen: Projektordner, Umgebung, Slurm, Daten, Teacher, freie Zielordner ..."
remote "test -d '${REMOTE_DIR}' && test -x '${REMOTE_PYTHON}' && command -v sbatch >/dev/null"
remote "test -f '${REMOTE_DIR}/${RUNTIME}/data/moflow_bi2009/original/bi2009/bi2009_train.pkl'" || {
  echo "bi2009-Daten fehlen unter ${REMOTE_DIR}/${RUNTIME}/data (werden von submit.sh hochgeladen)." >&2; exit 1; }
REMOTE_CKPT="$(remote "cd '${REMOTE_DIR}' && ls ${TEACHER_DIR}/*/models/checkpoint_${CHECKPOINT}.pt")"
if [[ "$(printf '%s\n' "${REMOTE_CKPT}" | wc -l | tr -d ' ')" != "1" ]]; then
  echo "Erwartet genau einen Teacher-Checkpoint unter ${TEACHER_DIR} auf dem Server, gefunden:" >&2
  printf '%s\n' "${REMOTE_CKPT}" >&2
  exit 1
fi
REMOTE_SHA="$(remote "cd '${REMOTE_DIR}' && sha256sum '${REMOTE_CKPT}'" | cut -d' ' -f1)"
if [[ "${REMOTE_SHA}" != "${TEACHER_SHA}" ]]; then
  echo "Teacher auf dem Server (${REMOTE_CKPT}) hat eine andere Prüfsumme als die lokale Kopie." >&2
  exit 1
fi
for taken in "${OUTPUT_ROOT}" "${STUDENT_RUNTIME}/data"; do
  if remote "test -e '${REMOTE_DIR}/${taken}'"; then
    echo "Es gibt schon ${taken} auf dem Server." >&2
    echo "Anderen RUN_LABEL wählen, zum Beispiel: RUN_LABEL=${RUN_LABEL}_b bash $0" >&2
    exit 1
  fi
done

echo "Hochladen: Paket und eingefrorene moflow_official-Kopie nach ${STUDENT_RUNTIME} ..."
remote "mkdir -p '${REMOTE_DIR}/${STUDENT_RUNTIME}/moflow_official' '${REMOTE_DIR}/moflow_objectives' '${REMOTE_DIR}/logs'"
upload --exclude 'images/' ./moflow_official/ "${REMOTE_HOST}:${REMOTE_DIR}/${STUDENT_RUNTIME}/moflow_official/"
upload "${STAGE}/checksums.sha256" "${STAGE}/upload_info.txt" "${REMOTE_HOST}:${REMOTE_DIR}/${STUDENT_RUNTIME}/"
upload ./moflow_objectives/ "${REMOTE_HOST}:${REMOTE_DIR}/moflow_objectives/"

echo "Auf dem Cluster prüfen: Prüfsummen, Syntax, Pakete, Tests, Probe-Plan ..."
remote "cd '${REMOTE_DIR}' && \
  (cd '${STUDENT_RUNTIME}' && sha256sum --quiet -c checksums.sha256) && \
  bash -n moflow_objectives/server/train_student.job && \
  MOFLOW_OFFICIAL_DIR='${REMOTE_DIR}/${STUDENT_RUNTIME}/moflow_official' '${REMOTE_PYTHON}' -c \
    'import accelerate, easydict, einops, ema_pytorch, git, tensorboardX, torch, yaml; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda)' && \
  { if '${REMOTE_PYTHON}' -c 'import pytest' 2>/dev/null; then \
      echo 'Tests wie im Job (ein Fehler hier hätte den Job gleich am Anfang beendet):' && \
      MOFLOW_OFFICIAL_DIR='${REMOTE_DIR}/${STUDENT_RUNTIME}/moflow_official' '${REMOTE_PYTHON}' -m pytest -q -p no:cacheprovider -p no:warnings moflow_objectives/tests; \
    else echo 'pytest fehlt: der Job überspringt die Tests'; fi; } && \
  MOFLOW_OFFICIAL_DIR='${REMOTE_DIR}/${STUDENT_RUNTIME}/moflow_official' '${REMOTE_PYTHON}' -m moflow_objectives.student \
    --step samples --dry-run --teacher-run '${TEACHER_DIR}' --checkpoint '${CHECKPOINT}' \
    --expect-teacher-sha '${TEACHER_SHA}' --output-root '${OUTPUT_ROOT}' ${STUDENT_OPTS[*]} \
    --imle-data-dir '${REMOTE_DIR}/${STUDENT_RUNTIME}/data' --data-dir '${REMOTE_DIR}/${RUNTIME}/data/moflow_bi2009' && \
  echo 'Server bereit.'"

if [[ "${CHECK_ONLY}" == "1" ]]; then
  echo "CHECK_ONLY=1: nichts eingereicht."
  exit 0
fi

GRES_ARGS=""
[[ -n "${GPU_GRES}" ]] && GRES_ARGS="--gres=${GPU_GRES}"
# Nur ausdrücklich gesetzte Schalter gehen an den Job; gleichnamige Variablen der Login-Umgebung zählen nicht.
job_id="$(remote "cd '${REMOTE_DIR}' && unset BASE_CONFIG EPOCHS LR NUM_TO_GEN BATCH_SIZE SEED && \
  sbatch --parsable --job-name=moflow-obj-student-${VARIANT} ${GRES_ARGS} \
  --export=ALL,${EXPORTS},TEACHER_SHA=${TEACHER_SHA} \
  moflow_objectives/server/train_student.job")"

echo
echo "Eingereicht: Student aus ${VARIANT}, Job ${job_id} -> ${OUTPUT_ROOT}"
echo "Schalter:    ${STUDENT_OPTS[*]}; GPU ${GPU_GRES:-wie in train_student.job}"
echo "Log:         ${REMOTE_DIR}/logs/moflow-obj-student-${VARIANT}-${job_id}.out"
echo "Status:      ssh ${REMOTE_HOST} 'squeue -u \$USER -o \"%.10i %.22j %.8T %.10M %R\"'"
echo "Abholen:     RUN_LABEL=${RUN_LABEL} bash moflow_objectives/server/download.sh"
