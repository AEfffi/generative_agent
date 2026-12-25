#!/bin/bash
# Lädt das neue Teacher-Ziel (moflow_objectives) auf den Cluster und reicht je Variante
# einen GPU-Job ein.
#
#   bash moflow_objectives/server/submit.sh                 # Standard: V0 V1 V2 V3 F1 F3
#   bash moflow_objectives/server/submit.sh V1 F1           # nur diese Varianten
#   CHECK_ONLY=1 bash moflow_objectives/server/submit.sh    # hochladen und prüfen, nichts einreichen
#   RUN_LABEL=bi2009_v3v4_20261109 bash moflow_objectives/server/submit.sh V3 V4   # Pilot bi2009 (09.11.):
#       V3 und V4 gleichzeitig neu aus Zufallsgewichten, gleicher Code; V4 = V3 mit Kinematik × 3
#   SEED=43 RUN_LABEL=bi2009_v3v4_seed43_20261111 bash moflow_objectives/server/submit.sh V3 V4
#       # zweiter Seed: andere Startgewichte, andere Mischung der Szenen (Standard: Seed 42)
#   RUN_LABEL=bi2009_w3_20261112 bash moflow_objectives/server/submit.sh W3
#       # Wandterm (12.11.): Feinabstimmung ab V3 vom 09.11. (START_RUN), der Checkpoint liegt schon
#       # auf dem Server und wird gegen configs/calibration_bi2009_wall.json geprüft
#   RUN_LABEL=bi2009_d0_20261112 bash moflow_objectives/server/submit.sh D0
#       # x_t nicht mehr ausblenden (12.11.): wie V0 neu aus Zufallsgewichten, Vergleich V0 gegen D0
#   RUN_LABEL=bi2009_d1_20261113 bash moflow_objectives/server/submit.sh D0 D1
#       # echtes Flow Matching (13.11.): eine Zukunft je Rauschziehung; Vergleich V0 gegen D0 gegen D1
#   CHECK_ONLY=1 SEED=42 RUN_LABEL=bi2009_d2_20261126 bash moflow_objectives/server/submit.sh D2 D2a
#       # MoFlow v2 (26.11.): D2 und die Ablation D2a (Fluss von D1) parallel, gleicher Code
#   CHECK_ONLY=1 SEED=42 RUN_LABEL=bi2009_d3_20261128 bash moflow_objectives/server/submit.sh D3
#       # D3 (28.11.): D2a plus Paar-Relativvektor-Verlust und t-Gewichtung, ohne Regeln;
#       # Ablationen D3r (nur Paarverlust) und D3t (nur t-Gewichtung) wahlweise dazu
#
# Hochgeladen werden: dieses Paket, eine eingefrorene Kopie des lokalen moflow_official,
# die drei bi2009-Datendateien und der alte Teacher (beides genau wie in der Kalibrierung,
# per SHA-256 geprüft). Daten und alter Teacher liegen gemeinsam unter moflow_objectives_runtime/,
# die Code-Kopie seit 26.11. je Lauf unter moflow_objectives_runtime/<RUN_LABEL>/ (wie beim
# Student). Die gemeinsame Kopie moflow_objectives_runtime/moflow_official, die auch die
# Policy-Jobs lesen, den Ordner moflow_official auf dem Server und laufende Jobs anderer
# Versuche berührt das nicht. Die Läufe landen in outputs/moflow_objectives/<RUN_LABEL>/teacher_<Variante>/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow}"
REMOTE_PYTHON="${MOFLOW_REMOTE_PYTHON:-/work/benutzer/moflow-env/bin/python}"
RUN_LABEL="${RUN_LABEL:-bi2009_$(date +%Y%m%d)}"
GPU_GRES="${GPU_GRES:-}"
CHECK_ONLY="${CHECK_ONLY:-0}"
SEED="${SEED:-42}"   # steuert Startgewichte, Mischen der Szenen und Rauschen im Training
[[ "${SEED}" =~ ^[0-9]+$ ]] || { echo "SEED muss eine Zahl sein: ${SEED}" >&2; exit 2; }
RUNTIME="moflow_objectives_runtime"            # gemeinsam: Daten und alter Teacher
CODE_RUNTIME="${RUNTIME}/${RUN_LABEL}"          # je Lauf: moflow_official, Prüfsummen, upload_info.txt
CALIBRATION="moflow_objectives/configs/calibration_bi2009.json"
WALL_CALIBRATION="moflow_objectives/configs/calibration_bi2009_wall.json"
START_RUN="${START_RUN:-bi2009_v3v4_20261109}"   # Lauf, aus dessen V3 die W-Varianten starten
CONTROL_SOCKET="/tmp/moflow-objectives-${USER}-$$"
LOCAL_PYTHON="${PROJECT_DIR}/.venv/bin/python"
[[ -x "${LOCAL_PYTHON}" ]] || LOCAL_PYTHON="python3"

if [[ $# -gt 0 ]]; then
  VARIANTS=("$@")
else
  VARIANTS=(V0 V1 V2 V3 F1 F3)
fi
for variant in "${VARIANTS[@]}"; do
  case "${variant}" in
    V0|V1|V2|V3|V4|V5|F1|F2|F3|F4|W3|D0|D1|D2|D2a|D3|D3r|D3t) ;;
    *) echo "Unbekannte Variante: ${variant} (erlaubt: V0–V5, F1–F4, W3, D0, D1, D2, D2a, D3, D3r, D3t)" >&2; exit 2 ;;
  esac
done

cd "${PROJECT_DIR}"

echo "Lokale Prüfung: Kalibrierung, Prüfsummen, Tests ..."
if [[ ! -f "${CALIBRATION}" ]]; then
  echo "Kalibrierung fehlt: ${CALIBRATION} (python -m moflow_objectives.calibrate)" >&2
  exit 1
fi
STAGE="$(mktemp -d)"
close_connection() {
  ssh -S "${CONTROL_SOCKET}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true
  rm -f "${CONTROL_SOCKET}"
  rm -rf "${STAGE}"
}
trap close_connection EXIT

# Pfade aus der Kalibrierung lesen und lokal gegen ihre Prüfsummen prüfen.
"${LOCAL_PYTHON}" - "${CALIBRATION}" "${STAGE}" <<'PY'
import hashlib, json, sys
from pathlib import Path

calibration = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
stage = Path(sys.argv[2])

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

data = Path(calibration["data"]["dir"]) / "original" / calibration["data"]["subset"]
files = {f"data/moflow_bi2009/original/{calibration['data']['subset']}/{path.name}": path
         for path in (data / f"{calibration['data']['subset']}_{split}.pkl" for split in ("train", "val", "test"))}
files["init/teacher_bi2009_v2_checkpoint_best.pt"] = Path(calibration["init_checkpoint"]["path"])
expected = {**{f"data/moflow_bi2009/original/{calibration['data']['subset']}/{calibration['data']['subset']}_{split}.pkl": digest
               for split, digest in calibration["data"]["sha256"].items()},
            "init/teacher_bi2009_v2_checkpoint_best.pt": calibration["init_checkpoint"]["sha256"]}
lines = []
for target, source in files.items():
    digest = sha256(source)
    if digest != expected[target]:
        sys.exit(f"Prüfsumme weicht von der Kalibrierung ab: {source}")
    lines.append(f"{digest}  ../{target}")  # geprüft im Code-Ordner des Laufs, Daten liegen eine Ebene höher
for source in sorted(Path("moflow_official").rglob("*.py")):
    if "__pycache__" not in source.parts:
        lines.append(f"{sha256(source)}  {source}")
(stage / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
(stage / "sources.txt").write_text("\n".join(f"{source}\t{target}" for target, source in files.items()) + "\n",
                                   encoding="utf-8")
PY
"${LOCAL_PYTHON}" -m pytest -q -p no:cacheprovider moflow_objectives/tests
{
  echo "Hochgeladen: $(date -u +%Y-%m-%dT%H:%M:%SZ) von $(hostname)"
  echo "Git: $(git rev-parse HEAD 2>/dev/null || echo unbekannt)"
  echo "Lokale Änderungen in moflow_official und moflow_objectives:"
  git status --short -- moflow_official moflow_objectives 2>/dev/null || true
} > "${STAGE}/upload_info.txt"

echo "SSH-Verbindung zu ${REMOTE_HOST} öffnen ..."
echo "Hinweis: Bei der Passworteingabe werden keine Zeichen angezeigt."
ssh -M -S "${CONTROL_SOCKET}" -o ControlPersist=600 -fnNT "${REMOTE_HOST}"
remote() { ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" "$@"; }
upload() { rsync -az --exclude '__pycache__/' --exclude '*.pyc' -e "ssh -S ${CONTROL_SOCKET}" "$@"; }

echo "Cluster prüfen: Projektordner, Umgebung, Slurm, freie Zielordner ..."
remote "test -d '${REMOTE_DIR}' && test -x '${REMOTE_PYTHON}' && command -v sbatch >/dev/null"
for variant in "${VARIANTS[@]}"; do
  if remote "test -e '${REMOTE_DIR}/outputs/moflow_objectives/${RUN_LABEL}/teacher_${variant}'"; then
    echo "Es gibt schon outputs/moflow_objectives/${RUN_LABEL}/teacher_${variant} auf dem Server." >&2
    echo "Anderen RUN_LABEL wählen, zum Beispiel: RUN_LABEL=${RUN_LABEL}_b bash $0 ${VARIANTS[*]}" >&2
    exit 1
  fi
done
# Ein Code-Ordner, aus dem schon Jobs eingereicht wurden, wird nicht neu beschrieben (wartende Jobs lesen ihn noch).
if remote "test -e '${REMOTE_DIR}/${CODE_RUNTIME}/jobs.txt'"; then
  echo "Aus ${CODE_RUNTIME} wurden schon Jobs eingereicht; anderen RUN_LABEL wählen." >&2
  exit 1
fi

echo "Hochladen: Paket, eingefrorene moflow_official-Kopie nach ${CODE_RUNTIME}, Daten, alter Teacher ..."
remote "mkdir -p '${REMOTE_DIR}/${CODE_RUNTIME}/moflow_official' '${REMOTE_DIR}/${RUNTIME}/init' \
  '${REMOTE_DIR}/${RUNTIME}/data/moflow_bi2009/original/bi2009' '${REMOTE_DIR}/moflow_objectives' '${REMOTE_DIR}/logs'"
upload --exclude 'images/' ./moflow_official/ "${REMOTE_HOST}:${REMOTE_DIR}/${CODE_RUNTIME}/moflow_official/"
while IFS=$'\t' read -r source target; do
  upload --progress "${source}" "${REMOTE_HOST}:${REMOTE_DIR}/${RUNTIME}/${target}"
done < "${STAGE}/sources.txt"
upload "${STAGE}/checksums.sha256" "${STAGE}/upload_info.txt" "${REMOTE_HOST}:${REMOTE_DIR}/${CODE_RUNTIME}/"
upload ./moflow_objectives/ "${REMOTE_HOST}:${REMOTE_DIR}/moflow_objectives/"

echo "Auf dem Cluster prüfen: Prüfsummen, Syntax, Pakete, Probe-Konfiguration je Variante ..."
DRY_RUNS=""
for variant in "${VARIANTS[@]}"; do
  [[ "${variant}" == W* ]] && continue  # W-Varianten: Probe mit ihrem Start-Teacher weiter unten
  # Ausgabe in eine Datei (ein Fehler bricht die Kette ab), danach die auf dem Server gemessene Flussskala zeigen.
  DRY_RUNS="${DRY_RUNS} MOFLOW_OFFICIAL_DIR='${REMOTE_DIR}/${CODE_RUNTIME}/moflow_official' '${REMOTE_PYTHON}' \
    -m moflow_objectives.train_teacher --variant '${variant}' --dry-run --output-root outputs/moflow_objectives/${RUN_LABEL} \
    --data-dir '${REMOTE_DIR}/${RUNTIME}/data/moflow_bi2009' > '${CODE_RUNTIME}/dry_run_${variant}.txt' && \
    echo '  Probe ${variant}:' \$(grep -o -e '--sigma_data [^ ]* --logit_norm_mean [^ ]*' '${CODE_RUNTIME}/dry_run_${variant}.txt' || echo ok) && "
done
remote "cd '${REMOTE_DIR}' && \
  (cd '${CODE_RUNTIME}' && sha256sum --quiet -c checksums.sha256) && \
  bash -n moflow_objectives/server/train_variant.job && \
  MOFLOW_OFFICIAL_DIR='${REMOTE_DIR}/${CODE_RUNTIME}/moflow_official' '${REMOTE_PYTHON}' -c \
    'import accelerate, easydict, einops, ema_pytorch, git, tensorboardX, torch, yaml; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda)' && \
  { if '${REMOTE_PYTHON}' -c 'import pytest' 2>/dev/null; then \
      echo 'Tests wie im Job (ein Fehler hier hätte den Job gleich am Anfang beendet):' && \
      MOFLOW_OFFICIAL_DIR='${REMOTE_DIR}/${CODE_RUNTIME}/moflow_official' '${REMOTE_PYTHON}' -m pytest -q -p no:cacheprovider -p no:warnings moflow_objectives/tests; \
    else echo 'pytest fehlt: die Jobs überspringen die Tests'; fi; } && \
  ${DRY_RUNS} \
  echo 'Server bereit.'"

# W-Varianten: Start-Teacher (V3) liegt schon auf dem Server; genau eine Datei, gleiche Prüfsumme wie kalibriert.
WALL_INIT=""
for variant in "${VARIANTS[@]}"; do
  [[ "${variant}" == W* ]] || continue
  [[ -f "${WALL_CALIBRATION}" ]] || { echo "Wand-Kalibrierung fehlt: ${WALL_CALIBRATION} (python -m moflow_objectives.calibrate_wall)" >&2; exit 1; }
  WALL_SHA="$("${LOCAL_PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["init_checkpoint"]["sha256"])' "${WALL_CALIBRATION}")"
  WALL_INIT="$(remote "cd '${REMOTE_DIR}' && ls outputs/moflow_objectives/${START_RUN}/teacher_V3/*/models/checkpoint_last.pt")"
  if [[ "$(printf '%s\n' "${WALL_INIT}" | wc -l | tr -d ' ')" != "1" ]]; then
    echo "Erwartet genau einen V3-Checkpoint in outputs/moflow_objectives/${START_RUN} auf dem Server, gefunden:" >&2
    printf '%s\n' "${WALL_INIT}" >&2
    exit 1
  fi
  REMOTE_SHA="$(remote "cd '${REMOTE_DIR}' && sha256sum '${WALL_INIT}'" | cut -d' ' -f1)"
  if [[ "${REMOTE_SHA}" != "${WALL_SHA}" ]]; then
    echo "V3 auf dem Server (${WALL_INIT}) hat eine andere Prüfsumme als in der Wand-Kalibrierung." >&2
    exit 1
  fi
  echo "Start-Teacher für ${variant}: ${WALL_INIT} (Prüfsumme wie kalibriert)"
  remote "cd '${REMOTE_DIR}' && MOFLOW_OFFICIAL_DIR='${REMOTE_DIR}/${CODE_RUNTIME}/moflow_official' '${REMOTE_PYTHON}' \
    -m moflow_objectives.train_teacher --variant '${variant}' --dry-run --output-root outputs/moflow_objectives/${RUN_LABEL} \
    --data-dir '${REMOTE_DIR}/${RUNTIME}/data/moflow_bi2009' --init-checkpoint '${WALL_INIT}' >/dev/null"
  break
done

if [[ "${CHECK_ONLY}" == "1" ]]; then
  echo "CHECK_ONLY=1: nichts eingereicht."
  exit 0
fi

echo "Jobs einreichen: ${VARIANTS[*]} (Seed ${SEED}) -> outputs/moflow_objectives/${RUN_LABEL}"
GRES_ARGS=""
[[ -n "${GPU_GRES}" ]] && GRES_ARGS="--gres=${GPU_GRES}"
JOBS=()
for variant in "${VARIANTS[@]}"; do
  INIT="${REMOTE_DIR}/${RUNTIME}/init/teacher_bi2009_v2_checkpoint_best.pt"
  [[ "${variant}" == W* ]] && INIT="${REMOTE_DIR}/${WALL_INIT}"
  PATHS="RUNTIME=${REMOTE_DIR}/${CODE_RUNTIME},DATA_DIR=${REMOTE_DIR}/${RUNTIME}/data/moflow_bi2009,INIT_CHECKPOINT=${INIT}"
  job_id="$(remote "cd '${REMOTE_DIR}' && sbatch --parsable --job-name=moflow-obj-${variant} ${GRES_ARGS} \
    --export=ALL,VARIANT=${variant},SEED=${SEED},OUTPUT_ROOT=outputs/moflow_objectives/${RUN_LABEL},${PATHS} \
    moflow_objectives/server/train_variant.job")"
  JOBS+=("${variant}:${job_id}")
  remote "echo '${variant} ${job_id} $(date -u +%Y-%m-%dT%H:%M:%SZ)' >> '${REMOTE_DIR}/${CODE_RUNTIME}/jobs.txt'"
  echo "  ${variant}: Job ${job_id}   Log: ${REMOTE_DIR}/logs/moflow-obj-${variant}-${job_id}.out"
done

echo
echo "Eingereicht: ${JOBS[*]}"
echo "Status:      ssh ${REMOTE_HOST} 'squeue -u \$USER -o \"%.10i %.22j %.8T %.10M %R\"'"
echo "Abholen:     RUN_LABEL=${RUN_LABEL} bash moflow_objectives/server/download.sh"
