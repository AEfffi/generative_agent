#!/bin/bash
# H6 bei t+1 (Plan A vom 19.11.2026: alle 63 Szenen des H6-Hauptlaufs, ohne SPDiff) auf dem Cluster rechnen.
# Nur CPU, nur val, feste Gewichte.
#
#   CHECK_ONLY=1 bash model_comparison/server/submit_explain_t1.sh   # hochladen und prüfen, nichts einreichen
#   bash model_comparison/server/submit_explain_t1.sh                # hochladen, prüfen, Job einreichen
#   bash model_comparison/server/download_explain_t1.sh              # Ergebnisse abholen (auch zwischendurch)
#
# Alles landet in einem eigenen Serverordner (Standard /work/benutzer/MoFlow_h6t1). Die bisherigen Ordner
# /work/benutzer/MoFlow, MoFlow_abschluss und MoFlow_kreis bleiben unberührt.
# Hochgeladen werden genau die Dateien, die der Lauf öffnet (Dateispur der Probe vom 20.11.): Code (acht Ordner, nur
# .py/.yml/.yaml/.json/.npz/.sh/.job), bi2009 train und val (kein test), die Checkpoints (Student, Teacher Seeds 42
# und 43, Social-GRU, Agenten-Policy Seeds 42–46) mit ihren Begleitdateien und für die Probe aus dem alten H6-Lauf
# erklaerung/lauf.json und die neun Dateien der Szene 12. Eine Prüfsummenliste wird mitgeschickt und auf dem Server
# gegengeprüft.
#
# Vor dem Einreichen berechnet der Server den Laufstempel (Szenen, Daten, Schübe, Seeds). Er muss genau dem lokal aus
# derselben Kopie berechneten entsprechen, sonst wird nichts eingereicht. Nach dem Zeitlimit einfach noch einmal
# aufrufen: Gleicher Code und gleicher Stempel, fertige Szenen bleiben.
#
# Variablen: MOFLOW_REMOTE_HOST, MOFLOW_REMOTE_DIR (Standard /work/benutzer/MoFlow_h6t1), MOFLOW_ENV_DIR
# (Standard /work/benutzer/moflow-env), PROZESSE (CPU-Kerne und Prozesse, Standard 16), SPEICHER_GB (Standard
# 2 je Prozess + 8; gemessen höchstens 0,85 GB je Prozess, auch in der größten Szene mit 88 Personen), RICHTUNGEN (5 wie im Plan; 6 nimmt die zweite
# Schräge dazu, etwa ein Fünftel mehr Rechenzeit), MIT_GPU=1 (nur falls der Cluster Jobs ohne GPU ablehnt: belegt
# eine GPU, gerechnet wird trotzdem auf der CPU), CHECK_ONLY=1, NUR_LOKAL=1 (nur Tests, Kopie und Stempel hier, keine
# Verbindung), MOFLOW_STAGE (Ordner für die Kopie, wird dann nicht gelöscht). Das Passwort wird einmal abgefragt.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow_h6t1}"
REMOTE_ENV="${MOFLOW_ENV_DIR:-/work/benutzer/moflow-env}"
REMOTE_PYTHON="${REMOTE_ENV}/bin/python"
PROZESSE="${PROZESSE:-16}"
SPEICHER_GB="${SPEICHER_GB:-}"
RICHTUNGEN="${RICHTUNGEN:-5}"
MIT_GPU="${MIT_GPU:-0}"
CHECK_ONLY="${CHECK_ONLY:-0}"
NUR_LOKAL="${NUR_LOKAL:-0}"
ZIEL="outputs/abschluss_20261115/erklaerung_t1"
JOB="model_comparison/server/explain_t1.job"
LOCAL_PYTHON="${PROJECT_DIR}/.venv/bin/python"

if [[ ! "${REMOTE_HOST}" =~ ^[A-Za-z0-9_.@-]+$ ]] || [[ ! "${REMOTE_DIR}" =~ ^/[A-Za-z0-9_./-]+$ ]] ||
   [[ ! "${REMOTE_ENV}" =~ ^/[A-Za-z0-9_./-]+$ ]] || [[ ! "${PROZESSE}" =~ ^[1-9][0-9]?$ ]] ||
   [[ ! "${SPEICHER_GB:-8}" =~ ^[1-9][0-9]{0,2}$ ]] || [[ ! "${RICHTUNGEN}" =~ ^[56]$ ]] ||
   [[ ! "${MIT_GPU}" =~ ^[01]$ ]] || [[ ! "${CHECK_ONLY}" =~ ^[01]$ ]] || [[ ! "${NUR_LOKAL}" =~ ^[01]$ ]]; then
  echo "Ungültiger Host, Serverpfad, Umgebungspfad, PROZESSE, SPEICHER_GB, RICHTUNGEN, MIT_GPU, CHECK_ONLY oder NUR_LOKAL." >&2
  exit 2
fi
if (( PROZESSE > 64 )); then
  echo "PROZESSE höchstens 64." >&2
  exit 2
fi
SPEICHER_GB="${SPEICHER_GB:-$((2 * PROZESSE + 8))}"
case "${REMOTE_DIR%/}" in
  /work/benutzer/MoFlow|/work/benutzer/MoFlow_abschluss|/work/benutzer/MoFlow_kreis)
    echo "Bitte nicht in ${REMOTE_DIR} (Ordner früherer Läufe); eigener Ordner, z. B. /work/benutzer/MoFlow_h6t1." >&2
    exit 2 ;;
esac
[[ -x "${LOCAL_PYTHON}" ]] || { echo "Lokale Umgebung .venv fehlt." >&2; exit 2; }

cd "${PROJECT_DIR}"
if [[ -n "${MOFLOW_STAGE:-}" ]]; then
  STAGE="${MOFLOW_STAGE}"
  [[ ! -e "${STAGE}" ]] || [[ -z "$(ls -A "${STAGE}")" ]] || { echo "MOFLOW_STAGE ${STAGE} ist nicht leer." >&2; exit 2; }
  mkdir -p "${STAGE}"
  KEEP_STAGE=1
else
  STAGE="$(mktemp -d)"
  KEEP_STAGE=0
fi
CONTROL_SOCKET="$(mktemp -u /tmp/moflow-h6t1-ssh.XXXXXXXX)"
close_connection() {
  ssh -S "${CONTROL_SOCKET}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true
  rm -f "${CONTROL_SOCKET}"
  [[ "${KEEP_STAGE}" == 1 ]] || rm -rf "${STAGE}"
}
trap close_connection EXIT

echo "Lokal: Tests, Dateiliste, erwarteter Stempel ..."
"${LOCAL_PYTHON}" -m pytest -q -p no:cacheprovider model_comparison/tests/test_explain_t1.py model_comparison/tests/test_explain.py
"${LOCAL_PYTHON}" - "${STAGE}" <<'PY'
import glob
import hashlib
import shutil
import sys
from pathlib import Path

stage = Path(sys.argv[1])
code_dirs = ("agent_based_pedestrians", "model_comparison", "moflow_objectives", "moflow_official", "saliency",
             "simple_social_step", "spdiff_baseline", "src")
suffixes = {".py", ".yml", ".yaml", ".json", ".npz", ".sh", ".job"}
skip = {"__pycache__", ".pytest_cache", "images", "outputs", "pedestrian_fm.egg-info"}
files = [path for folder in code_dirs for path in sorted(Path(folder).rglob("*"))
         if path.is_file() and path.suffix in suffixes and not skip & set(path.parts)]
files.append(Path("model_comparison/server/explain_t1_aufgaben.txt"))
files += [Path("data/interim/moflow_bi2009/original/bi2009") / f"bi2009_{split}.pkl" for split in ("train", "val")]


def one(pattern: str) -> Path:
    found = sorted(glob.glob(pattern))
    if len(found) != 1:
        sys.exit(f"Genau ein Checkpoint erwartet für {pattern}, gefunden {len(found)}")
    return Path(found[0])


# Wie thinning_run.CHECKPOINTS; die MoFlow-Lader lesen die *_updated.yml neben dem Lauf, Social-GRU das Manifest.
for pattern, companion in (
        ("outputs/moflow_objectives/student_d1_20261115/student_D1/*/models/checkpoint_last.pt", "student_D1_updated.yml"),
        ("outputs/moflow_objectives/bi2009_d1_20261113/teacher_D1/*/models/checkpoint_last.pt", "teacher_D1_updated.yml"),
        ("outputs/moflow_objectives/bi2009_v0d1_seed43_20261113/teacher_D1/*/models/checkpoint_last.pt",
         "teacher_D1_updated.yml")):
    checkpoint = one(pattern)
    files += [checkpoint, checkpoint.parent.parent / companion]
files += [Path("downloads/simple_social_step/full_pairgate_seed42") / name for name in ("checkpoint_best.pt", "run_manifest.json")]
files += [Path(f"outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed{seed}/checkpoints/last.pt")
          for seed in (42, 43, 44, 45, 46)]
# Für die Probe im Job: der alte H6-Lauf, nur Stempel und Szene 12 (der volle Abgleich kommt nach dem Abholen lokal).
reference = Path("outputs/abschluss_20261115/erklaerung")
models = ("student", "teacher_d1_s42", "teacher_d1_s43", "gru", "agent_s42", "agent_s43", "agent_s44", "agent_s45",
          "agent_s46")
files += [reference / "lauf.json", *(reference / "teile" / name / "szene_0012.npz" for name in models)]
missing = [str(path) for path in files if not path.is_file()]
if missing:
    sys.exit(f"Fehlt lokal: {missing}")
if any(path.name.endswith("_test.pkl") for path in files):
    sys.exit("test darf nicht hochgeladen werden")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# Feste Kopie: Andere Sitzungen ändern Dateien vielleicht gerade; Prüfsummen, Stempel und Upload kommen
# deshalb alle aus dieser Kopie, nicht aus dem Arbeitsordner.
package = stage / "paket"
for path in files:
    (package / path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, package / path)
(stage / "dateien.txt").write_text("\n".join(map(str, files)) + "\n", encoding="utf-8")
(stage / "upload_manifest.sha256").write_text("".join(f"{sha256(package / path)}  {path}\n" for path in files),
                                              encoding="utf-8")
size = sum((package / path).stat().st_size for path in files) / 1e6
print(f"{len(files)} Dateien, {size:.0f} MB (feste Kopie)")
PY
# Stempel mit genau dem Code aus der Kopie: prüft zugleich, dass dem Paket keine Datei fehlt.
stamp_of() { sed -n 's/^lauf\.json: Stempel \([0-9a-f]\{16\}\) .*/\1/p'; }
(cd "${STAGE}/paket" && PYTHONPATH="${STAGE}/paket:${STAGE}/paket/src" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 \
  "${LOCAL_PYTHON}" -m model_comparison.explain_t1_run --modelle gru --nur-stempel --richtungen "${RICHTUNGEN}" \
  --output-dir "${STAGE}/stempel") | stamp_of > "${STAGE}/stempel_erwartet.txt"
[[ -s "${STAGE}/stempel_erwartet.txt" ]] || { echo "Lokaler Stempel fehlgeschlagen." >&2; exit 1; }
echo "Erwarteter Stempel: $(cat "${STAGE}/stempel_erwartet.txt") (${RICHTUNGEN} Richtungen)"
{
  echo "Hochgeladen: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "Git: $(git rev-parse HEAD 2>/dev/null || echo unbekannt) (Arbeitsordner mit nicht committeten Änderungen)"
  echo "Erwarteter Stempel: $(cat "${STAGE}/stempel_erwartet.txt"), Richtungen ${RICHTUNGEN}"
} > "${STAGE}/upload_info.txt"
if [[ "${NUR_LOKAL}" == "1" ]]; then
  echo "NUR_LOKAL=1: keine Verbindung, nichts hochgeladen. Kopie: ${STAGE}$([[ "${KEEP_STAGE}" == 1 ]] || echo ' (wird gelöscht)')"
  exit 0
fi

echo "SSH-Verbindung zu ${REMOTE_HOST} öffnen ..."
echo "Hinweis: Bei der Passworteingabe werden keine Zeichen angezeigt."
ssh -M -S "${CONTROL_SOCKET}" -o ControlPersist=600 -fnNT "${REMOTE_HOST}"
remote() { ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" "$@"; }

echo "Cluster prüfen: Umgebung, Slurm, laufende Jobs, früherer Upload ..."
remote "test -x '${REMOTE_PYTHON}' && command -v sbatch >/dev/null && command -v sha256sum >/dev/null"
RUNNING="$(remote "squeue -h -u \"\${USER}\" -n h6-t1 -o '%i %T'" || true)"
if [[ -n "${RUNNING}" ]]; then
  echo "Es läuft oder wartet schon ein Job h6-t1: ${RUNNING}" >&2
  echo "Erst abwarten (oder selbst mit scancel beenden); zwei Jobs würden dieselben Szenen rechnen." >&2
  exit 1
fi
if remote "test -f '${REMOTE_DIR}/upload_manifest.sha256'"; then
  if remote "cat '${REMOTE_DIR}/upload_manifest.sha256'" | cmp -s - "${STAGE}/upload_manifest.sha256"; then
    echo "Früherer Upload ist identisch; es geht dort weiter."
  else
    # Ohne Ergebnisse (etwa nach CHECK_ONLY=1) darf der Code erneuert werden; mit Ergebnissen nicht,
    # sonst stammten die Szenen eines Laufs aus verschiedenem Code.
    RESULTS="$(remote "find '${REMOTE_DIR}/${ZIEL}/teile' -name 'szene_*.npz' 2>/dev/null | wc -l" | tr -d ' ')"
    echo "Im Serverordner liegt ein früherer Upload mit anderem Stand:"
    remote "cat '${REMOTE_DIR}/upload_manifest.sha256'" | diff - "${STAGE}/upload_manifest.sha256" | head -20 || true
    if [[ "${RESULTS}" != "0" ]]; then
      echo "Dort liegen schon ${RESULTS} gerechnete Szenen-Dateien; nichts ersetzt." >&2
      echo "Mit demselben Code weitermachen oder bewusst neu anfangen: anderen MOFLOW_REMOTE_DIR wählen." >&2
      exit 1
    fi
    echo "Noch keine Ergebnisse dort; der Upload wird erneuert."
  fi
fi

echo "Hochladen nach ${REMOTE_HOST}:${REMOTE_DIR} ..."
remote "mkdir -p '${REMOTE_DIR}/logs'"
rsync -az --checksum --files-from="${STAGE}/dateien.txt" -e "ssh -S ${CONTROL_SOCKET}" "${STAGE}/paket/" "${REMOTE_HOST}:${REMOTE_DIR}/"
rsync -az -e "ssh -S ${CONTROL_SOCKET}" "${STAGE}/upload_manifest.sha256" "${STAGE}/upload_info.txt" "${REMOTE_HOST}:${REMOTE_DIR}/"

echo "Auf dem Cluster prüfen: Prüfsummen, Skript-Syntax, Pakete, Importpfade, Stempel (etwa 1 Minute) ..."
remote "cd '${REMOTE_DIR}' && sha256sum --quiet -c upload_manifest.sha256 && bash -n '${JOB}' && \
  export PYTHONPATH=\"\$(pwd):\$(pwd)/src\" PYTHONNOUSERSITE=1 && \
  '${REMOTE_PYTHON}' -c 'import os, numpy, torch, simple_social_step, pedestrian_fm, saliency.runtime, spdiff_baseline.compare, agent_based_pedestrians.run_train, moflow_objectives.behavior, model_comparison.explain_t1_run; \
mods = (simple_social_step, pedestrian_fm, saliency.runtime, spdiff_baseline.compare, agent_based_pedestrians.run_train, moflow_objectives.behavior, model_comparison.explain_t1_run); \
here = os.getcwd(); bad = [m.__file__ for m in mods if not os.path.realpath(m.__file__).startswith(os.path.realpath(here) + os.sep)]; \
print(\"numpy\", numpy.__version__, \"torch\", torch.__version__); \
assert not bad, f\"Module außerhalb des Ordners: {bad}\"'"
# In einen frischen Zwischenordner: Der Job schreibt den echten Stempel selbst (mit demselben Code, derselbe Inhalt).
remote "cd '${REMOTE_DIR}' && T=\"\$(mktemp -d)\" && PYTHONPATH=\"\$(pwd):\$(pwd)/src\" PYTHONNOUSERSITE=1 \
  OMP_NUM_THREADS=1 '${REMOTE_PYTHON}' -m model_comparison.explain_t1_run --modelle gru --nur-stempel \
  --richtungen '${RICHTUNGEN}' --output-dir \"\${T}/stempel\"; S=\$?; [ -n \"\${T:-}\" ] && rm -rf \"\${T}\"; exit \${S}" \
  | stamp_of > "${STAGE}/stempel_server.txt"
echo "Stempel auf dem Server: $(cat "${STAGE}/stempel_server.txt")"
if [[ ! -s "${STAGE}/stempel_server.txt" ]] || ! cmp -s "${STAGE}/stempel_erwartet.txt" "${STAGE}/stempel_server.txt"; then
  echo "Stempel auf dem Server weicht vom lokalen ab (oder fehlt); nichts eingereicht." >&2
  exit 1
fi
if remote "test -f '${REMOTE_DIR}/${ZIEL}/lauf.json'" && \
   ! remote "grep -q '\"stamp_id\": \"$(cat "${STAGE}/stempel_erwartet.txt")\"' '${REMOTE_DIR}/${ZIEL}/lauf.json'"; then
  echo "Im Serverordner liegt schon ein lauf.json mit anderem Stempel (etwa mit anderem RICHTUNGEN); nichts eingereicht." >&2
  exit 1
fi
echo "Stempel gleich. Server bereit."
DONE="$(remote "find '${REMOTE_DIR}/${ZIEL}/teile' -name 'szene_*.npz' ! -name '*.tmp.npz' 2>/dev/null | wc -l" | tr -d ' ')"
echo "Schon fertig auf dem Server: ${DONE} von 567 Szenen-Dateien (9 Modelle × 63 Szenen)."

SBATCH_ARGS="--cpus-per-task=${PROZESSE} --mem=${SPEICHER_GB}G --export=ALL,PROZESSE=${PROZESSE},MOFLOW_ENV_DIR=${REMOTE_ENV},RICHTUNGEN=${RICHTUNGEN}"
[[ "${MIT_GPU}" == "1" ]] && SBATCH_ARGS="${SBATCH_ARGS} --gres=gpu:1,gpu_mem:12G,ccc:75"
echo "Slurm fragen, ob es den Job so annimmt (sbatch --test-only, reicht nichts ein) ..."
if ! remote "cd '${REMOTE_DIR}' && sbatch --test-only ${SBATCH_ARGS} '${JOB}'" 2>&1; then
  echo "Slurm nimmt den Job so nicht an. Partitionen:" >&2
  remote "sinfo -s" >&2 || true
  echo "Vielleicht verlangt der Cluster eine GPU: noch einmal mit MIT_GPU=1." >&2
  exit 1
fi

if [[ "${CHECK_ONLY}" == "1" ]]; then
  echo "CHECK_ONLY=1: nichts eingereicht."
  exit 0
fi
JOB_ID="$(remote "cd '${REMOTE_DIR}' && sbatch --parsable ${SBATCH_ARGS} '${JOB}'")"
echo "Eingereicht: Job ${JOB_ID} (${PROZESSE} Prozesse auf CPU, ${SPEICHER_GB} GB, Zeitlimit 8 h, ${RICHTUNGEN} Richtungen$([[ "${MIT_GPU}" == 1 ]] && echo ', mit GPU-Belegung'))."
echo "Nach etwa 10 Minuten sollte im Log „Probe bestanden“ stehen:"
echo "  ssh ${REMOTE_HOST} \"squeue -j ${JOB_ID}; tail -n 30 ${REMOTE_DIR}/logs/h6-t1-${JOB_ID}.out\""
echo "Abholen: bash model_comparison/server/download_explain_t1.sh"
