#!/bin/bash
# Nachbarrose bei t+1 für SPDiff v1 (Wunsch vom 03.12.2026) auf dem Cluster rechnen. Gleicher Lauf wie
# nachbarrose_t1_punkt vom 27.11. (Stempel 48f8d911ca5d123a: nur letzter Punkt, 24 Richtungen, 10/30/50 cm, 63
# val-Szenen), nur das Modell SPDiff kommt dazu. Auf einer GPU (ROSE_GERAET=cuda), nur val, feste Gewichte. Auf den
# CPU-Kernen des Clusters wäre es zu langsam: Szene 12 (16 Personen) braucht auf dem Mac 356 s, die Rechenzeit wächst
# etwa mit Personen^2,4; die größte Szene (89 Personen) allein bräuchte auf dem Cluster 19–37 h.
#
#   CHECK_ONLY=1 bash model_comparison/server/submit_nachbarrose_spdiff.sh   # hochladen und prüfen, nichts einreichen
#   bash model_comparison/server/submit_nachbarrose_spdiff.sh                # hochladen, prüfen, Job einreichen
#   bash model_comparison/server/download_nachbarrose_spdiff.sh              # Ergebnisse abholen (auch zwischendurch)
#
# Alles landet in einem eigenen Serverordner (Standard /work/benutzer/MoFlow_rose_spdiff); die Ordner früherer Läufe
# bleiben unberührt. Hochgeladen werden: Code (acht Ordner, nur .py/.yml/.yaml/.json/.npz/.sh/.job), die
# Aufgabenliste, bi2009 train und val (kein test), der eingefrorene SPDiff-Checkpoint (E1) mit Manifest, lauf.json des
# Laufs vom 27.11. (der Job prüft damit den Stempel) und als Probe-Referenz Szene 12 mit SPDiff, lokal gerechnet
# (nachbarrose_t1_punkt_spdiff_referenz/). Eine Prüfsummenliste wird mitgeschickt und auf dem Server gegengeprüft.
#
# Vor dem Einreichen berechnet der Server den Laufstempel. Er muss dem lokal aus derselben Kopie berechneten und dem
# Stempel des Laufs vom 27.11. entsprechen, sonst wird nichts eingereicht. Der Job rechnet zuerst Szene 12 und prüft
# sie gegen die lokale Referenz (model_comparison.server.rose_probe_check); erst dann folgen die 32 Teile. Nach dem
# Zeitlimit einfach noch einmal aufrufen: Gleicher Code und gleicher Stempel, fertige Szenen bleiben.
#
# Variablen: MOFLOW_REMOTE_HOST, MOFLOW_REMOTE_DIR (Standard /work/benutzer/MoFlow_rose_spdiff), MOFLOW_ENV_DIR
# (Standard /work/benutzer/moflow-env), GERAET (cuda, Standard, mit einer GPU ab 12 GB; oder cpu), PROZESSE (Prozesse,
# die sich die eine GPU teilen, und CPU-Kerne; Standard 4), SPEICHER_GB (Standard 2 je Prozess + 8), ZEIT (Zeitlimit,
# Standard 14:00:00), CHECK_ONLY=1, NUR_LOKAL=1 (nur Tests, Kopie und Stempel hier, keine Verbindung), MOFLOW_STAGE
# (Ordner für die Kopie, wird dann nicht gelöscht). Das Passwort wird einmal abgefragt.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow_rose_spdiff}"
REMOTE_ENV="${MOFLOW_ENV_DIR:-/work/benutzer/moflow-env}"
REMOTE_PYTHON="${REMOTE_ENV}/bin/python"
GERAET="${GERAET:-cuda}"
PROZESSE="${PROZESSE:-4}"
SPEICHER_GB="${SPEICHER_GB:-}"
ZEIT="${ZEIT:-14:00:00}"
CHECK_ONLY="${CHECK_ONLY:-0}"
NUR_LOKAL="${NUR_LOKAL:-0}"
ZIEL="outputs/abschluss_20261115/nachbarrose_t1_punkt"
REFERENZ="outputs/abschluss_20261115/nachbarrose_t1_punkt_spdiff_referenz"
AUFGABEN="model_comparison/server/nachbarrose_t1_spdiff_aufgaben.txt"
JOB="model_comparison/server/nachbarrose_t1.job"
EINSTELLUNG="--richtungen 24 --verschiebungen 0.1 0.3 0.5 --verschiebungsart punkt"
LOCAL_PYTHON="${PROJECT_DIR}/.venv/bin/python"

if [[ ! "${REMOTE_HOST}" =~ ^[A-Za-z0-9_.@-]+$ ]] || [[ ! "${REMOTE_DIR}" =~ ^/[A-Za-z0-9_./-]+$ ]] ||
   [[ ! "${REMOTE_ENV}" =~ ^/[A-Za-z0-9_./-]+$ ]] || [[ ! "${PROZESSE}" =~ ^[1-9][0-9]?$ ]] ||
   [[ ! "${SPEICHER_GB:-8}" =~ ^[1-9][0-9]{0,2}$ ]] || [[ ! "${ZEIT}" =~ ^[0-9]{1,2}:[0-5][0-9]:[0-5][0-9]$ ]] ||
   [[ ! "${GERAET}" =~ ^(cuda|cpu)$ ]] || [[ ! "${CHECK_ONLY}" =~ ^[01]$ ]] || [[ ! "${NUR_LOKAL}" =~ ^[01]$ ]]; then
  echo "Ungültiger Host, Serverpfad, Umgebungspfad, PROZESSE, SPEICHER_GB, ZEIT, GERAET, CHECK_ONLY oder NUR_LOKAL." >&2
  exit 2
fi
if (( PROZESSE > 64 )); then
  echo "PROZESSE höchstens 64." >&2
  exit 2
fi
SPEICHER_GB="${SPEICHER_GB:-$((2 * PROZESSE + 8))}"
case "${REMOTE_DIR%/}" in
  /work/benutzer/MoFlow|/work/benutzer/MoFlow_abschluss|/work/benutzer/MoFlow_kreis|/work/benutzer/MoFlow_h6t1)
    echo "Bitte nicht in ${REMOTE_DIR} (Ordner früherer Läufe); eigener Ordner, z. B. /work/benutzer/MoFlow_rose_spdiff." >&2
    exit 2 ;;
esac
[[ -x "${LOCAL_PYTHON}" ]] || { echo "Lokale Umgebung .venv fehlt." >&2; exit 2; }

cd "${PROJECT_DIR}"
test -f "${REFERENZ}/teile/spdiff/szene_0012.npz" ||
  { echo "Probe-Referenz fehlt: erst Szene 12 lokal rechnen (Befehl in ${REFERENZ}/LIESMICH.md)." >&2; exit 2; }
ERWARTET="$("${LOCAL_PYTHON}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["stamp_id"])' "${ZIEL}/lauf.json")"
if [[ -n "${MOFLOW_STAGE:-}" ]]; then
  STAGE="${MOFLOW_STAGE}"
  [[ ! -e "${STAGE}" ]] || [[ -z "$(ls -A "${STAGE}")" ]] || { echo "MOFLOW_STAGE ${STAGE} ist nicht leer." >&2; exit 2; }
  mkdir -p "${STAGE}"
  KEEP_STAGE=1
else
  STAGE="$(mktemp -d)"
  KEEP_STAGE=0
fi
CONTROL_SOCKET="$(mktemp -u /tmp/moflow-rose-ssh.XXXXXXXX)"
close_connection() {
  ssh -S "${CONTROL_SOCKET}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true
  rm -f "${CONTROL_SOCKET}"
  [[ "${KEEP_STAGE}" == 1 ]] || rm -rf "${STAGE}"
}
trap close_connection EXIT

echo "Lokal: Tests, Probe-Prüfung gegen sich selbst, Dateiliste, erwarteter Stempel ..."
"${LOCAL_PYTHON}" -m pytest -q -p no:cacheprovider model_comparison/tests/test_explain_t1.py model_comparison/tests/test_explain.py \
  model_comparison/tests/test_rose_probe_check.py
PYTHONPATH="${PROJECT_DIR}:${PROJECT_DIR}/src" "${LOCAL_PYTHON}" -m model_comparison.server.rose_probe_check \
  --referenz "${REFERENZ}" --probe "${REFERENZ}" --modell spdiff --szene 12 > /dev/null
"${LOCAL_PYTHON}" - "${STAGE}" "${ZIEL}" "${REFERENZ}" "${AUFGABEN}" <<'PY'
import hashlib
import json
import shutil
import sys
from pathlib import Path

stage, target, reference, tasks = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
code_dirs = ("agent_based_pedestrians", "model_comparison", "moflow_objectives", "moflow_official", "saliency",
             "simple_social_step", "spdiff_baseline", "src")
suffixes = {".py", ".yml", ".yaml", ".json", ".npz", ".sh", ".job"}
skip = {"__pycache__", ".pytest_cache", "images", "outputs", "pedestrian_fm.egg-info"}
files = [path for folder in code_dirs for path in sorted(Path(folder).rglob("*"))
         if path.is_file() and path.suffix in suffixes and not skip & set(path.parts)]
files.append(tasks)
files += [Path("data/interim/moflow_bi2009/original/bi2009") / f"bi2009_{split}.pkl" for split in ("train", "val")]
# Wie thinning_run.CHECKPOINTS["spdiff"] (E1: v1 eingefroren).
checkpoint = Path("outputs/spdiff_baseline/full_seed42_server_20261027/checkpoint_best.pt")
files += [checkpoint, checkpoint.parent / "run_manifest.json"]
files += [target / "lauf.json", reference / "lauf.json", reference / "teile" / "spdiff" / "szene_0012.npz"]
missing = [str(path) for path in files if not path.is_file()]
if missing:
    sys.exit(f"Fehlt lokal: {missing}")
if any(path.name.endswith("_test.pkl") for path in files):
    sys.exit("test darf nicht hochgeladen werden")
# Referenz und Lauf müssen denselben Stempel tragen, die Referenz denselben Checkpoint.
stamps = {json.loads((folder / "lauf.json").read_text(encoding="utf-8"))["stamp_id"] for folder in (target, reference)}
if len(stamps) != 1:
    sys.exit(f"Referenz und Lauf haben verschiedene Stempel: {sorted(stamps)}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


import numpy as np  # noqa: E402

meta = json.loads(str(np.load(reference / "teile" / "spdiff" / "szene_0012.npz")["meta"]))
if meta["checkpoint"]["sha256"] != sha256(checkpoint):
    sys.exit("Die Probe-Referenz stammt von einem anderen SPDiff-Checkpoint")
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
# Stempel mit genau dem Code aus der Kopie (in einen Zwischenordner): prüft zugleich, dass dem Paket keine Datei fehlt.
stamp_of() { sed -n 's/^lauf\.json: Stempel \([0-9a-f]\{16\}\) .*/\1/p'; }
# shellcheck disable=SC2086
(cd "${STAGE}/paket" && PYTHONPATH="${STAGE}/paket:${STAGE}/paket/src" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 \
  "${LOCAL_PYTHON}" -W ignore -m model_comparison.explain_t1_run --modelle spdiff --nur-stempel ${EINSTELLUNG} \
  --output-dir "${STAGE}/stempel") | stamp_of > "${STAGE}/stempel_erwartet.txt"
[[ -s "${STAGE}/stempel_erwartet.txt" ]] || { echo "Lokaler Stempel fehlgeschlagen." >&2; exit 1; }
if [[ "$(cat "${STAGE}/stempel_erwartet.txt")" != "${ERWARTET}" ]]; then
  echo "Stempel aus der Kopie $(cat "${STAGE}/stempel_erwartet.txt") ≠ Stempel des Laufs vom 27.11. ${ERWARTET}." >&2
  exit 1
fi
echo "Erwarteter Stempel: ${ERWARTET} (gleich dem Lauf vom 27.11.)"
{
  echo "Hochgeladen: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "Git: $(git rev-parse HEAD 2>/dev/null || echo unbekannt) (Arbeitsordner mit nicht committeten Änderungen)"
  echo "Erwarteter Stempel: ${ERWARTET}, Modell spdiff, Aufgaben ${AUFGABEN}"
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
RUNNING="$(remote "squeue -h -u \"\${USER}\" -n nachbarrose-t1 -o '%i %T'" || true)"
if [[ -n "${RUNNING}" ]]; then
  echo "Es läuft oder wartet schon ein Job nachbarrose-t1: ${RUNNING}" >&2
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
  '${REMOTE_PYTHON}' -c 'import os, numpy, torch, pedestrian_fm, spdiff_baseline.compare, model_comparison.explain_t1_run, model_comparison.server.rose_probe_check; \
mods = (pedestrian_fm, spdiff_baseline.compare, model_comparison.explain_t1_run, model_comparison.server.rose_probe_check); \
here = os.getcwd(); bad = [m.__file__ for m in mods if not os.path.realpath(m.__file__).startswith(os.path.realpath(here) + os.sep)]; \
print(\"numpy\", numpy.__version__, \"torch\", torch.__version__); \
assert not bad, f\"Module außerhalb des Ordners: {bad}\"'"
# In einen frischen Zwischenordner: Der Job prüft den Stempel selbst noch einmal gegen das hochgeladene lauf.json.
remote "cd '${REMOTE_DIR}' && T=\"\$(mktemp -d)\" && PYTHONPATH=\"\$(pwd):\$(pwd)/src\" PYTHONNOUSERSITE=1 \
  OMP_NUM_THREADS=1 '${REMOTE_PYTHON}' -W ignore -m model_comparison.explain_t1_run --modelle spdiff --nur-stempel \
  ${EINSTELLUNG} --output-dir \"\${T}/stempel\"; S=\$?; [ -n \"\${T:-}\" ] && rm -rf \"\${T}\"; exit \${S}" \
  | stamp_of > "${STAGE}/stempel_server.txt"
echo "Stempel auf dem Server: $(cat "${STAGE}/stempel_server.txt")"
if [[ ! -s "${STAGE}/stempel_server.txt" ]] || ! cmp -s "${STAGE}/stempel_erwartet.txt" "${STAGE}/stempel_server.txt"; then
  echo "Stempel auf dem Server weicht vom lokalen ab (oder fehlt); nichts eingereicht." >&2
  exit 1
fi
echo "Stempel gleich. Server bereit."
DONE="$(remote "find '${REMOTE_DIR}/${ZIEL}/teile/spdiff' -name 'szene_*.npz' ! -name '*.tmp.npz' 2>/dev/null | wc -l" | tr -d ' ')"
echo "Schon fertig auf dem Server: ${DONE} von 63 Szenen."

SBATCH_ARGS="--cpus-per-task=${PROZESSE} --mem=${SPEICHER_GB}G --time=${ZEIT} --export=ALL,PROZESSE=${PROZESSE},MOFLOW_ENV_DIR=${REMOTE_ENV},ROSE_ART=punkt,ROSE_AUFGABEN=${AUFGABEN},ROSE_PROBE_REFERENZ=${REFERENZ},ROSE_GERAET=${GERAET}"
# Wie bei den früheren SPDiff-Läufen auf diesem Cluster.
[[ "${GERAET}" == cuda ]] && SBATCH_ARGS="${SBATCH_ARGS} --gres=gpu:1,gpu_mem:12G,ccc:75"
echo "Slurm fragen, ob es den Job so annimmt (sbatch --test-only, reicht nichts ein) ..."
if ! remote "cd '${REMOTE_DIR}' && sbatch --test-only ${SBATCH_ARGS} '${JOB}'" 2>&1; then
  echo "Slurm nimmt den Job so nicht an. Partitionen:" >&2
  remote "sinfo -s" >&2 || true
  exit 1
fi

if [[ "${CHECK_ONLY}" == "1" ]]; then
  echo "CHECK_ONLY=1: nichts eingereicht."
  exit 0
fi
JOB_ID="$(remote "cd '${REMOTE_DIR}' && sbatch --parsable ${SBATCH_ARGS} '${JOB}'")"
echo "Eingereicht: Job ${JOB_ID} (SPDiff, ${PROZESSE} Prozesse auf ${GERAET}, ${SPEICHER_GB} GB, Zeitlimit ${ZEIT})."
echo "Sobald der Job läuft, sollte nach wenigen Minuten im Log „Probe … bestanden“ stehen:"
echo "  ssh ${REMOTE_HOST} \"squeue -j ${JOB_ID}; tail -n 30 ${REMOTE_DIR}/logs/nachbarrose-t1-${JOB_ID}.out\""
echo "Abholen: bash model_comparison/server/download_nachbarrose_spdiff.sh"
