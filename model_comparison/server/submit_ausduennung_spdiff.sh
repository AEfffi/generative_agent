#!/bin/bash
# Ausdünnungskurve, Gruppe SPDiff, auf dem Cluster rechnen (10er-Stufen 0–80 %, Ziehungen 1/2/2/2/3/3/4/5/8).
#
#   CHECK_ONLY=1 bash model_comparison/server/submit_ausduennung_spdiff.sh   # hochladen und prüfen, nichts einreichen
#   bash model_comparison/server/submit_ausduennung_spdiff.sh                # hochladen, prüfen, Job einreichen
#   bash model_comparison/server/download_ausduennung_spdiff.sh              # Ergebnisse abholen (auch zwischendurch)
#
# Alles landet in einem eigenen Serverordner (Standard /work/benutzer/MoFlow_abschluss); der bisherige
# Server-Checkout /work/benutzer/MoFlow bleibt unberührt. Hochgeladen werden genau die Dateien, die der Lauf
# braucht: Code (sieben Ordner, nur .py/.yml/.yaml/.json/.npz/.sh/.job), bi2009 train und val (kein test),
# der SPDiff-Checkpoint und als Vergleich Szene 3 aus dem CPU-Lauf vom 15.11. Eine Prüfsummenliste wird
# mitgeschickt und auf dem Server gegengeprüft.
#
# Vor dem Einreichen schreibt der Server den Laufstempel (Daten, Checkpoint, Szenen, Kontaktgrenze, Stufen,
# Ziehungen, Gerät). Er muss genau dem lokal berechneten Stempel entsprechen, sonst wird nichts eingereicht.
# Nach dem Zeitlimit einfach noch einmal aufrufen: Gleicher Code und gleicher Stempel, fertige Szenen bleiben.
#
# Variablen: MOFLOW_REMOTE_HOST, MOFLOW_REMOTE_DIR (Standard /work/benutzer/MoFlow_abschluss),
# MOFLOW_ENV_DIR (Standard /work/benutzer/moflow-env), PROZESSE (Standard 6), CHECK_ONLY=1.
# Das Passwort wird einmal abgefragt.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow_abschluss}"
REMOTE_ENV="${MOFLOW_ENV_DIR:-/work/benutzer/moflow-env}"
REMOTE_PYTHON="${REMOTE_ENV}/bin/python"
PROZESSE="${PROZESSE:-6}"
CHECK_ONLY="${CHECK_ONLY:-0}"
STUFEN="0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8"
ZIEHUNGEN="1 2 2 2 3 3 4 5 8"
ZIEL="outputs/abschluss_20261115/ausduennung_10"
JOB="model_comparison/server/ausduennung_spdiff.job"
LOCAL_PYTHON="${PROJECT_DIR}/.venv/bin/python"

if [[ ! "${REMOTE_HOST}" =~ ^[A-Za-z0-9_.@-]+$ ]] || [[ ! "${REMOTE_DIR}" =~ ^/[A-Za-z0-9_./-]+$ ]] ||
   [[ ! "${REMOTE_ENV}" =~ ^/[A-Za-z0-9_./-]+$ ]] || [[ ! "${PROZESSE}" =~ ^[1-9][0-9]?$ ]] ||
   [[ ! "${CHECK_ONLY}" =~ ^[01]$ ]]; then
  echo "Ungültiger Host, Serverpfad, Umgebungspfad, PROZESSE oder CHECK_ONLY." >&2
  exit 2
fi
if [[ "${REMOTE_DIR%/}" == "/work/benutzer/MoFlow" ]]; then
  echo "Bitte nicht in den bisherigen Server-Checkout; eigener Ordner, z. B. /work/benutzer/MoFlow_abschluss." >&2
  exit 2
fi
[[ -x "${LOCAL_PYTHON}" ]] || { echo "Lokale Umgebung .venv fehlt." >&2; exit 2; }

cd "${PROJECT_DIR}"
STAGE="$(mktemp -d)"
CONTROL_SOCKET="$(mktemp -u /tmp/moflow-abschluss-ssh.XXXXXXXX)"
close_connection() {
  ssh -S "${CONTROL_SOCKET}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true
  rm -f "${CONTROL_SOCKET}"
  rm -rf "${STAGE}"
}
trap close_connection EXIT

echo "Lokal: Tests, Dateiliste, erwarteter Stempel ..."
"${LOCAL_PYTHON}" -m pytest -q -p no:cacheprovider model_comparison/tests/test_thinning.py model_comparison/tests/test_probe_check.py
"${LOCAL_PYTHON}" - "${STAGE}" <<'PY'
import hashlib
import shutil
import sys
from pathlib import Path

stage = Path(sys.argv[1])
code_dirs = ("agent_based_pedestrians", "model_comparison", "moflow_objectives", "moflow_official",
             "simple_social_step", "spdiff_baseline", "src")
suffixes = {".py", ".yml", ".yaml", ".json", ".npz", ".sh", ".job"}
skip = {"__pycache__", ".pytest_cache", "images", "outputs", "pedestrian_fm.egg-info"}
files = [path for folder in code_dirs for path in sorted(Path(folder).rglob("*"))
         if path.is_file() and path.suffix in suffixes and not skip & set(path.parts)]
files += [Path("data/interim/moflow_bi2009/original/bi2009") / f"bi2009_{split}.pkl" for split in ("train", "val")]
files += [Path("outputs/spdiff_baseline/full_seed42_server_20261027") / name for name in ("checkpoint_best.pt", "run_manifest.json")]
files += [Path("outputs/abschluss_20261115/ausduennung/lauf_spdiff.json"),
          Path("outputs/abschluss_20261115/ausduennung/teile/spdiff/szene_0003.npz")]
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
# shellcheck disable=SC2086
# Stempel mit genau dem Code aus der Kopie: prüft zugleich, dass dem Paket keine Datei fehlt.
EXPECTED="$(cd "${STAGE}/paket" && PYTHONPATH="${STAGE}/paket:${STAGE}/paket/src" PYTHONNOUSERSITE=1 \
  "${LOCAL_PYTHON}" -m model_comparison.thinning_run --gruppe spdiff --device cuda --nur-stempel \
  --output-dir "${STAGE}/stempel" --stufen ${STUFEN} --ziehungen ${ZIEHUNGEN} | sed -n 's/.*Stempel \([0-9a-f]*\) .*/\1/p')"
[[ "${EXPECTED}" =~ ^[0-9a-f]{16}$ ]] || { echo "Lokaler Stempel nicht lesbar." >&2; exit 1; }
echo "Erwarteter Stempel: ${EXPECTED}"
{
  echo "Hochgeladen: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "Git: $(git rev-parse HEAD 2>/dev/null || echo unbekannt)"
  echo "Erwarteter Stempel lauf_spdiff.json: ${EXPECTED}"
} > "${STAGE}/upload_info.txt"

echo "SSH-Verbindung zu ${REMOTE_HOST} öffnen ..."
echo "Hinweis: Bei der Passworteingabe werden keine Zeichen angezeigt."
ssh -M -S "${CONTROL_SOCKET}" -o ControlPersist=600 -fnNT "${REMOTE_HOST}"
remote() { ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" "$@"; }

echo "Cluster prüfen: Umgebung, Slurm, laufende Jobs, früherer Upload ..."
remote "test -x '${REMOTE_PYTHON}' && command -v sbatch >/dev/null && command -v sha256sum >/dev/null"
RUNNING="$(remote "squeue -h -u \"\${USER}\" -n ausduennung-spdiff -o '%i %T'" || true)"
if [[ -n "${RUNNING}" ]]; then
  echo "Es läuft oder wartet schon ein Job ausduennung-spdiff: ${RUNNING}" >&2
  echo "Erst abwarten (oder selbst mit scancel beenden); zwei Jobs würden dieselben Szenen rechnen." >&2
  exit 1
fi
if remote "test -f '${REMOTE_DIR}/upload_manifest.sha256'"; then
  if remote "cat '${REMOTE_DIR}/upload_manifest.sha256'" | cmp -s - "${STAGE}/upload_manifest.sha256"; then
    echo "Früherer Upload ist identisch; es geht dort weiter."
  else
    # Ohne Ergebnisse (etwa nach CHECK_ONLY=1) darf der Code erneuert werden; mit Ergebnissen nicht,
    # sonst stammten die Szenen eines Laufs aus verschiedenem Code.
    RESULTS="$(remote "find '${REMOTE_DIR}/outputs/abschluss_20261115/ausduennung_10/teile' \
      '${REMOTE_DIR}/outputs/abschluss_20261115/ausduennung_10_probe/teile' -name 'szene_*.npz' 2>/dev/null | wc -l" | tr -d ' ')"
    echo "Im Serverordner liegt ein früherer Upload mit anderem Stand:"
    remote "cat '${REMOTE_DIR}/upload_manifest.sha256'" | diff - "${STAGE}/upload_manifest.sha256" | head -20 || true
    if [[ "${RESULTS}" != "0" ]]; then
      echo "Dort liegen schon ${RESULTS} gerechnete Szenen; nichts ersetzt." >&2
      echo "Mit demselben Code weitermachen oder bewusst neu anfangen: anderen MOFLOW_REMOTE_DIR wählen." >&2
      exit 1
    fi
    echo "Noch keine gerechneten Szenen dort; der Upload wird erneuert."
  fi
fi

echo "Hochladen nach ${REMOTE_HOST}:${REMOTE_DIR} ..."
remote "mkdir -p '${REMOTE_DIR}/logs'"
rsync -az --checksum --files-from="${STAGE}/dateien.txt" -e "ssh -S ${CONTROL_SOCKET}" "${STAGE}/paket/" "${REMOTE_HOST}:${REMOTE_DIR}/"
rsync -az -e "ssh -S ${CONTROL_SOCKET}" "${STAGE}/upload_manifest.sha256" "${STAGE}/upload_info.txt" "${REMOTE_HOST}:${REMOTE_DIR}/"

echo "Auf dem Cluster prüfen: Prüfsummen, Job-Syntax, Pakete, Importpfade, Stempel ..."
STAMP_LINE="$(remote "cd '${REMOTE_DIR}' && sha256sum --quiet -c upload_manifest.sha256 && bash -n '${JOB}' && \
  export PYTHONPATH=\"\$(pwd):\$(pwd)/src\" PYTHONNOUSERSITE=1 && \
  '${REMOTE_PYTHON}' -c 'import os, numpy, torch, simple_social_step, pedestrian_fm, model_comparison.worldbuilder.suite, spdiff_baseline.compare, data.dataloader_juelich as d; \
here = os.getcwd(); paths = [m.__file__ for m in (simple_social_step, pedestrian_fm, model_comparison.worldbuilder.suite, spdiff_baseline.compare, d)]; \
bad = [p for p in paths if not os.path.realpath(p).startswith(os.path.realpath(here) + os.sep)]; \
print(\"numpy\", numpy.__version__, \"torch\", torch.__version__, \"cuda\", torch.version.cuda); \
assert not bad, f\"Module außerhalb des Ordners: {bad}\"' 1>&2 && \
  '${REMOTE_PYTHON}' -m model_comparison.thinning_run --gruppe spdiff --device cuda --nur-stempel \
    --output-dir '${ZIEL}' --stufen ${STUFEN} --ziehungen ${ZIEHUNGEN}")"
echo "${STAMP_LINE}"
GOT="$(printf '%s\n' "${STAMP_LINE}" | sed -n 's/.*Stempel \([0-9a-f]*\) .*/\1/p' | tail -n 1)"
if [[ "${GOT}" != "${EXPECTED}" ]]; then
  echo "Stempel auf dem Server (${GOT:-keiner}) weicht vom lokalen (${EXPECTED}) ab; nichts eingereicht." >&2
  echo "Vergleichen: ${REMOTE_DIR}/${ZIEL}/lauf_spdiff.json gegen den lokalen Stempel." >&2
  exit 1
fi
echo "Stempel gleich: ${GOT}. Server bereit."
DONE="$(remote "find '${REMOTE_DIR}/${ZIEL}/teile/spdiff' -name 'szene_*.npz' ! -name '*.tmp.npz' 2>/dev/null | wc -l" | tr -d ' ')"
echo "Schon fertig auf dem Server: ${DONE} von 125 Szenen."

if [[ "${CHECK_ONLY}" == "1" ]]; then
  echo "CHECK_ONLY=1: nichts eingereicht."
  exit 0
fi
JOB_ID="$(remote "cd '${REMOTE_DIR}' && sbatch --parsable --export=ALL,PROZESSE=${PROZESSE},MOFLOW_ENV_DIR=${REMOTE_ENV} '${JOB}'")"
echo "Eingereicht: Job ${JOB_ID} (${PROZESSE} Prozesse auf einer GPU, Zeitlimit 14 h)."
echo "Stand ansehen:  ssh ${REMOTE_HOST} \"squeue -j ${JOB_ID}; tail -n 30 ${REMOTE_DIR}/logs/ausduennung-spdiff-${JOB_ID}.out\""
echo "Abholen:        bash model_comparison/server/download_ausduennung_spdiff.sh"
