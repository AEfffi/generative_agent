#!/bin/bash
# Lädt agent_based_pedestrians auf den Cluster, prüft dort Daten, Pakete und Tests und reicht die Läufe ein.
#
#   CHECK_ONLY=1 bash agent_based_pedestrians/server/submit.sh        # nur hochladen und prüfen
#   bash agent_based_pedestrians/server/submit.sh                      # Hauptreihe einreichen
#
# Einstellbar über Umgebungsvariablen (Standard = Hauptreihe nach dem Pilot vom 13.11.):
#   RUN_LABEL    Ordnername unter outputs/agent_based_pedestrians/ (Standard reihe_<Datum>)
#   RUNS         "ego_all joint"            auch: ego_first
#   KERNELS      "distance"                  auch: approach (im Pilot ohne Vorteil)
#   NEIGHBOR_HISTORY "0 1"                   0 = nur jetziger Stand der Nachbarn, 1 = Zusammenfassung ihrer Bahn,
#                                            2 = ihre acht Punkte direkt (Laufname mit _track)
#   FILL_HISTORY "0"                         1 = fehlende frühere Punkte mit der ersten beobachteten Position füllen,
#                                            Geschwindigkeit null (Laufname mit _fill); "0 1" reicht beides ein
#   EXIT_SPEED   "-"                         Versuch zum Austritt (nur ego_*): "-" = kein Lernziel, 0 = bleibt stehen,
#                                            420 = geht mit 420 m/s weiter (Laufname mit _exit0, _exit420);
#                                            "0 420" reicht beides ein
#   SEEDS        "42 43 44"
#   VARIANT      full                        oder no_social, no_walls (Kontrollen); "full no_walls" reicht beides ein
#   OWN_POSITION absolute                    eigene Bahn absolut oder relative (zum eigenen jetzigen Punkt; Laufname
#                                            mit _rel): Dann kennt die Policy ihren Ort nur über die Wände.
#                                            "absolute relative" reicht beides ein
#   BANDWIDTH    1.5                         Kernweite der Nachbarn in m (Laufname mit _bw<v>, außer bei 1.5);
#                                            "1.5 3" reicht beides ein
#   EPOCHS       16      LR_SCHEDULE cosine  DEVICE cuda   GPU_GRES (leer = wie im Job)
#   VAL_EVERY    1                           Validierung nach jeder so vielten Epoche (und nach der letzten)
#   SKIP_EXISTING 0                          1 = Läufe, die es auf dem Server schon gibt, überspringen statt abbrechen;
#                                            so ergänzt ein Aufruf eine Reihe um neue Seeds oder Varianten
#
# Nur der nächste Schritt je Zeitpunkt (ego_first) sieht je Epoche ein Zwölftel der Zielpunkte von ego_all und
# braucht entsprechend mehr Epochen, zum Beispiel:
#   RUNS="ego_first" NEIGHBOR_HISTORY="2" FILL_HISTORY="0 1" EPOCHS=96 VAL_EVERY=8 bash .../submit.sh
#
# Je Kombination entsteht ein Lauf <RUN>_<KERNEL>[_nh|_track][_fill][_exit<v>][_bw<v>][_rel][_<VARIANT>]_seed<SEED>
# (Variante nur bei Kontrollen). Ein vorhandener Laufordner wird nie überschrieben. Die SSH-Verbindung fragt einmal nach dem Passwort.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="${MOFLOW_REMOTE_DIR:-/work/benutzer/MoFlow}"
REMOTE_PYTHON="${MOFLOW_REMOTE_PYTHON:-/work/benutzer/moflow-env/bin/python}"
RUN_LABEL="${RUN_LABEL:-reihe_$(date +%Y%m%d)}"
RUNS="${RUNS:-ego_all joint}"
KERNELS="${KERNELS:-distance}"
NEIGHBOR_HISTORY="${NEIGHBOR_HISTORY:-0 1}"
FILL_HISTORY="${FILL_HISTORY:-0}"
EXIT_SPEED="${EXIT_SPEED:--}"
SEEDS="${SEEDS:-42 43 44}"
VARIANT="${VARIANT:-full}"
BANDWIDTH="${BANDWIDTH:-1.5}"
OWN_POSITION="${OWN_POSITION:-absolute}"
EPOCHS="${EPOCHS:-16}"
VAL_EVERY="${VAL_EVERY:-1}"
LR_SCHEDULE="${LR_SCHEDULE:-cosine}"
DEVICE="${DEVICE:-cuda}"
GPU_GRES="${GPU_GRES:-}"
CHECK_ONLY="${CHECK_ONLY:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
CONTROL_SOCKET="/tmp/agent-ped-${USER}-$$"
LOCAL_PYTHON="${PROJECT_DIR}/.venv/bin/python"
[[ -x "${LOCAL_PYTHON}" ]] || LOCAL_PYTHON="python3"

for run in ${RUNS}; do
  case "${run}" in
    ego_all|ego_first|joint) ;;
    *) echo "Unbekannter Lauf: ${run} (erlaubt: ego_all, ego_first, joint)" >&2; exit 2 ;;
  esac
done
for kernel in ${KERNELS}; do
  case "${kernel}" in distance|approach) ;; *) echo "Unbekannter Kern: ${kernel}" >&2; exit 2 ;; esac
done
for history in ${NEIGHBOR_HISTORY}; do
  case "${history}" in 0|1|2) ;; *) echo "NEIGHBOR_HISTORY braucht 0, 1 oder 2: ${history}" >&2; exit 2 ;; esac
done
for fill in ${FILL_HISTORY}; do
  case "${fill}" in 0|1) ;; *) echo "FILL_HISTORY braucht 0 oder 1: ${fill}" >&2; exit 2 ;; esac
done
for speed in ${EXIT_SPEED}; do
  [[ "${speed}" == "-" || "${speed}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "EXIT_SPEED braucht - oder eine Zahl ab 0: ${speed}" >&2; exit 2; }
  if [[ "${speed}" != "-" && " ${RUNS} " == *" joint "* ]]; then
    echo "EXIT_SPEED gibt es nur für ego_all und ego_first, nicht für joint" >&2; exit 2
  fi
done
[[ "${EPOCHS}" =~ ^[0-9]+$ && "${VAL_EVERY}" =~ ^[1-9][0-9]*$ ]] || { echo "EPOCHS und VAL_EVERY müssen Zahlen sein" >&2; exit 2; }
for variant in ${VARIANT}; do
  case "${variant}" in full|no_social|no_walls) ;; *) echo "Unbekannte Variante: ${variant}" >&2; exit 2 ;; esac
done
for own in ${OWN_POSITION}; do
  case "${own}" in absolute|relative) ;; *) echo "OWN_POSITION braucht absolute oder relative: ${own}" >&2; exit 2 ;; esac
done
for width in ${BANDWIDTH}; do
  [[ "${width}" =~ ^[0-9]+(\.[0-9]+)?$ && "${width}" != "0" ]] || { echo "BANDWIDTH braucht Zahlen über 0: ${width}" >&2; exit 2; }
done
for seed in ${SEEDS}; do
  [[ "${seed}" =~ ^[0-9]+$ ]] || { echo "SEEDS müssen Zahlen sein: ${seed}" >&2; exit 2; }
done

cd "${PROJECT_DIR}"
echo "Lokale Prüfung: Tests ..."
"${LOCAL_PYTHON}" -m pytest -q -p no:cacheprovider -p no:warnings agent_based_pedestrians/tests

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
  test -f '${REMOTE_DIR}/data/interim/moflow_bi2009/original/bi2009/bi2009_val.pkl'"

name_of() {  # Laufname aus Lauf, Kern, Nachbarhistorie, Seed, Auffüllen, Austrittsziel, Variante, Kernweite, eigene Bahn
  local suffix=""
  [[ "$3" == "1" ]] && suffix="_nh"
  [[ "$3" == "2" ]] && suffix="_track"
  [[ "$5" == "1" ]] && suffix="${suffix}_fill"
  [[ "$6" != "-" ]] && suffix="${suffix}_exit$6"
  [[ "$8" != "1.5" ]] && suffix="${suffix}_bw$8"
  [[ "$9" == "relative" ]] && suffix="${suffix}_rel"
  [[ "$7" != "full" ]] && suffix="${suffix}_$7"
  echo "$1_$2${suffix}_seed$4"
}
EXISTING=" "  # Namen vorhandener Läufe, mit Leerzeichen umrahmt
PLANNED=0
for run in ${RUNS}; do for kernel in ${KERNELS}; do for history in ${NEIGHBOR_HISTORY}; do for fill in ${FILL_HISTORY}; do for speed in ${EXIT_SPEED}; do for variant in ${VARIANT}; do for width in ${BANDWIDTH}; do for own in ${OWN_POSITION}; do for seed in ${SEEDS}; do
  name="$(name_of "${run}" "${kernel}" "${history}" "${seed}" "${fill}" "${speed}" "${variant}" "${width}" "${own}")"
  target="outputs/agent_based_pedestrians/${RUN_LABEL}/${name}"
  if remote "test -e '${REMOTE_DIR}/${target}'"; then
    if [[ "${SKIP_EXISTING}" != "1" ]]; then
      echo "Es gibt schon ${target} auf dem Server. Anderen RUN_LABEL wählen oder SKIP_EXISTING=1 setzen." >&2
      exit 1
    fi
    EXISTING="${EXISTING}${name} "
    echo "  schon vorhanden, wird übersprungen: ${name}"
  else
    PLANNED=$((PLANNED + 1))
  fi
done; done; done; done; done; done; done; done; done
if (( PLANNED == 0 )); then
  echo "Alle gewählten Läufe gibt es schon in ${RUN_LABEL}; nichts einzureichen."
  exit 0
fi
echo "Neu einzureichen: ${PLANNED} Läufe."

echo "Hochladen: agent_based_pedestrians ..."
remote "mkdir -p '${REMOTE_DIR}/agent_based_pedestrians' '${REMOTE_DIR}/logs'"
rsync -az --exclude '__pycache__/' --exclude '*.pyc' -e "ssh -S ${CONTROL_SOCKET}" \
  ./agent_based_pedestrians/ "${REMOTE_HOST}:${REMOTE_DIR}/agent_based_pedestrians/"

echo "Auf dem Cluster prüfen: benötigte Pakete, Tests, Jobdatei ..."
# Datenlader wie bei den Teacher-Läufen: die zuletzt hochgeladene, eingefrorene Kopie von moflow_official, falls vorhanden.
remote "cd '${REMOTE_DIR}' && { test -d moflow_objectives_runtime/moflow_official && export MOFLOW_OFFICIAL_DIR='${REMOTE_DIR}/moflow_objectives_runtime/moflow_official' || true; } && bash -n agent_based_pedestrians/server/train.job && '${REMOTE_PYTHON}' -c \
  'from moflow_objectives.walls import measure_wall_bands, corridor_width_m, scene_points; \
from moflow_objectives.losses import anchor_nearest_neighbour, wall_crossing; \
import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available())' && \
  { if '${REMOTE_PYTHON}' -c 'import pytest' 2>/dev/null; then \
      '${REMOTE_PYTHON}' -m pytest -q -p no:cacheprovider -p no:warnings agent_based_pedestrians/tests; \
    else echo 'pytest fehlt auf dem Server: Tests übersprungen'; fi; } && \
  '${REMOTE_PYTHON}' -m agent_based_pedestrians.run_train --help >/dev/null && echo 'Server bereit.'"

if [[ "${CHECK_ONLY}" == "1" ]]; then
  echo "CHECK_ONLY=1: nichts eingereicht."
  exit 0
fi

GRES_ARGS=""
[[ -n "${GPU_GRES}" ]] && GRES_ARGS="--gres=${GPU_GRES}"
JOBS=()
for run in ${RUNS}; do
  case "${run}" in
    ego_all) mode="ego_one_step"; anchors="all" ;;
    ego_first) mode="ego_one_step"; anchors="first" ;;
    joint) mode="joint_rollout"; anchors="all" ;;
  esac
  for kernel in ${KERNELS}; do for history in ${NEIGHBOR_HISTORY}; do for fill in ${FILL_HISTORY}; do for speed in ${EXIT_SPEED}; do for variant in ${VARIANT}; do for width in ${BANDWIDTH}; do for own in ${OWN_POSITION}; do for seed in ${SEEDS}; do
    name="$(name_of "${run}" "${kernel}" "${history}" "${seed}" "${fill}" "${speed}" "${variant}" "${width}" "${own}")"
    [[ "${EXISTING}" == *" ${name} "* ]] && continue
    job_id="$(remote "cd '${REMOTE_DIR}' && sbatch --parsable --job-name=agent-${name} ${GRES_ARGS} \
      --export=ALL,MODE=${mode},ANCHORS=${anchors},KERNEL=${kernel},NEIGHBOR_HISTORY=${history},FILL_HISTORY=${fill},EXIT_SPEED=${speed},VARIANT=${variant},BANDWIDTH=${width},OWN_POSITION=${own},EPOCHS=${EPOCHS},VAL_EVERY=${VAL_EVERY},LR_SCHEDULE=${LR_SCHEDULE},SEED=${seed},DEVICE=${DEVICE},RUN_DIR=outputs/agent_based_pedestrians/${RUN_LABEL}/${name} \
      agent_based_pedestrians/server/train.job")"
    JOBS+=("${name}:${job_id}")
    echo "  ${name}: Job ${job_id}   Log: ${REMOTE_DIR}/logs/agent-${name}-${job_id}.out"
  done; done; done; done; done; done; done; done
done

echo
echo "Eingereicht: ${#JOBS[@]} Läufe -> outputs/agent_based_pedestrians/${RUN_LABEL}"
echo "Status:      ssh ${REMOTE_HOST} 'squeue -u \$USER -o \"%.10i %.34j %.8T %.10M %R\"'"
echo "Abholen:     RUN_LABEL=${RUN_LABEL} bash agent_based_pedestrians/server/download.sh"
