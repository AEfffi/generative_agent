#!/bin/bash
# Vom Laptop aus die Social-GRU (simple_social_step) hochladen und auf dem
# Cluster trainieren und auswerten lassen.
#
#   ./upload_and_submit_simple_social_step.sh both       # full + pairgate, ein Passwort
#   ./upload_and_submit_simple_social_step.sh vergleich  # 4 Varianten fuer den MoFlow-Vergleich
#   ./upload_and_submit_simple_social_step.sh            # Smoke: wenige Updates
#   ./upload_and_submit_simple_social_step.sh full       # regulaerer Lauf + Vergleich
#   ./upload_and_submit_simple_social_step.sh resume     # full fortsetzen
#   ./upload_and_submit_simple_social_step.sh analysis   # nur Auswertung von full
#   ./upload_and_submit_simple_social_step.sh nosocial   # trainierte Ablation ohne Nachbarpfad
#   ./upload_and_submit_simple_social_step.sh pairgate   # Variante mit gelerntem Paargewicht
#   SEED=7 ./upload_and_submit_simple_social_step.sh full   # weiterer Seed
#
# Laedt ausschliesslich das neue Paket, seinen Test und das Jobskript hoch.
# Vorhandene MoFlow-Dateien und -Checkpoints auf dem Cluster bleiben unberuehrt.

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REMOTE_HOST="${MOFLOW_REMOTE_HOST:-benutzer@cluster.example.org}"
REMOTE_DIR="/work/benutzer/MoFlow"
REMOTE_PYTHON="/work/benutzer/moflow-env/bin/python"
CONTROL_SOCKET="/tmp/moflow-social-gru-${USER}-$$"
MODE="${1:-smoke}"
SEED="${SEED:-42}"
RESUME=0
ANALYSIS_ONLY=0
NO_SOCIAL=0
PAIR_GATE=0

case "${MODE}" in
  smoke)
    PROFILE=smoke
    RUN_NAME="smoke_seed${SEED}"
    ;;
  full)
    PROFILE=full
    RUN_NAME="full_seed${SEED}"
    ;;
  resume)
    PROFILE=full
    RUN_NAME="full_seed${SEED}"
    RESUME=1
    ;;
  analysis)
    PROFILE=full
    RUN_NAME="full_seed${SEED}"
    ANALYSIS_ONLY=1
    ;;
  nosocial)
    PROFILE=full
    RUN_NAME="full_nosocial_seed${SEED}"
    NO_SOCIAL=1
    ;;
  pairgate)
    PROFILE=full
    RUN_NAME="full_pairgate_seed${SEED}"
    PAIR_GATE=1
    ;;
  both|vergleich)
    PROFILE=full
    RUN_NAME="full_seed${SEED}"
    ;;
  *)
    echo "Verwendung: $0 [smoke|full|resume|analysis|nosocial|pairgate|both|vergleich]" >&2
    exit 2
    ;;
esac

# Je Eintrag ein Slurm-Job: Laufname|PAIR_GATE|NO_SOCIAL|BANDWIDTH|SEED
# (leere Bandbreite = Wert aus config.yaml, 1,5 m).
JOBS=("${RUN_NAME}|${PAIR_GATE}|${NO_SOCIAL}||${SEED}")
if [ "${MODE}" = "both" ]; then
  JOBS=("full_seed${SEED}|0|0||${SEED}" "full_pairgate_seed${SEED}|1|0||${SEED}")
fi
if [ "${MODE}" = "vergleich" ]; then
  JOBS=(
    "full_bw10_seed42|0|0|1.0|42"
    "full_pairgate_bw10_seed42|1|0|1.0|42"
    "full_seed7|0|0||7"
    "full_seed123|0|0||123"
  )
fi

close_connection() {
  ssh -S "${CONTROL_SOCKET}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true
  rm -f "${CONTROL_SOCKET}"
}
trap close_connection EXIT

cd "${SCRIPT_DIR}"

echo "SSH-Verbindung zum Cluster oeffnen ..."
ssh -M -S "${CONTROL_SOCKET}" -o ControlPersist=240 -fnNT "${REMOTE_HOST}"

echo "Social-GRU-Code uebertragen ..."
rsync -av \
  -e "ssh -S ${CONTROL_SOCKET}" \
  --relative \
  ./simple_social_step/__init__.py \
  ./simple_social_step/common.py \
  ./simple_social_step/config.yaml \
  ./simple_social_step/data.py \
  ./simple_social_step/evaluate.py \
  ./simple_social_step/figures.py \
  ./simple_social_step/intervention.py \
  ./simple_social_step/metrics.py \
  ./simple_social_step/model.py \
  ./simple_social_step/moflow_reference.py \
  ./simple_social_step/person_influence.py \
  ./simple_social_step/moflow_person.py \
  ./simple_social_step/compare_gif.py \
  ./simple_social_step/README.md \
  ./simple_social_step/train.py \
  ./tests/test_simple_social_step.py \
  ./simple_social_step.job \
  "${REMOTE_HOST}:${REMOTE_DIR}/"

# Die vorverarbeiteten 2009-Szenen liegen nach dem F12-Lauf normalerweise schon
# auf dem Cluster. Nur wenn sie fehlen, die lokalen Pickles nachladen.
if ! ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" \
  "test -f '${REMOTE_DIR}/data/interim/moflow_bi2009/original/bi2009/bi2009_train.pkl'"; then
  echo "2009-Szenen fehlen auf dem Cluster, lade data/interim/moflow_bi2009 hoch ..."
  rsync -av -e "ssh -S ${CONTROL_SOCKET}" --relative \
    ./data/interim/moflow_bi2009/original/bi2009/ \
    "${REMOTE_HOST}:${REMOTE_DIR}/"
fi

echo "Remote-Code pruefen ..."
ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" \
  "cd '${REMOTE_DIR}' && bash -n simple_social_step.job && ${REMOTE_PYTHON} -m py_compile simple_social_step/*.py && ${REMOTE_PYTHON} -m pytest tests/test_simple_social_step.py -q"

for job in "${JOBS[@]}"; do
  IFS='|' read -r JOB_RUN JOB_PAIR_GATE JOB_NO_SOCIAL JOB_BANDWIDTH JOB_SEED <<< "${job}"
  echo "Job einreichen: ${JOB_RUN}, Profil ${PROFILE}, Seed ${JOB_SEED}, Bandbreite ${JOB_BANDWIDTH:-config}, RESUME=${RESUME}, ANALYSIS_ONLY=${ANALYSIS_ONLY}, NO_SOCIAL=${JOB_NO_SOCIAL}, PAIR_GATE=${JOB_PAIR_GATE} ..."
  ssh -S "${CONTROL_SOCKET}" "${REMOTE_HOST}" \
    "cd '${REMOTE_DIR}' && mkdir -p logs && sbatch --export=ALL,PROFILE='${PROFILE}',RUN_NAME='${JOB_RUN}',SEED='${JOB_SEED}',RESUME='${RESUME}',ANALYSIS_ONLY='${ANALYSIS_ONLY}',NO_SOCIAL='${JOB_NO_SOCIAL}',PAIR_GATE='${JOB_PAIR_GATE}',BANDWIDTH='${JOB_BANDWIDTH}' simple_social_step.job"
  echo "Ergebnisse spaeter holen: ./download_simple_social_step.sh ${JOB_RUN}"
done

echo "Gestartet. Logdateien: ${REMOTE_DIR}/logs/social-gru-JOBID.out"
echo "Status pruefen: ssh ${REMOTE_HOST} squeue -u benutzer"
