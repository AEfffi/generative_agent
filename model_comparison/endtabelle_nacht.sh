#!/bin/bash
# Endtabelle auf val in einer Nacht, alles nacheinander auf diesem Rechner (30.11.2026, Claude).
#
#   nohup caffeinate -i bash model_comparison/endtabelle_nacht.sh > outputs/abschluss_20261115/endtabelle_nacht.log 2>&1 &
#   tail -f outputs/abschluss_20261115/endtabelle_nacht.log        # die ersten Zeilen ansehen, dann Strg+C
#
# Vorher den Weltbaukasten schließen: 8 GB, höchstens eine schwere Sache zugleich (Absturz am 30.11.).
# Ablauf (geschätzt 3–5 h):
#   1. Probe, etwa 10 min: drei Szenen (0, 93, 186) je Gruppe in einem eigenen Ordner endtabelle_probe_<Zeit>.
#      Der Bericht muss für jedes Modell „gleich wie die Ausdünnung bei 0 %“ melden (E-2, D2a gegen die
#      E2-Ausdünnung), sonst bricht das Skript ab, bevor der große Lauf beginnt.
#   2. schnell (3 Teile parallel), 3. vergleich (D2a), 4. spdiff (4 Teile parallel, CPU), 5. Bericht,
#   6. Zeitmessung schnell und spdiff (wartet, bis die Last unter 2,5 liegt), 7. Bericht mit Zeit und PDF.
# Vorhandene Szenen werden übersprungen; nach einem Abbruch einfach neu starten. test wird nicht angefasst.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
OUT=outputs/abschluss_20261115/endtabelle
TEX="/Library/TeX/texbin:$PATH"

schritt() { echo "[$(date '+%d.%m. %H:%M')] $*"; }

andere=$(pgrep -ilf "python.*(model_comparison|spdiff_baseline|moflow_objectives|simple_social_step|agent_based_pedestrians)")
if [ -n "$andere" ] && [ "${TROTZDEM:-0}" != "1" ]; then
  schritt "Abbruch: Es rechnet schon etwas (8 GB, schwere Läufe nacheinander):"
  echo "$andere"
  echo "Erst beenden (z. B. den Weltbaukasten schließen) oder mit TROTZDEM=1 trotzdem starten."
  exit 1
fi

gruppe() {  # $1 Gruppe, $2 Teile, $3 Ausgabeordner; weitere Argumente gehen an endtabelle_run
  local name=$1 parts=$2 folder=$3 pids="" fehler=0 i pid
  shift 3
  mkdir -p "$folder/logs"
  for ((i = 0; i < parts; i++)); do
    $PY -u -m model_comparison.endtabelle_run --gruppe "$name" --teil "$i/$parts" --output-dir "$folder" "$@" \
      > "$folder/logs/${name}_$i.log" 2>&1 &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || fehler=1; done
  if [ "$fehler" != 0 ]; then
    schritt "Abbruch: Fehler in Gruppe $name"
    tail -n 8 "$folder"/logs/"$name"_*.log
    exit 1
  fi
  tail -n 1 "$folder"/logs/"$name"_*.log
}

frei() {  # wartet höchstens 30 min, bis die Last der letzten Minute unter 2,5 liegt
  local i last
  for ((i = 0; i < 30; i++)); do
    last=$(sysctl -n vm.loadavg | awk '{print $2}')
    awk -v load="$last" 'BEGIN { exit !(load < 2.5) }' && return 0
    sleep 60
  done
  return 1
}

PROBE=outputs/abschluss_20261115/endtabelle_probe_$(date +%Y%m%d_%H%M)
schritt "1. Probe: Szenen 0, 93, 186 je Gruppe nach $PROBE"
for name in schnell vergleich spdiff; do
  gruppe "$name" 1 "$PROBE" --stride 93 --max-szenen 3
done
$PY -m model_comparison.endtabelle_report --output-dir "$PROBE" --kein-pdf --draws 200 > "$PROBE/logs/bericht.log" 2>&1 \
  || { schritt "Abbruch: Bericht der Probe mit Fehler"; tail -n 20 "$PROBE/logs/bericht.log"; exit 1; }
$PY - "$PROBE" <<'EOF' || exit 1
import json
import sys
from pathlib import Path

result = json.loads((Path(sys.argv[1]) / "endtabelle.json").read_text(encoding="utf-8"))
checks = result["kontrollen"]["ausduennung"]["modelle"]
print("Abgleich mit der Ausdünnung bei 0 %:", {model: entry["gleich"] for model, entry in checks.items()})
real = result["masse"]["echt"]
print("Seitenwahl echt [%]:", {key: None if real[key] is None else round(real[key]["wert"], 1)
                               for key in ("seite_kontakt", "seite_offen", "seite_rechts", "seite_links")})
wrong = sorted(model for model, entry in checks.items() if entry["gleich"] is not True)
missing = sorted({"student", "teacher_d1_s42", "teacher_d2a", "spdiff", "gru", "agent_s42"} - set(checks))
# Energy Score (18.12.2026): die Streuung je Person muss bei jedem Modell mit der Ausdünnung abgeglichen sein
spread = sorted(model for model, entry in checks.items() if not entry.get("streuung_geprueft"))
if wrong or missing or spread:
    print("Abbruch: nicht gleich", wrong, "nicht geprüft", missing, "Streuung nicht geprüft", spread)
    sys.exit(1)
EOF
schritt "Probe bestanden"

schritt "2. schnell (3 Teile)"
gruppe schnell 3 "$OUT"
schritt "3. vergleich (D2a)"
gruppe vergleich 1 "$OUT"
schritt "4. spdiff (4 Teile)"
gruppe spdiff 4 "$OUT"
schritt "5. Bericht ohne Zeitmessung"
PATH="$TEX" $PY -m model_comparison.endtabelle_report > "$OUT/logs/bericht.log" 2>&1 \
  || { schritt "Abbruch: Bericht mit Fehler"; tail -n 20 "$OUT/logs/bericht.log"; exit 1; }
for name in schnell spdiff; do
  if frei; then
    schritt "6. Zeitmessung $name"
    $PY -u -m model_comparison.endtabelle_run --gruppe "$name" --zeit > "$OUT/logs/zeit_$name.log" 2>&1 \
      || schritt "Zeitmessung $name nicht gelaufen, siehe $OUT/logs/zeit_$name.log"
  else
    schritt "Zeitmessung $name übersprungen: Rechner nicht frei"
  fi
done
schritt "7. Bericht"
PATH="$TEX" $PY -m model_comparison.endtabelle_report > "$OUT/logs/bericht.log" 2>&1 \
  || { schritt "Abbruch: Bericht mit Fehler"; tail -n 20 "$OUT/logs/bericht.log"; exit 1; }
tail -n 2 "$OUT/logs/bericht.log"
schritt "fertig: $OUT/ERGEBNIS.md"
