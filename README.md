# Fußgänger im Gegenverkehr vorhersagen: Modelle und ihre Reaktion auf Nachbarn

Programmcode einer Masterarbeit. Fünf gelernte Modelle sagen voraus, wie Menschen in einem Korridor mit Gegenverkehr
weitergehen. Verglichen wird nicht nur, wie genau sie sind, sondern auch, ob sich die vorhergesagten Personen wie
Menschen verhalten (Kontakte, Wände, Tempo) und auf welche Nachbarn sie wie stark reagieren.

**Aufgabe:** 8 beobachtete Orte je Person (Abstand 0,4 s), daraus die nächsten 12 Orte (4,8 s) für alle Personen der Szene.

## Modelle

| Modell | Idee | Ordner |
|---|---|---|
| MoFlow | Flow Matching für die ganze Szene (Teacher), daraus ein Student mit einem Netzaufruf je Zukunft | `moflow_official/`, `moflow_objectives/` |
| Ego-MoFlow | MoFlow je Person, im geschlossenen Kreis feinabgestimmt (CAT-K), Schrittwahl mit Vorausschau | `ego_moflow/` |
| SPDiff | Diffusion über die nächste Beschleunigung aller Personen | `spdiff_baseline/` |
| Social-GRU | deterministisches Schrittmodell mit Nachrichten zwischen Personen | `simple_social_step/` |
| Agenten-Policy | jede Person entscheidet für sich, nur aus dem, was sie beobachtet | `agent_based_pedestrians/` |

Dazu kommen zwei Baselines aus dem unveränderten Code der MoFlow-Autoren in `moflow_baseline/`: MoFlow-Original (ganze Szene,
12 Schritte auf einmal) und Solo-MoFlow (jede Person allein, Schritt für Schritt).

Was aus fremdem Code stammt und was eigen ist, steht in [HERKUNFT.md](HERKUNFT.md).

## Ergebnisse auf den Testaufnahmen

Der abschließende Testlauf lief für unsere Modelle und für die Baselines je einmal, Gewichte und Vergleiche standen vorher fest.
Während der Entwicklung waren allerdings zwei frühe Fassungen von MoFlow und sechs Varianten der Social-GRU schon einmal auf dem
Testsatz ausgewertet worden, darunter das Endmodell der Social-GRU.

| Modell | ADE [m] | Energy Score [m] | Personen mit Kontakt [%] |
|---|---|---|---|
| echte Bahnen | – | – | 8,3 |
| konstante Geschwindigkeit | 0,617 | 0,617 | 72,5 |
| MoFlow Student | 0,331 | 0,313 | 38,4 |
| MoFlow Teacher D1 | 0,357 | 0,277 | 45,1 |
| SPDiff | 0,351 | 0,227 | 59,1 |
| Social-GRU | 0,276 | 0,276 | 39,6 |
| Agenten-Policy | 0,278 | 0,278 | 20,3 |
| Ego-MoFlow (20 Welten) | 0,437 | 0,272 | 18,8 |
| Ego-MoFlow (eine Welt) | 0,383 | 0,383 | 15,0 |
| Baseline: MoFlow-Original, Teacher | 0,553 | 0,282 | 56,0 |
| Baseline: MoFlow-Original, Student | 0,548 | 0,283 | 56,3 |
| Baseline: Solo-MoFlow (20 Welten) | 0,559 | 0,445 | 67,3 |
| Baseline: Solo-MoFlow (eine Welt) | 0,544 | 0,544 | 59,9 |

ADE ist der mittlere Abstand einer zufällig gezogenen Zukunft zur echten Bahn, kleiner ist besser. Bei Ego-MoFlow verwendet
die Schrittwahl dieselbe Kontaktgrenze wie die Auswertung, der kleine Kontaktanteil ist deshalb teilweise eingebaut.
Alle Zeilen, 95-%-Bereiche und Erklärungen: [Testsatz](outputs/abschluss_20261115/endtabelle_test/ERGEBNIS.md),
[Validierungssatz](outputs/abschluss_20261115/endtabelle/ERGEBNIS.md), Baselines auf dem
[Testsatz](outputs/moflow_baseline/auswertung_test/ERGEBNIS.md) und dem
[Validierungssatz](outputs/moflow_baseline/auswertung_val/ERGEBNIS.md).

Welche Tabelle und welches Bild der Arbeit aus welchem Skript kommt, steht in
[docs/TABELLEN_UND_BILDER.md](docs/TABELLEN_UND_BILDER.md).

## Aufbau

```text
├── src/pedestrian_fm/         Datenpipeline: Rohdaten lesen, Szenen und Masken bilden, Aufteilung der Aufnahmen
├── scripts/                   Datenimport und Bilder
│   └── nachrechnung_modelle/  Modellgleichungen getrennt nachgebaut und mit dem Modellcode verglichen
├── moflow_official/           Code der MoFlow-Autoren, angepasst (MIT-Lizenz der Autoren)
├── moflow_objectives/         Trainingsziel D1 für den Teacher, Destillation des Students
├── moflow_baseline/           MoFlow-Original und Solo-MoFlow, `original/` ist unveränderter Autorencode
├── ego_moflow/                Ego-MoFlow: Teacher, Student, Feinabstimmung, Schrittwahl
├── spdiff_baseline/           SPDiff, eigene Umsetzung
├── simple_social_step/        Social-GRU
├── agent_based_pedestrians/   Agenten-Policy
├── agent_flow/                Vorstufe von Ego-MoFlow, nicht Teil des Vergleichs
├── model_comparison/          gemeinsame Auswertung: Endtabelle, Eingriffe an Nachbarn, Ausdünnung, geschlossener Kreis
│   └── worldbuilder/          Weltbaukasten: Szenen im Browser bauen und Modelle ausprobieren
├── saliency/, social_gru_codex/   Hilfsfunktionen, die von den Auswertungen importiert werden
├── tests/, */tests/           automatische Tests
├── outputs/, docs/, output/   Ergebnistabellen, Laufstempel und Auswertungsskripte zu einzelnen Abschnitten
└── GEWICHTE.sha256            Prüfsummen der 18 Gewichtsdateien
```

`outputs/`, `docs/` und `output/` enthalten nur eine Auswahl. Die Pfade sind dieselben wie im Arbeitsprojekt, weil die
Skripte sich darüber finden. Verweise in Kommentaren auf andere Dateien unter `docs/` meinen interne Arbeitsnotizen, die
nicht enthalten sind.

## Installation

Getestet mit Python 3.13 auf macOS (CPU). Trainiert wurde auf einem GPU-Cluster mit CUDA.

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-deps
```

Alle folgenden Befehle laufen im Hauptordner.

## Daten

Bidirektionaler Korridorversuch von 2009, Forschungszentrum Jülich, Pedestrian Dynamics Data Archive,
[DOI 10.34735/ped.2009.11](https://doi.org/10.34735/ped.2009.11). Die Daten sind hier **nicht** enthalten, siehe
[data/README.md](data/README.md). Nach dem Herunterladen:

```bash
.venv/bin/python scripts/prepare_dataset.py --dataset bidirectional-2009
```

Aufgeteilt wird nach ganzen Aufnahmen: 8 zum Trainieren, 2 zum Validieren, 3 zum Testen
([Zuordnung](src/pedestrian_fm/data/__init__.py)).

## Training

Die Jobskripte in den Ordnern `server/` enthalten die vollständigen Aufrufe für einen SLURM-Cluster. Rechnername und Pfade
sind Platzhalter (`benutzer@cluster.example.org`) und lassen sich über `MOFLOW_REMOTE_HOST`, `MOFLOW_REMOTE_DIR`,
`MOFLOW_REMOTE_PYTHON` und `MOFLOW_ENV_DIR` setzen. Der Kern je Modell:

```bash
# MoFlow Teacher D1 (Seeds 42 und 43)
.venv/bin/python -m moflow_objectives.train_teacher --variant D1 --seed 42 --output-root outputs/moflow_objectives/bi2009_d1_20261113

# MoFlow Student: erst die Zukünfte des Teachers ziehen, dann mit denselben Angaben --step train
.venv/bin/python -m moflow_objectives.student --step samples --teacher-run outputs/moflow_objectives/bi2009_d1_20261113/teacher_D1 \
  --checkpoint last --output-root outputs/moflow_objectives/student_d1_20261115 --imle-data-dir data/interim/moflow_student_d1

# Ego-MoFlow: Teacher, Student, Feinabstimmung im geschlossenen Kreis
.venv/bin/python -m ego_moflow.train_teacher --run-dir outputs/ego_moflow/ego_moflow_20261205/teacher_seed42 --device cuda
.venv/bin/python -m ego_moflow.train_student --teacher outputs/ego_moflow/ego_moflow_20261205/teacher_seed42/checkpoints/last.pt \
  --run-dir outputs/ego_moflow/ego_moflow_20261205/student_seed42 --device cuda
.venv/bin/python -m ego_moflow.finetune --start outputs/ego_moflow/ego_moflow_20261205/student_seed42/checkpoints/last.pt \
  --run-dir outputs/ego_moflow/ego_moflow_w6b_20261205/w6b_a_seed42 --anchor-weight 1.0 --k-rollout 15 --epochs 16 --device cuda

# Baselines (scene = MoFlow-Original, solo = Solo-MoFlow mit --run-dir …/solo_seed42)
for phase in teacher samples student; do
  .venv/bin/python -m moflow_baseline.run "$phase" --view scene --run-dir outputs/moflow_baseline/bi2009_20261226/scene_seed42 --seed 42
done

# SPDiff
.venv/bin/python -m spdiff_baseline.train --profile full --run-name full_seed42 --device cuda

# Social-GRU
.venv/bin/python -m simple_social_step.train --profile full --run-name full_pairgate_seed42 --pair-gate

# Agenten-Policy (Seeds 42 bis 46)
.venv/bin/python -m agent_based_pedestrians.run_train --mode ego_one_step --anchors all --kernel distance --neighbor-track \
  --fill-history --bandwidth-m 6 --epochs 96 --val-every 8 --seed 42 --device cuda \
  --run-dir outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed42
```

Zufallszahlen und Rechengenauigkeit unterscheiden sich je nach Gerät. Ein neues Training ergibt ähnliche, aber nicht
bitgleiche Gewichte.

## Auswertung

Alle Auswertungen erwarten die Gewichte an den Pfaden aus [GEWICHTE.sha256](GEWICHTE.sha256). Dafür `gewichte_v1.0.zip` aus dem
[Release v1.0](https://github.com/AEfffi/generative_agent/releases/tag/v1.0) in den Hauptordner legen, entpacken und prüfen:

```bash
unzip gewichte_v1.0.zip
shasum -a 256 -c GEWICHTE.sha256
```

`endtabelle_run` prüft vor dem Rechnen, ob Gewichte und Daten dieselben sind wie in den gespeicherten Laufstempeln
(`outputs/…/lauf_*.json`), und bricht sonst ab. Selbst trainierte Gewichte lassen sich mit `model_comparison.thinning_run`
auswerten.

Vergleich der Modelle auf den Validierungsaufnahmen (mehrere Stunden auf der CPU, am langsamsten ist SPDiff):

```bash
for gruppe in schnell vergleich spdiff ego_voraus ego_voraus_welten ego_medoid ego_medoid_alt ego_welten; do
  .venv/bin/python -m model_comparison.endtabelle_run --gruppe "$gruppe"
done
.venv/bin/python -m model_comparison.endtabelle_report --kein-pdf
```

Testlauf und Baselines. Die Testläufe der Arbeit sind mit `TEST_GESPERRT.json` abgeschlossen und lassen sich in ihren Ordnern nicht
wiederholen. Zum Nachrechnen deshalb einen eigenen Ausgabeordner angeben:

```bash
.venv/bin/python -m model_comparison.endtabelle_run --gruppe schnell --split test --bestaetige-einmaligen-test \
  --endstand-manifest docs/Endstand_Liste_Testlauf_2026-12-23.json --output-dir outputs/nachrechnung_test   # ebenso die übrigen Gruppen
.venv/bin/python -m moflow_baseline.evaluate                                                                 # Baselines, Validierungssatz
```

Den ganzen Ablauf des Testlaufs enthält `model_comparison/endtabelle_testlauf.py`.

Weitere Auswertungen:

| Was | Rechnen | Auswerten |
|---|---|---|
| Einen Nachbarn verschieben (24 Richtungen; 10, 30, 50 cm) | `model_comparison/server/nachbarrose_t1.job`, für Ego-MoFlow `model_comparison.explain_t1_ego_moflow_orakel` | `outputs/…/nachbarrose_t1_punkt/`, `docs/kapitel4_abstimmung/` |
| Attention und Gradient gegen den Eingriff | aus denselben Dateien | `outputs/abschluss_20261115/attention_gegen_verschiebung_20261224/` |
| Einfluss nach Richtung und Abstand | aus denselben Dateien | `output/overleaf/kapitel4_25_2026-12-25/auswertung_425.py` |
| Personen aus der Szene entfernen | `model_comparison.thinning_run` | `model_comparison.thinning_report` |
| MoFlow im geschlossenen Kreis | `model_comparison.closed_loop_run` | `model_comparison.closed_loop_report` |
| Wege des Einflusses im MoFlow-Student | `outputs/abschluss_20261115/nachbaranalyse_ergaenzung_20261225/einflusswege.py` | `…/einflusswege_auswertung.py` |
| Zwei Modelle in einer Szene | `outputs/abschluss_20261115/ausblick_gegeneinander/kurztest.py` | `…/kurztest.py auswerten` |
| Baselines: einen Nachbarn verschieben | `moflow_baseline.explain_t1` | `outputs/moflow_baseline/nachbarrose_t1_punkt/auswertung.py` |
| Wandanteil bis 4,00 m vor und hinter der Mitte | `outputs/abschluss_20261115/wandbereich_400/wandbereich.py` | `…/nachtrag.py` |

Weltbaukasten im Browser (nur auf dem eigenen Rechner erreichbar):

```bash
.venv/bin/python -m model_comparison.worldbuilder
```

## Nachrechnung der Modellgleichungen

In [`scripts/nachrechnung_modelle/`](scripts/nachrechnung_modelle/) sind die Gleichungen der fünf Modelle aus der Arbeit ein
zweites Mal umgesetzt, getrennt vom Modellcode. Die Skripte rechnen mit den Gewichten der Endmodelle und vergleichen die
vorhergesagten Orte auf Szenen der Validierungsaufnahmen. Die größte Abweichung beträgt 0,023 mm und stammt aus der einfachen
Rechengenauigkeit. Alle Werte und Aufrufe: [ergebnis.txt](scripts/nachrechnung_modelle/ergebnis.txt). Zum Beispiel:

```bash
.venv/bin/python -B scripts/nachrechnung_modelle/nachrechnung_gru.py 164,2,58,289
```

Gebraucht werden die Daten und die Gewichte, dazu die Dateien, die das Training neben die Gewichte schreibt (bei MoFlow
`*_updated.yml`, bei SPDiff `run_manifest.json`). Nicht nachgerechnet sind die Verluste beim Training.

## Modell, Konfiguration, Gewichte und Tabellenzeile

| Zeile in ERGEBNIS.md | Konfiguration | Gewichtsdatei | SHA-256 |
|---|---|---|---|
| MoFlow Teacher D1 (Seeds 42, 43) | `moflow_objectives/configs/teacher_bi2009_base.yml`, Variante D1 | `…/bi2009_d1_20261113/teacher_D1/…/checkpoint_last.pt`, `…/bi2009_v0d1_seed43_20261113/…` | `6b116b4a…`, `a9293eec…` |
| MoFlow Student (aus D1) | `moflow_objectives/configs/student_bi2009_base.yml` | `…/student_d1_20261115/student_D1/…/checkpoint_last.pt` | `f439f7e0…` |
| Vergleich: MoFlow Teacher D2a | dieselbe Grunddatei, Variante D2a | `…/bi2009_d2_20261126/teacher_D2a/…/checkpoint_best_avg.pt` | `8fd520a4…` |
| Ego-MoFlow; CAT-K A ohne Vorausschau | `ego_moflow/config.py`, `finetune.py` mit Ankergewicht 1 | `…/w6b_a_seed42/checkpoints/last.pt` | `aff9b9f3…` |
| CAT-K B | wie oben, Ankergewicht 0 | `…/w6b_b_seed42/checkpoints/last.pt` | `2c216920…` |
| vor CAT-K | `ego_moflow/config.py` | `…/ego_moflow_20261205/student_seed42/checkpoints/last.pt` | `2a802036…` |
| SPDiff | `spdiff_baseline/config.yaml` | `…/full_seed42_server_20261027/checkpoint_best.pt` | `13b4a3dd…` |
| Social-GRU | `simple_social_step/config.yaml`, `--pair-gate` | `downloads/simple_social_step/full_pairgate_seed42/checkpoint_best.pt` | `ab850978…` |
| MoFlow-Original, Teacher und Student | `outputs/moflow_baseline/bi2009_20261226/scene_seed42/*.yml` | `…/scene_seed42/…/checkpoint_best.pt` | `8359178f…`, `f4dd2395…` |
| Solo-MoFlow, Teacher und Student | `outputs/moflow_baseline/bi2009_20261226/solo_seed42/*.yml` | `…/solo_seed42/…/checkpoint_best.pt` | `a1a9840f…`, `7d5b1261…` |
| Agenten-Policy 6 m (Seeds 42–46) | Aufruf oben | `…/ego_all_distance_track_fill_bw6_seed42…46/checkpoints/last.pt` | siehe Datei |

Vollständige Pfade und Prüfsummen stehen in [GEWICHTE.sha256](GEWICHTE.sha256), die Zuordnung in maschinenlesbarer Form in
[Endstand_Liste_Testlauf_2026-12-23.json](docs/Endstand_Liste_Testlauf_2026-12-23.json). Die Gewichte selbst (571 MB) liegen
im [Release v1.0](https://github.com/AEfffi/generative_agent/releases/tag/v1.0).

## Tests

Die Tests kommen mit künstlichen Daten aus. Tests, die Gewichte oder echte Szenen brauchen, werden ohne diese übersprungen.
Mit wenig Arbeitsspeicher die Ordner einzeln laufen lassen:

```bash
.venv/bin/python -m pytest -q tests
.venv/bin/python -m pytest -q moflow_objectives/tests
.venv/bin/python -m pytest -q ego_moflow/tests agent_flow/tests
.venv/bin/python -m pytest -q spdiff_baseline agent_based_pedestrians/tests
.venv/bin/python -m pytest -q model_comparison/tests
.venv/bin/python -m pytest -q moflow_baseline
```

## Hilfsmittel

Programmcode und Tests sind mit Unterstützung von KI-Sprachmodellen entstanden. Welche es waren und wofür sie genutzt
wurden, steht im Anhang der Masterarbeit.

## Lizenz

Der eigene Code steht unter der [MIT-Lizenz](LICENSE). `moflow_official/` und `moflow_baseline/original/` stammen von den MoFlow-Autoren und behalten deren
[MIT-Lizenz](moflow_official/LICENSE); sie gilt auch für Stellen in anderen Ordnern, die von dort übernommen sind. Die
Versuchsdaten gehören dem Forschungszentrum Jülich und sind nicht enthalten.
