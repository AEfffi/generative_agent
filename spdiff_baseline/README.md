# SPDiff als separater Vergleich zu MoFlow und Social-GRU

Diese Beschreibung gilt für das Endmodell (`config.yaml`). `config_v2.yaml`, `config_v2_r005.yaml` und
`config_v1t.yaml` sind spätere Varianten, die nicht gewählt wurden.

Dieses Paket implementiert eine **kausale Jülich-Adaption von SPDiff** mit
eigenem Training, Checkpointformat und Ausgaben unter `outputs/spdiff_baseline/`.
Es importiert den bestehenden Datenadapter und die Metriken. Die vorhandenen
MoFlow- (Teacher/Student) und GRU-Modelle werden für den Vergleich nur geladen;
keine ihrer Dateien, Läufe oder Checkpoints wird verändert oder überschrieben.

Literatur: Chen et al., [Social Physics Informed Diffusion Model for Crowd
Simulation, AAAI 2024](https://arxiv.org/html/2402.06680v1),
[Autorenimplementierung](https://github.com/tsinghua-fib-lab/SPDiff).
Der hier geschriebene Code ist eine eigenständige Umsetzung mit ausdrücklich
geänderten Annahmen, keine unveränderte Paper-Reproduktion. Die publizierten
SPDiff-Ergebnisse gelten daher nicht als Ergebnisse dieses Pakets.

## Modell und zeitlicher Ablauf

Pro Person werden die gültigen Beobachtungen mit einem maskierten
Historienencoder verarbeitet. Ein sozialer Graph verarbeitet relative
Positionen, Geschwindigkeiten und die gemeinsam verrauschten Beschleunigungen.
Der Denoiser schätzt die saubere nächste 2D-Beschleunigung (`x0`-Vorhersage)
und lernt dabei die gesamte Bewegung selbst: Es gibt keine fest vorgegebene
Kraft. Eigene Geschwindigkeit, die Mittelgeschwindigkeit der beobachteten
Vergangenheit (`intent`, nur als Eingabe) und die normierte Absolutposition
sind Eingaben; die Ausgabeschicht startet bei null, das Startmodell entspricht
also ungefähr Constant Velocity (bei der Social-GRU exakt).
Nach einer vollständigen Diffusionskette wird die gesamte Szene synchron
aktualisiert:

```text
8 beobachtete Positionen und ihre Gültigkeit
    ↓
für jeden der 12 physischen Schritte:
    aktuellen Zustand und Historie aller Startpersonen lesen
    nächste Beschleunigungen gemeinsam entrauschen
    v_neu = v_alt + a_neu * 0,4 s
    x_neu = x_alt + v_neu * 0,4 s
    eigene Vorhersagen in den nächsten Zustand übernehmen
```

Die zwölf Bewegungen entsprechen 4,8 Sekunden. Die inneren numerischen
Entrauschungsschritte haben keine eigene physische Zeitdauer. Die Zahl der
Samples zählt vollständige Szenenrollouts; eine Sampleidentität bleibt über
den gesamten Horizont erhalten. DDPM und deterministisches DDIM bei festem
Startnoise sind getrennt auswählbar. Der Sampler unterstützt Gradienten.

## Bewusste Änderungen gegenüber dem Original

- **Keine bekannten Zukunftsziele, gelernte statt vorgegebene Bewegung:** Das
  Original addiert einen Zielanziehungsterm aus bekannten Wegpunkten und einer
  Wunschgeschwindigkeit. Hier gibt es keine Ziele; das Netz bekommt den aus
  gültiger Vergangenheit bestimmten `intent` als Eingabe und lernt selbst, wie
  es ihn nutzt. Die frühere feste Relaxationskraft zur Mittelgeschwindigkeit
  (τ = 1 s) ist nur noch als Ablation erhalten (`fixed_traction: true`); sie
  schlug als untrainierter Prior Constant Velocity (ADE 4,8 s 0,524 gegenüber
  0,613 auf der vollen Validierung), das gelernte Modell muss das nun selbst
  erreichen. Ein einzelner beobachteter Punkt bedeutet unbekannte
  Geschwindigkeit. Es werden weder zukünftige Endpunkte noch nachträglich
  bekannte Wunschgeschwindigkeiten verwendet.
- **Absolutposition:** Social-GRU und MoFlow sehen die min-max-normierte
  Szenenposition. Ohne sie wäre SPDiff translationsinvariant und blind für die
  Korridorgeometrie (bei bi2009 ersetzt die Position zugleich das fehlende Ziel).
  `use_absolute_position: true` ist deshalb Standard; `false` ist die
  geometrieblinde Ablation. Hindernisse des Originals gibt es nicht.
- **Dichter Nachbargraph:** Statt Top-6-Nachbarn im Umkreis von 4 m und 90°
  Blickfeld (Original) gewichtet ein glatter Gauß-Kern (1,5 m) alle Paare. Das
  ist differenzierbar in den Kanten, aber eine andere Nachbarschaftsdefinition.
- **Zielskala aus den Trainingsdaten:** Die Beschleunigung wird durch ihren
  Effektivwert über die Trainingsszenen geteilt (`acceleration_scale_mps2:
  auto`, etwa 0,5 m/s²), nicht durch eine Handkonstante. Mit dem früheren Wert
  2,0 hatte das Diffusionsziel nur etwa 0,17–0,31 Standardabweichung; das
  verschlechtert die Streuung des Samplers (siehe unten).
- **Kausale Merkmale:** Geschwindigkeit und Beschleunigung entstehen aus
  rückwärts gerichteten gültigen Beobachtungsdifferenzen. Die
  Vorwärtsdifferenzen der ursprünglichen Simulationspipeline werden nicht
  übernommen.
- **Gleiche Personenmenge:** Nur am Startanker sichtbare Personen werden
  weitergerollt. Niemand wird anhand späterer Ground Truth hinzugefügt oder
  entfernt. Fehlende Past-Punkte und Padding werden maskiert.
- **Semiimplizites Euler:** Die neu erzeugte Beschleunigung wirkt sofort auf die
  nächste Bewegung. Das Schema oben ersetzt das explizite Euler mit verzögerter
  Wirkung im Autorencode; Trainingsziele sind die exakte Umkehrung.
- **Training:** Maskierte Beschleunigungs-Diffusionssupervision auf echten
  kausalen Kontextfenstern plus ein gesonderter Positionsloss auf tatsächlich
  frei gesampelten Rollouts. Letzterer führt keine echten Zukunftszustände
  zurück. Dies ist eine Anpassung des originalen Mehrschritttrainings.
- **Rauschplan und Zeiteingabe:** Standardmäßig Kosinus statt des linearen
  Originalplans (dort bleiben am Ende 53 % des Signals, ᾱ_T = 0,28; hier
  ᾱ_T = 1e-6, passend zum Gaußstart des Samplers). Die Zeiteingabe ist eine
  Sinuskodierung des Schrittes statt [β, sin β, cos β].
- **Weitere Hyperparameter:** Lernrate 0,001 statt 0,005, Batchgröße 2 statt 32,
  100 statt 160 Epochen, Horizont-Curriculum 1→12 Schritte (Original: 20 Schritte
  frei mit zeitlich abfallendem Beschleunigungsfehler).
- **Historie:** Wie im Original wird pro Schritt ein gleitendes Fenster der
  letzten acht (eigenen) Zustände neu kodiert; ein über die zwölf Schritte
  durchgehendes Gedächtnis gibt es nicht. Die Mittelgeschwindigkeit des
  beobachteten Anfangs bleibt als fester `intent` über den ganzen Rollout erhalten.

Der soziale Graph, der Historienencoder und der Loss unterscheiden sich von den
bestehenden GRUs und MoFlow; Eingaben (Position, Geschwindigkeit, Nachbarn) sind
nun vergleichbar. Der Vergleich misst ganze Modelle und isoliert nicht allein
die Wirkung des Generators. `--sampling-steps 1` liefert bei diesem Modell
ungefähr den bedingten Mittelwert und damit eine architekturgleiche
Regressionskontrolle ohne Zusatztraining.

## Training

Alle Befehle im Projektordner. Es werden die vorhandenen Pickles unter
`data/interim/moflow_bi2009` verwendet: Aufnahmesplits, Meter, acht
Beobachtungen, zwölf Zukunftspunkte und `dt=0.4`. Neue Läufe brauchen jeweils
einen neuen Namen.

```bash
.venv/bin/python -m pytest spdiff_baseline/tests -q

# Kurze Funktionsprüfung, kein Leistungsergebnis.
.venv/bin/python -m spdiff_baseline.train \
  --profile smoke --run-name smoke_seed42 --device cpu --num-threads 1

# Regulärer Lauf, auf einem GPU-Rechner.
python -m spdiff_baseline.train \
  --profile full --run-name full_seed42 --device cuda

# Explizite Fortsetzung desselben Laufs und Trainingsplans.
python -m spdiff_baseline.train \
  --profile full --run-name full_seed42 --device cuda \
  --resume outputs/spdiff_baseline/full_seed42/checkpoint_last.pt
```

`checkpoint_best.pt` wird ausschließlich nach strikter **JADE_avg auf
Validierung** gewählt: erwarteter Szenenfehler über feste Samples, keine
Oracle-Auswahl. `checkpoint_last.pt` enthält außerdem Optimizer, Zufallszustände
und die Position im Trainingsablauf. Konfiguration, Daten und Quellcode werden
für die Fortsetzung geprüft. Eine abweichende Konfiguration braucht einen
neuen Lauf. Die vollständige Evaluationskonfiguration steht im Checkpoint.

Der Standardlauf verwendet Batchgröße 2 und Gradient-Checkpointing, um die
gespeicherten Aktivierungen der dichten sozialen Graphen zu begrenzen. Das
GPU-Speicherbudget wurde nicht gemessen; auf der CPU liegt die Speicherspitze
bei den größten Szenen (143 Personen) bei etwa 0,6 GB. Auf einem Apple M1
(4 Threads) dauert ein Update bei vollem Horizont im Mittel 1,6 s, bei den
größten Szenen bis 4,8 s: etwa 30 h für den vollen Plan. Die GPU-Zeit ist
unbekannt; `train.log` enthält deshalb `s/update` und die Validierungsdauer.
Der Pilotlauf auf dem Cluster misst sie vor dem langen Lauf. Die 100 Epochen erhalten die
Szenenexposition; die Zahl der Optimizer-Updates unterscheidet sich von einer
GRU mit Batchgröße 8. Diese Trainingsbudgets stehen im Vergleichsbericht.
Ein Zwischenstopp kann einen zusätzlichen Validierungszeitpunkt erzeugen und
damit die Kandidatenmenge für `checkpoint_best.pt` verändern.

## Gemeinsamer Vergleich

Die GRU kann aus `simple_social_step/` oder `social_gru_codex/` stammen; das
Checkpointformat bestimmt den Loader. MoFlow kann Student oder Teacher sein.
Beide vorhandenen Checkpoints werden explizit gewählt.

```bash
python -m spdiff_baseline.compare \
  --spdiff-checkpoint outputs/spdiff_baseline/full_seed42/checkpoint_best.pt \
  --gru-checkpoint downloads/simple_social_step/full_pairgate_seed42/checkpoint_best.pt \
  --moflow-checkpoint /pfad/zum/moflow/models/checkpoint_best.pt \
  --moflow-kind student --split val --device cuda \
  --data-dir data/interim/moflow_bi2009
```

Standardmäßig werden 20 Szenensamples wie bei MoFlow verglichen. Die Auswahl
des Checkpoints nach jeder Epoche verwendet das billige `sampling_steps: 5`;
Berichte (`evaluate`, `compare`) nehmen das gespeicherte `final_sampling_steps:
50` (DDIM, volle Kette). Grund: Wenige DDIM-Schritte verlieren Streuung. Mit einem
analytisch exakten Denoiser behält DDIM bei Einheitsskala nach 50/10/5/3 Schritten
etwa 98/88/74/52 % der Soll-Streuung, bei der früheren kleinen Zielskala nur
etwa 92/76/57/39 %. `--sampling-steps 5` bzw. `--sampler ddpm` überschreiben das;
Änderungen am Sampling zuerst auf Validierung festlegen, der Bericht speichert sie.
Seeds werden pro Szene aus `seed + dataset_index` gebildet. Die tatsächliche
Inferenz verarbeitet eine ungepaddete Szene pro Aufruf, unabhängig von der
Loader-Batchgröße. `--num-threads 1` ist für kleine lokale CPU-Prüfungen
verfügbar.

Eine eigenständige SPDiff-Auswertung ist ebenfalls möglich:

```bash
python -m spdiff_baseline.evaluate \
  --checkpoint outputs/spdiff_baseline/full_seed42/checkpoint_best.pt \
  --split val --device cuda
```

Der Vergleich nutzt dieselben Szenen, Personen, Beobachtungen und
Ground-Truth-Masken für alle Modelle und prüft Datenvertrag und Normalisierung.
ADE/FDE sind personengewichtet, JADE/JFDE szenengewichtet. Berichtet werden
1,2/2,4/3,6/4,8 Sekunden sowie Schrittfehler und Nenner.

Für generative Modelle werden drei Protokolle getrennt ausgewiesen:

| Protokoll | Bedeutung |
|---|---|
| Fester Sampleindex | Ein vollständiger Pfad, ohne Blick auf die Zukunft gewählt |
| Mittelwert-Trajektorie | Ein Pfad aus dem Mittel aller Samples; kein generiertes Sample |
| Alle Samples | Durchschnittlicher Samplefehler und gesonderte Best-of-K-Oracle-Werte |

Zusätzlich weist der Bericht für jedes generative Modell die **Streuung der K
Samples** (RMS-Abstand zum Sample-Mittel) und ihr Verhältnis zum Fehler der
Mittelwert-Trajektorie aus: etwa 1 bedeutet kalibriert, deutlich darunter
unterdispergierte Samples oder ein verzerrtes Mittel. Die Validierung während
des Trainings protokolliert dieselbe Streuung (`val_sample_spread_m`).

Best-of-K verwendet die echte Zukunft und ist keine faire Rangfolge gegenüber
der deterministischen GRU. Die Mittelwert-Trajektorie kann physikalisch
unplausibel sein. Auch ein kleinerer ADE belegt keine bessere Erklärung von
Nachbarwirkungen. MoFlow besitzt bereits einen autoregressiven Decoder.

`--max-scenes` begrenzt nur eine ausdrücklich gekennzeichnete technische
Teilprüfung. Für belastbare Werte vollständige Splits und mehrere
Trainingsseeds verwenden. Test wird erst nach Festlegung der Konfiguration
mit `--split test` ausgewertet. Ein Smoke-Checkpoint ist kein trainierter
wissenschaftlicher Vergleich.

