# Social-GRU: einfaches soziales Schrittmodell als MoFlow-Vergleich

Kleine, deterministische Vergleichsbasis zu MoFlow auf Jülich 2009 bidirektional
(`bidirectional-2009` / `bi2009`). Sie ist **kein** destillierter MoFlow-Student
und keine neue Flow-Matching- oder Diffusionsvariante. Sie lernt ausschließlich
aus echten Trainingsdaten. „Social-GRU“ bezeichnet hier eine projektspezifische
rekurrente Architektur mit explizitem Nachbaraustausch. Sie ist an die
Social-LSTM/-GRU-Idee angelehnt, aber keine unveränderte Reproduktion eines
Papers.

Der MoFlow-F12-Decoder arbeitet intern ebenfalls schrittweise. Der Vergleich
lautet daher *komplexes generatives Modell gegen einfaches deterministisches
soziales Schrittmodell*, nicht „parallel gegen autoregressiv“.

## Was das Modell sieht

* Dieselben vorverarbeiteten Szenen wie der F12-Lauf `bi2009_ar_hier_v2_12g_m8`:
  `data/interim/moflow_bi2009`, Splits nach Aufnahmen (`DATASET_SPLITS`), Meter,
  90-Grad-Profil-Drehung, 0,4 s Raster, Anker = letzter beobachteter Punkt.
  Geladen wird über den vorhandenen `JuelichDataset` (`data.py` ist nur ein
  Adapter, keine zweite Pipeline).
* Pro Person 8 beobachtete Rohpositionen und deren Gültigkeit
  (`past_valid_mask`). Fehlende Zeitpunkte lassen den GRU-Zustand
  unverändert. Ein einzelner gültiger Punkt bedeutet *unbekannte*
  Geschwindigkeit, nicht Stillstand.
* Die Personenmenge kommt vom Startanker (`context_mask`). Im Rollout wird
  niemand nachgeladen und niemand entfernt.
* `target_mask` (strikte Kohorte) und `future_valid_mask` wirken nur auf Loss
  und Auswertung. Die vom Loader kausal aufgefüllten Zukunftstails sind keine
  Ground Truth und gehen nicht in den Loss ein.
* Normierung: die vorhandene Min-Max-Statistik des Trainingssplits
  (Position und Geschwindigkeit). Sie ist als Buffer Teil des Checkpoints.

## Was es pro Schritt ausgibt und wie es zwölf Schritte frei läuft

```
Vergangenheit --History-GRU--> Zustand h_i am Anker
für h = 1..12:
    alle lesen denselben Szenenzustand (Position, Geschwindigkeit, h)
    Nachricht j->i = MLP(x_j-x_i, v_j-v_i, h_j, h_i) * exp(-d^2/(2*1,5 m^2))
    message_i = Summe_j g_ij w_ij m_ij / (1 + Summe_j w_ij)   (kein Selbstpfad)
    GRU-Zelle(eigene Merkmale, message_i, h_i) -> Kopf -> Verschiebung [B,A,2]
    neue Position = Position + Verschiebung   (für alle gleichzeitig)
```

* Genau eine nächste Verschiebung pro Modellschritt. Im freien Rollout werden
  nur eigene Vorhersagen zurückgeführt. Die Hidden States laufen über alle
  zwölf Schritte weiter.
* Modellannahme `output_mode: velocity_residual`: Verschiebung = letzte
  Geschwindigkeit · 0,4 s + gelernte Korrektur. Ungelernt ist das exakt
  Constant Velocity. Alternative: `displacement`.
* Training: maskierter mittlerer euklidischer Positionsfehler über echte
  Zukunftspunkte, Gradienten durch den ganzen freien Rollout (kein `detach`).
  Curriculum 1 → 4 → 8 → 12 Schritte, wobei Horizont 1 das One-Step-Vortraining
  aus echter Vergangenheit ist. Checkpointwahl nur auf Validierung (ADE bei
  4,8 s, freier Rollout).
* Deterministisch, K=1. Die Regression kann mehrere plausible Wege
  (links/rechts ausweichen) mitteln. Das ist eine echte Einschränkung
  gegenüber MoFlow.

## Fairer Vergleich

`evaluate.py` und `moflow_reference.py` nutzen dieselben Metrikfunktionen wie
MoFlow (`compute_masked_ade_fde`, `compute_masked_jade_jfde`) auf derselben
strikten Kohorte. ADE/FDE sind personengewichtet, JADE/JFDE szenengewichtet.
Gemeldet werden Horizonte 1,2/2,4/3,6/4,8 s, die Fehler je Schritt und die
Nenner.

| Protokoll | Art |
|---|---|
| Social-GRU, 1 Pfad | fair, K=1 |
| Constant Velocity | fair, K=1 |
| MoFlow fester Sampleindex 0, Seed 42 | fair, K=1, GT-unabhängig (kein Szenenscore im Student) |
| MoFlow Mittelwert-Trajektorie der 20 Samples | K=1, GT-unabhängig, kein Modell-Sample |
| MoFlow Fehler gemittelt über 20 Samples | Zusatzgröße |
| MoFlow Best-of-20 | **Oracle**, keine faire Rangfolge |
| Social-GRU One-Step mit echten Vorgängern | **Oracle-Diagnose** |
| Social-GRU, alle Nachbarnachrichten aus | Diagnose, keine trainierte Ablation |

Eine deterministische Regression tendiert zum bedingten Mittel; ein einzelnes
Sample eines generativen Modells streut. Ein-Pfad-Fehler bevorzugen daher
gemittelte Vorhersagen. Die MoFlow-Mittelwert-Trajektorie ist deshalb das
aussagekräftigere Gegenstück zur Social-GRU als ein einzelnes Sample.

Die MoFlow-Referenz wurde gegen die gespeicherten Testmetriken des F12-Students
geprüft: Best-of-20 ADE/FDE bei 4,8 s beträgt neu 0,2049/0,3002 m, gespeichert
0,2050/0,3003 m. Das Mittel über die Samples ist mit 0,5329 m identisch.
Kohorte: 14 306 Zielpersonen in 446 Szenen.

## Nachbarwirkung in Schritt h (`intervention.py`)

* **Gate** `receiver=i, sender=j` am Nachrichtenausgang, nur im physischen
  Schritt h, mit festem Normalisierungsnenner. Der Selbstzweig bleibt.
* Der Zustand unmittelbar vor h wird gespeichert und geklont (Positionen,
  Geschwindigkeiten, Hidden States). Danach werden **direkter Effekt**
  (Änderung der Verschiebung in h, x/y und Betrag in cm) und
  **fortgepflanzter Effekt** (beide Szenen frei bis 4,8 s) verglichen.
* Ergänzend gibt es die lokale Jacobi-Matrix d Verschiebung_i / d Position_j
  sowie Gradienten nach allen beobachteten Rohpositionen über den vollen
  Rechenweg. Gespeichert werden Rohwerte, gerichtet und nicht normiert.
* Grenzen: Das Gate entfernt nur den lokalen Nachrichtenpfad. Information
  über j im Hidden State und Pfade über andere Personen bleiben erhalten. Es
  ist kein Nachweis menschlicher Kausalität. Nähe oder Nachrichtengewichte
  allein sind keine Erklärung.

## Befehle

Alle Befehle laufen im Projektordner. Ausgaben liegen unter `outputs/simple_social_step/`.

```bash
.venv/bin/python -m simple_social_step.data
```

```bash
.venv/bin/python -m pytest tests/test_simple_social_step.py -q
```

```bash
.venv/bin/python -m simple_social_step.train --profile smoke --run-name smoke --device cpu
```

```bash
.venv/bin/python -m simple_social_step.train --profile pilot --run-name pilot_seed42 --device cpu
```

```bash
.venv/bin/python -m simple_social_step.train --profile full --run-name full_seed42
```

```bash
.venv/bin/python -m simple_social_step.train --profile full --run-name full_seed42 --resume outputs/simple_social_step/full_seed42/checkpoint_last.pt
```

```bash
.venv/bin/python -m simple_social_step.moflow_reference --split val --device cpu
```

```bash
.venv/bin/python -m simple_social_step.evaluate --checkpoint outputs/simple_social_step/pilot_seed42/checkpoint_best.pt --split val --moflow-metrics outputs/simple_social_step/moflow_reference/moflow_student_val_metrics.json
```

```bash
.venv/bin/python -m simple_social_step.intervention --checkpoint outputs/simple_social_step/pilot_seed42/checkpoint_best.pt --split val --step 3
```

```bash
.venv/bin/python -m simple_social_step.person_influence --checkpoint outputs/simple_social_step/pilot_seed42/checkpoint_best.pt --split val
```

```bash
.venv/bin/python -m simple_social_step.figures --run-dir outputs/simple_social_step/pilot_seed42 --split val --moflow-metrics outputs/simple_social_step/moflow_reference/moflow_student_val_metrics.json
```

```bash
.venv/bin/python -m simple_social_step.edge_stability
```

Cluster (lädt nur dieses Paket, den Test und das Jobskript hoch; vorhandene
MoFlow-Checkpoints bleiben unberührt):

```bash
./upload_and_submit_simple_social_step.sh smoke
```

```bash
./upload_and_submit_simple_social_step.sh full
```

```bash
./download_simple_social_step.sh full_seed42
```

`simple_social_step.job` trainiert, erzeugt die MoFlow-Referenz für val und
test (einmalig), wertet beide Splits aus und erzeugt Eingriff und Bilder auf
Validierung. Test liefert nur Zahlen der festgehaltenen Konfiguration.

Lokal ist die CPU für dieses Modell schneller als MPS (0,5 s gegenüber 1,9 s
pro Update). `--device auto` wählt deshalb CUDA oder CPU.

## Bilder

`figures.py` erzeugt im Lauf-Ordner `figures_<split>/`:

1. `01_architektur.png`: Schema ohne Ergebnisse
2. `02_szene.png`: reale Validierungsszene mit Vergangenheit, echter Zukunft,
   Social-GRU, Constant Velocity und MoFlow (fester Index, gleicher Anker).
   Die Auswahl erfolgt nur nach der Beobachtung, nicht nach dem Fehler:
   frontale Begegnung mit entgegenkommender Person, kleinster seitlicher
   Versatz, geschätzte Begegnung kurz nach Schritt h. Ersatzweise
   `--selection dense` (dichteste Umgebung).
3. `03_fehlerkurve.png`: Fehler je Schritt, Wert bei 4,8 s = FDE. Links
   nur fair vergleichbare Ein-Pfad-Protokolle, rechts Oracle-, Zusatz- und
   Diagnosegrößen.
4. `04_eingriff.png`: Original gegen einmal abgeschaltete Kante j→i, mit Pfeil
   für den direkten Effekt und Kurve für die spätere Abweichung
5. `05_direkte_effekte.png`: alle Kanten einer festen, gleichmäßigen
   Szenenauswahl, direkter Effekt gegen Abstand

Dazu kommt `figures_manifest.json` mit Checkpoint, Seed, Updates, Szene und
Auswahlregeln. Kurze Läufe tragen die Beschriftung **PILOTLAUF** bzw.
**SMOKE-TEST**.

