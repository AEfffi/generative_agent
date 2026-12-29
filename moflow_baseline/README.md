# MoFlow-Original und Solo-MoFlow auf bi2009

Zwei Baselines aus dem unveränderten Code von MoFlow (Fu et al., 2025, <https://github.com/DSL-Lab/MoFlow>, Commit `f1b89b0`). Was verglichen wird
und nach welchen Regeln, haben wir vor den Ergebnissen festgelegt, die Vergleiche stehen in `evaluate.py`.

| Sicht | Baseline | Vorbild im Code der Autoren |
|---|---|---|
| `scene` | MoFlow-Original: ganze Szene gemeinsam, 12 Schritte auf einmal | Basketball (mehrere Personen, keine Drehung) |
| `solo` | Solo-MoFlow: jede Person einzeln | ETH/UCY (eine Person, Drehung in Laufrichtung) |

## Dateien

- `original/` – 24 Dateien der Autoren, unverändert, mit ihrer MIT-Lizenz. `original.sha256` hält die Prüfsummen fest.
- `juelich_encoder.py` – derselbe Encoder wie in `moflow_official`.
- `network.py` – hängt den Encoder ein und setzt die Personenzahl je Szene.
- `data.py` – bi2009 im Eingabeformat der Autoren.
- `run.py` – ruft `fm_eth.py`, `eval_eth.py` und `imle_eth.py` der Autoren mit ihren Schaltern auf.
- `check.py` – vergleicht Daten, Verlust, Gradient und gezogene Zukünfte mit dem Autorencode.
- `predict.py`, `shared.py` – Bahnen beider Baselines in Metern auf der Fläche, dazu der Closed-Loop von Solo-MoFlow.
- `check_predict.py` – rechnet Closed-Loop, Rückdrehung und Fehler auf einem zweiten Weg nach.
- `evaluate.py` – misst mit dem Code der Endtabelle und rechnet die festgelegten Vergleiche.
- `explain_t1.py` – Nachbarrosen von MoFlow-Original auf denselben Fällen wie bei unseren Modellen.
- `check_explain.py` – vergleicht Eingriffe, Gradient und Attention mit Vorhersagen ohne den Adapter, für Solo-MoFlow muss die Reaktion null sein.
- `server/` – Job, Einreichen, Abholen.

## Befehle

```bash
python -m moflow_baseline.check
```

```bash
bash moflow_baseline/server/submit.sh
```

```bash
bash moflow_baseline/server/download.sh
```

Danach auf den Validierungsdaten, nur als technische Prüfung:

```bash
python -m moflow_baseline.evaluate
```

Und genau einmal auf dem Testsatz. Gewichte und Code müssen dieselben sein wie auf den Validierungsdaten, der Code muss in Git gesichert sein:

```bash
python -m moflow_baseline.evaluate --split test --bestaetige-einmaligen-test
```

Nachbarrosen von MoFlow-Original (rechnet lange, `--phase student` und `--phase teacher`, fertige Szenen werden übersprungen):

```bash
python -m moflow_baseline.explain_t1 --phase student --teil 0/2
```

Der Autorencode heißt `models`, `utils`, `trainer` und `data`, wie Teile von `moflow_official`. Beide gehen deshalb nicht im selben Prozess.
