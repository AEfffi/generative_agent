# Daten

Die Aufnahmen gehören dem Forschungszentrum Jülich und sind hier nicht enthalten.

Bidirektionaler Korridorversuch von 2009, symmetrischer Zustrom, Pedestrian Dynamics Data Archive:
<https://doi.org/10.34735/ped.2009.11>

1. Die 13 Textdateien `bot-300-*.txt` und `bot-360-*.txt` herunterladen.
2. Nach `data/raw/2009bidirectional_symmetric_trajectories_txt/` legen.
3. Szenen bauen:

```bash
.venv/bin/python scripts/prepare_dataset.py --dataset bidirectional-2009
```

Ergebnis sind drei Dateien unter `data/interim/moflow_bi2009/original/bi2009/` (`bi2009_train.pkl`, `bi2009_val.pkl`,
`bi2009_test.pkl`). Prüfsummen von train und val stehen in den Laufstempeln unter `outputs/`, Feld `daten_sha256`.

Eine Zeile der Rohdaten enthält Person, Bild, x, y, z in Zentimetern, 16 Bilder je Sekunde.
