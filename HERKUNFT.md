# Herkunft des Codes

Verglichen wurde Datei für Datei mit [DSL-Lab/MoFlow](https://github.com/DSL-Lab/MoFlow) (Commit `f1b89b0`) und
[tsinghua-fib-lab/SPDiff](https://github.com/tsinghua-fib-lab/SPDiff).

| Modell | Vorbild | Programmcode |
|---|---|---|
| MoFlow | Fu et al., CVPR 2025 | Code der Autoren in `moflow_official/`, angepasst: Decoder, Trainingsziel, Masken für wechselnde Personenzahl |
| Baselines MoFlow-Original, Solo-MoFlow | Fu et al., CVPR 2025 | 24 Dateien der Autoren unverändert in `moflow_baseline/original/` (Prüfsummen in `original.sha256`), eigen sind Datenanbindung, Encoder für fehlende Punkte, Closed-Loop und Auswertung |
| Ego-MoFlow | MoFlow, Feinabstimmung nach Zhang et al., CAT-K | baut auf dem angepassten MoFlow-Code auf, eigen sind Decoder je Person, Feinabstimmung und Schrittwahl (`ego_moflow/`) |
| SPDiff | Chen et al., AAAI 2024 | eigene, kausale Umsetzung der Idee, kein Code der Autoren |
| Social-GRU | Idee von Social LSTM, Alahi et al., CVPR 2016 | eigene Umsetzung |
| Agenten-Policy | bekannte Bausteine | eigener Entwurf |
| Daten, Auswertung, Weltbaukasten, Nachrechnung der Gleichungen (`scripts/nachrechnung_modelle/`) | – | eigene Umsetzung |

Die veröffentlichten Zahlen der Originale gelten für keines dieser Modelle.

## `moflow_official/`: angepasster Code der MoFlow-Autoren

MIT-Lizenz, siehe [`moflow_official/LICENSE`](moflow_official/LICENSE). Die `README.md` in diesem Ordner ist die der Autoren
und beschreibt das Original. Die mitgelieferten Datensätze (ETH-UCY, NBA, SDD) und deren Skripte sind entfernt.

| Datei | Vorbild | Zustand |
|---|---|---|
| `models/utils/common_layers.py`, `models/utils/polyline_encoder.py` | gleichnamig | unverändert |
| `models/flow_matching.py` | gleichnamig | Kern unverändert (Interpolation, Umrechnung der Netzausgabe, Eingabeskalierung, Euler-Schritte, Trainingszeiten). Ergänzt: Masken, wahlweise Kollisions- und Vielfaltsterme, andere Mischung im Verlustmodus `both` |
| `models/backbone_juelich.py` | `backbone_eth_ucy.py` | Aufbau gleich. Ergänzt: Masken, Wahl des Decoders. Die Einbettung der Listenposition einer Person ist abgeschaltet |
| `models/context_encoder/juelich_encoder.py` | `eth_encoder.py` | Aufbau gleich. Ergänzt: Masken, fester Wert für fehlende Vergangenheitspunkte |
| `models/motion_decoder/mtr_decoder.py` | gleichnamig | Masken, dazu eine Korrektur: Im Original beginnt jeder Block wieder bei derselben Eingabe, sodass frühere Blöcke und die Zeitmodulation ohne Wirkung bleiben. Hier baut jeder Block auf dem vorigen auf. Das betrifft Ego-MoFlow (vier Blöcke) und beim Teacher D1 die Zeitmodulation (ein Block) |
| `models/motion_decoder/joint_autoregressive_decoder.py` | – | eigen: 12 gemeinsame Schritte in Metern, vom Teacher und Student von MoFlow verwendet |
| `models/trajectory_losses.py` | – | eigen: Kollisions- und Vielfaltsterm, bei den Endmodellen abgeschaltet |
| `models/imle.py` | gleichnamig | Prinzip gleich. Geändert: Abstand über die ganze Szenenzukunft statt je Person, kleiner Hilfsterm je Person, Masken |
| `trainer/*.py` | gleichnamig | Ablauf gleich. Ergänzt: Masken in allen Maßen, Szenendiagnosen, Wahl der Gewichte auf der Validierung |
| `utils/*.py` | gleichnamig | Normierung je Kanal, ungenutzte Funktionen entfernt, Geräteauswahl |
| `fm_juelich.py`, `imle_juelich.py`, `eval_juelich.py`, `data/`, `cfg/juelich/` | `fm_eth.py`, `imle_eth.py`, `eval_eth.py`, `cfg/eth_ucy/` | Startskripte, Datenlader und Einstellungen für die Jülich-Daten |

## Teacher D1 gegenüber dem Original

Code: `moflow_objectives/flow_matcher.py`, `variants.py`, `train_teacher.py`.

| | Original | D1 |
|---|---|---|
| Decoder | alle 12 Punkte auf einmal | 12 gemeinsame Schritte in Metern |
| Zukünfte je Trainingsschritt | ein Netzdurchlauf liefert 20 | 20 unabhängige Rauschziehungen mit je einer Zukunft |
| Verlust | nur die beste der 20 zählt, dazu ein Bewertungskopf | jede Ziehung gegen die echte Bahn, mittlerer quadrierter Abstand |
| verrauschte Eingabe | im Training für späte Zeiten meist ausgeblendet | immer sichtbar |
| Trainingszeiten | feste Mitte | Mitte und Streuung aus den Trainingsdaten gemessen |

## Student gegenüber dem Original

Code: `moflow_objectives/student.py`, `moflow_official/imle_juelich.py`. Gleich sind das Verfahren (IMLE) und der eine
Netzaufruf je Zukunft. Anders sind 8 statt 30 Kandidaten, der Abstand über die ganze Szene, der Decoder und der Start aus den
Gewichten des Teachers.

## SPDiff gegenüber dem Original

Alle Abweichungen stehen in [`spdiff_baseline/README.md`](spdiff_baseline/README.md), Abschnitt „Bewusste Änderungen
gegenüber dem Original“.
