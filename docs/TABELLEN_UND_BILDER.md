# Tabellen und Bilder der Arbeit und ihre Skripte

Alle Befehle laufen im Hauptordner, zum Beispiel `.venv/bin/python -B output/overleaf/…/tabellen.py`. Die Spalte „braucht“ sagt, was vorliegen muss:

- **Repository:** Die gespeicherten Ergebnisse in diesem Repository reichen, das Skript läuft sofort.
- **Einzelergebnisse:** Das Skript liest Werte je Szene. Diese Dateien (Ordner `teile/`, zusammen über 1 GB) sind nicht enthalten, weil sie
  Bahnen aus den Versuchsdaten enthalten. Sie entstehen neu, wenn man die Auswertungen aus der [README](../README.md) mit Daten und Gewichten rechnet.

## Tabellen

| Label | Inhalt | Skript | braucht |
|---|---|---|---|
| `tab:endtabelle`, `tab:verhalten` | Genauigkeit und Verhalten, Testsatz | `output/overleaf/kapitel4_21_22_2026-12-26/tabellen.py` | Repository |
| `tab:endtabelle_val`, `tab:verhalten_val` | dasselbe auf dem Validierungssatz | dasselbe | Repository |
| `tab:hauptvergleiche`, `tab:ergaenzende_vergleiche` | Modellvergleiche mit 95-%-Bereich, auch Quelle von `tab:vergleiche_genauigkeit` und `tab:vergleiche_verhalten` | dasselbe | Repository |
| `tab:closed_loop` | MoFlow im Open- und Closed-Loop | dasselbe, Werte aus `berechnen.py` (`berechnet.json`) | Repository, für `berechnen.py` Einzelergebnisse |
| `tab:moflow_varianten` | MoFlow-Varianten und Baselines | `scripts/tabelle_varianten.py` | Repository |
| `tab:baseline_vergleiche` | Vergleiche mit den Baselines | `output/overleaf/kapitel4_baselines_2026-12-26/baseline_tabellen.py test`, Ausgabe `baselines_test.tex` | Einzelergebnisse |
| `tab:person_130` | einflussreichster Nachbar von Person 130 | `output/overleaf/kapitel4_grafiken/Claude_Auswahl/tabelle_person_130.py` | Repository |
| `tab:modelle_untereinander` | Übereinstimmung der Modelle | `output/overleaf/kapitel4_grafiken/Claude_Auswahl/tabelle_untereinander.py` | Repository |
| `tab:sichtfeld` | Einfluss je Bereich | `output/overleaf/kapitel4_25_2026-12-25/auswertung_425.py`, Werte in `werte_425.json` | Einzelergebnisse |
| `tab:quotient_einflussmasse`, `tab:einflussmasse_einzelwerte` | Quotienten und Einzelwerte aller Einflussmaße | `output/overleaf/kapitel4_endauswertung_2026-12-26/tabellen.py` | Repository |
| `tab:einflusswege` | Wege des Einflusses im MoFlow-Student | `outputs/abschluss_20261115/nachbaranalyse_ergaenzung_20261225/einflusswege.py`, danach `einflusswege_auswertung.py`, Werte in `einflusswege_24.json` | Daten und Gewichte |
| `tab:baseline_nachbarn` | Reaktion der Baselines auf Nachbarn | `output/overleaf/kapitel4_baselines_2026-12-26/nachbar_tabelle.py` | Repository |
| `tab:zwei_modelle` | zwei Modelle in einer Szene | `outputs/abschluss_20261115/ausblick_gegeneinander/kurztest.py`, danach `output/overleaf/kapitel5_ego_moflow_2026-12-26/pruefung/gemischte_laeufe.py`, Werte in `gemischte_laeufe.json` | Daten und Gewichte |

Die von den Skripten geschriebenen `.tex`-Dateien liegen daneben. `pruefe_tabellen.py` in den Ordnern vom 26.12. rechnet jede Zelle auf einem
zweiten Weg aus den Einzelergebnissen nach.

## Bilder

Die Bilder brauchen LaTeX (`pdflatex`, Schrift Latin Modern).

| Bild | Skript | braucht |
|---|---|---|
| `k3_nachbarrose_vergleich_agent` | `output/overleaf/kapitel3_34_2026-12-24/bild_nachbarrose.py agent_s42` | Einzelergebnisse |
| `k3_sichtfeld_agent` | `output/overleaf/kapitel3_34_2026-12-24/bild_sichtfeld.py agent_s42` | Einzelergebnisse |
| `k4_bahnen_modelle_130` | `output/overleaf/kapitel4_2_2026-12-27/bild_bahnen/rechnen.py`, danach `bild.py` | Daten und Gewichte |
| `k4_beide_anteile`, `k4_anteile_gru_spdiff`, `k4_anteile_teacher_ego` | `output/overleaf/kapitel4_grafiken/Claude_Auswahl/beide_anteile.py` | Einzelergebnisse |
| `k4_vergleich_einflussmasse` | `output/overleaf/kapitel4_24_2026-12-24/bild_vergleich.py` | Repository |
| `k4_beide_rosen` | `output/overleaf/kapitel4_grafiken/Claude_Auswahl/beide_rosen.py` | Einzelergebnisse |
| `k4_rosen_modelle_1`, `k4_rosen_modelle_2` | `output/overleaf/kapitel4_grafiken/Claude_Auswahl/rosen_modelle.py` | Einzelergebnisse |
| `k4_sichtfeld_abstand` | `docs/Uebergabe_2026-12-27/8_Bilder_und_Anhang/entwurf_bild_4_2_5/bild.py` | Einzelergebnisse |
| `k4_reaktion_weite` | `output/overleaf/kapitel4_24_2026-12-24/bild_reaktion.py` | Repository |
| `k4_anteile_original_student`, `k4_rosen_original` | `output/overleaf/kapitel4_baselines_2026-12-26/bild_original.py`, `bild_rosen_original.py` | Einzelergebnisse |
| `k5_zwei_modelle` | `outputs/abschluss_20261115/ausblick_gegeneinander/bild_mittel.py` | Einzelergebnisse |

Reine Schemazeichnungen (Netzaufbau, Ablauf) enthalten keine Messwerte und sind hier nicht enthalten.
