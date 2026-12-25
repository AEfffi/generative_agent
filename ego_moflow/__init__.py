"""Original-MoFlow als Ego-Agent: ein Schritt je Person, feste Wahl (Bauplan 05.12.2026).

Bauplan: ``docs/Gemini_Rueckfrage_Ego_MoFlow_2026-12-05.md``; Geminis Prüfung und die Entscheidungen:
``docs/gemini_einarbeitung_2026-11-25/vorschlaege/2026-12-05_rueckmeldung_ego_moflow.md`` (Abschnitt 7).

Aufbau: gemeinsamer Szenen-Encoder des Originals (6 All-to-all-Schichten über alle Personen) und getrennter
Ein-Personen-Decoder (MTR-Decoder des Originals, je Person eine eigene Szene mit einer Person). Ausgabe je Person
20 Kandidaten für den nächsten Schritt Δp (0,4 s). Gewählt wird fest, ohne Ziehung:

* Teacher (Flow Matching wie das Original): argmax des ``cls_head``, festes 2D-Startrauschen für alle Personen.
* Student (IMLE wie das Original, Chamfer je Person): Medoid der 20 Kandidaten, fester Rauschvektor z.
* Student mit Bewertungskopf: kleiner ``score_head`` auf dem eingefrorenen Ausgabetoken des fertigen Students.

``moflow_official``, ``agent_based_pedestrians``, ``moflow_objectives`` und ``agent_flow`` werden nur importiert.
"""
import moflow_objectives  # noqa: F401  (setzt den Suchpfad für moflow_official)
