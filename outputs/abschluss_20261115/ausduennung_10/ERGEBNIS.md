# Ausdünnungskurve auf val (Prüfbedingung 4)

Erstellt mit `model_comparison/thinning_report.py` aus 125 von 125 Szenen (jede 3. val-Szene; Aufnahmen: bot-300-065-065, bot-360-120-120). Kein Training, alle Gewichte unverändert, test unberührt.

## Was die Kurven zeigen

_Notiz vom 19.11.2026. Stand: alle Modelle vollständig, auch SPDiff (125 Szenen, Stufen 0 bis 80 % in 10er-Schritten, alles aus einem Ordner `ausduennung_10/`). Die früher gezeigten Zwischenstufen 2,5/5/15/25/75 % sind gerechnet, stehen aber nicht in der Tabelle._

**Kurz:** Bis etwa 20 bis 30 % entfernte Personen bleiben alle Modelle stabil; der Verlauf ist glatt und ohne Sprünge. Darüber trennen sich die Modelle. MoFlow (Student und Teacher) hält Tempo und Kontaktanteil, läuft aber öfter hinter die Wand. Social-GRU und Agenten-Policy werden schneller und haben mehr Kontakt in Gegenbegegnungen. SPDiff liegt dazwischen: Kontakt in Gegenbegegnungen gleichbleibend (aber von Anfang an am höchsten), Tempo steigt, und es läuft am stärksten hinter die Wand. Die Agenten-Policy hat trotzdem bis 70 % die wenigsten Kontakte.

1. **Bis 20 % passiert wenig.** Der Anteil der Gegenbegegnungen mit Kontakt ändert sich von 0 % auf 20 % bei Student und Teacher um weniger als einen halben Punkt (16,5 → 16,7 % und 14,7 → 15,1 %), bei der Agenten-Policy von 5,9 auf 6,7 %, bei Social-GRU von 16,5 auf 19,6 %. Der Fehler derselben Person gegen die echte Zukunft wächst bis 20 % um 0,9 bis 2,8 cm (bei 10 % um 0,5 bis 0,9 cm). Für den Einsatz in ähnlich dichten Szenen ist das die wichtigste Aussage: Fehlen einzelne Personen, kippt kein Modell.

2. **Der Kontaktanteil je Person fällt bei allen, das ist kein Verdienst der Modelle.** Mit weniger Personen gibt es weniger mögliche Partner; auch bei den echten Bahnen fällt er (3,7 → 0,9 %). Aussagekräftig ist deshalb der Anteil der Gegenbegegnungen mit Kontakt, er hängt nicht von der Zahl der Partner ab (echte Bahnen: durchgehend rund 0,5 %).

3. **MoFlow hält den Kontaktanteil, verliert aber die Wand.** In Gegenbegegnungen bleibt der Kontaktanteil über die ganze Kurve fast gleich (Student 16,5 % bei 0 % und 16,7 % bei 80 %, höchstens 17,8 %; Teacher 14,7 → 15,5 %, höchstens 16,8 %). Das Tempo ändert sich kaum (0,99 → 1,02). Hinter die Wand laufen aber ab 50 % mehr Bahnen: Student 1,0 → 1,7 % bei 50 % und 4,1 % bei 80 %, Teacher 1,5 → 2,2 % und 4,6 %. Social-GRU (rund 0,9 %) und Agenten-Policy (rund 0,1 %) bleiben hier unverändert.

4. **Social-GRU und Agenten-Policy werden schneller und stoßen in Gegenbegegnungen öfter zusammen.** Ihr Tempo steigt gleichmäßig von 0,98 auf 1,22 und 1,21 des beobachteten Tempos (bei 30 % schon 1,06 und 1,04); MoFlow und die echten Bahnen bleiben bei 1,0. Der Kontaktanteil in Gegenbegegnungen steigt bei der Agenten-Policy von 5,9 auf 15,1 % und bei Social-GRU von 16,5 auf 32,2 %. Social-GRU erreicht bei 30 % die konstante Geschwindigkeit (20,4 gegen 20,1 %) und liegt ab 40 % deutlich darüber. Die Agenten-Policy bleibt bis 70 % unter MoFlow (12,8 gegen 16,8 und 17,2 %) und liegt erst bei 80 % gleichauf (15,1 gegen 15,5 und 16,7 %). Warum der Kontakt steigt, ist offen: Das höhere Tempo ist ein Kandidat, das Fehlen der gewohnten Umgebung ein anderer.

5. **Die Modelle reagieren verschieden weit.** Bei 10 % und 20 % verschiebt sich eine Person direkt neben einer entfernten (unter 1 m) bei der Agenten-Policy um 28,6 cm, weit weg (über 4 m) nur um 7,3 cm; Social-GRU ebenso (26,2 → 7,6 cm). Bei MoFlow verschieben sich weit entfernte Personen fast so stark wie nahe (Student 16,3 → 14,9 cm, Teacher 18,8 → 17,2 cm). MoFlow reagiert also auf die Szene als Ganzes, die beiden anderen auf die Nachbarschaft. Das passt zum Weglassen einzelner Personen in Auftrag 2.

6. **Der Fehler gegen die echte Zukunft sagt hier wenig.** Er steigt bei Social-GRU und Agenten-Policy stark (ADE 0,30 → 0,59 m und 0,31 → 0,56 m bei 80 %), bei MoFlow weniger (Student 0,37 → 0,45 m, Teacher 0,40 → 0,49 m); um 50 % kreuzen sich die Kurven. Die echten Menschen gingen aber noch im dichten Strom. Ein Modell, das in der leereren Szene schneller geht, wird dafür bestraft, obwohl das Verhalten plausibel sein kann. Aus dieser Kurve lässt sich nicht ablesen, welches Verhalten richtig ist.

7. **Die beiden Aufnahmen unterscheiden sich.** Das Schnellerwerden von Social-GRU und Agenten-Policy kommt fast nur aus `bot-360-120-120`: Dort steigt ihr ADE von 0,29 auf 0,63 m und von 0,30 auf 0,61 m. In `bot-300-065-065` bleibt er fast flach (Agenten-Policy 0,354 → 0,372 m, Social-GRU 0,336 → 0,382 m); dort weicht MoFlow sogar stärker von der vollen Szene ab als die beiden anderen (bei 80 %: 36 und 38 cm gegen 19 und 24 cm). Die Aussagen 4 und 6 gelten also vor allem für die dichtere Aufnahme.

8. **Seeds:** Die beiden Teacher-Seeds verlaufen fast gleich. Die fünf Seeds der Agenten-Policy liegen verschieden hoch (Gegenbegegnungen mit Kontakt bei 0 %: 4,3 bis 7,6 %), steigen aber alle (bei 80 %: 9,8 bis 18,4 %).

9. **SPDiff hält den Kontaktanteil, wird aber schneller und verliert die Wand am stärksten.** Der Anteil der Gegenbegegnungen mit Kontakt bleibt über die ganze Kurve fast gleich (22,6 % bei 0 %, 22,3 % bei 80 %, höchstens 22,8 %), liegt aber schon in der vollen Szene über allen anderen gelernten Modellen und sogar über der konstanten Geschwindigkeit (20,6 %). Das Tempo steigt von 1,02 auf 1,17 des beobachteten, weniger als bei Social-GRU und Agenten-Policy (1,22 und 1,21). Hinter die Wand laufen 2,3 % der Bahnen bei 0 %, 3,5 % bei 50 % und 8,1 % bei 80 %, fast doppelt so viele wie bei MoFlow (Student 4,1 %, Teacher 4,6 %). Die Reichweite ist lokal wie bei Social-GRU und Agenten-Policy: Bei 10 % und 20 % verschiebt sich eine Person direkt neben einer entfernten um 19,5 cm, weit weg (über 4 m) nur um 8,2 cm. ADE gegen die echte Zukunft 0,368 → 0,531 m. SPDiff passt also in keine der beiden Gruppen ganz: Beim Kontakt verhält es sich wie MoFlow, beim Tempo und der Reichweite wie Social-GRU und Agenten-Policy.

**Grenzen:** val hat nur zwei Aufnahmen; der Bereich in Klammern (Zeitblöcke von 8 s) ist eher zu schmal. Entfernt wird zufällig; echte dünnere Ströme sehen anders aus (sie ordnen sich neu). Es gibt keine echte Vergleichsbahn für die ausgedünnte Szene, deshalb zeigt die Kurve Stabilität und Art der Reaktion, nicht Richtigkeit. Alle Stufen stammen aus einem Lauf (`ausduennung_10/`); die schnellen Modelle sind auf den gemeinsamen Stufen bitgleich mit den früheren Läufen `ausduennung/` und `ausduennung_c/`. SPDiff lief auf einer Server-GPU (Job 9753399, 55 min); die Probeszene stimmt mit dem CPU-Lauf bis auf 3·10⁻⁶ m überein, Zählmaße gleich.

![Ausdünnungskurven](kurven.png)

_Abbildung: Ausdünnungskurven je Modell über dem Anteil zufällig entfernter Personen. Kontakt, Abstand und Wand zählen nur unter den Verbleibenden; die schwarze Linie zeigt dasselbe für die echten Bahnen. ADE gegen die echte Zukunft nur mit Vorbehalt, denn die echten Menschen haben noch auf die Entfernten reagiert. Striche: 95-%-Bereich (Bootstrap über Zeitblöcke von 8 s)._

## Vorgehen

- **Entfernen:** Aus jeder Szene werden zufällig k = round(Anteil · N) der N Personen gestrichen. Sie fehlen in der Eingabe ganz; für die Modelle waren sie nie da. Innerhalb einer Ziehung sind die Stufen geschachtelt (wer bei 10 % fehlt, fehlt auch bei 20 %).
- **Ziehung heißt: einmal auslosen, wer entfernt wird.** Mehrere Ziehungen je Stufe sind mehrere verschiedene ausgedünnte Fassungen derselben Szene. Das ist etwas anderes als die 20 Zukünfte, die Student und Teacher je Szene ausgeben. Gemittelt werden nie Bahnen, sondern nur die Messwerte: Kontakt wird in jeder Zukunft und jeder Ziehung für sich ausgezählt (ja oder nein), danach wird der Anteil gebildet.
- **Alle Maße betreffen die ganzen 12 vorhergesagten Schritte (4,8 s),** nicht nur den nächsten Schritt: Kontakt, Wand und kleinster Abstand irgendwann in den 12 Schritten; Abweichung und ADE als Mittel über die 12 Schritte, FDE und „nach 4,8 s“ am letzten Schritt. Social-GRU und Agenten-Policy gehen dafür 12 Schritte nacheinander, MoFlow gibt alle 12 auf einmal aus.
- **Gleiche Ziehungen für alle Modelle**, gleiche Gewichte, Modell-Seed 42 + Szenenindex. Jede verbleibende Person behält das Rauschen, das sie in der vollen Szene hatte. Die Abweichung von der vollen Szene kommt also allein vom Entfernen und ist bei 0 % genau null.
- **Gemessen wird nur an Verbleibenden** der Kohorte von Messung A (volle echte Zukunft, zwei gültige letzte Punkte). Kontaktgrenze 0,275 m (1-%-Quantil des nächsten Nachbarn im Training).
- **Drei Bezüge:** physikalische Kriterien; die Vorhersage derselben Person in der vollen Szene; die echte Zukunft nur mit Vorbehalt, denn die echten Menschen haben noch auf die Entfernten reagiert.
- **Bereich in Klammern:** 95 % aus 2000 Bootstrap-Ziehungen über Zeitblöcke von 8 s (18 Blöcke). val hat nur zwei Aufnahmen, ein Bootstrap über Aufnahmen geht nicht. Benachbarte Blöcke teilen Personen; der Bereich ist eher zu schmal.
- **Mehrere Seeds:** Teacher D1 und Agenten-Policy sind das Mittel ihrer Seeds; die einzelnen Seeds stehen unten.

## Umfang je Stufe

| entfernt (Soll) | Ziehungen | Szenen | Szenen × Ziehungen | entfernt im Mittel | bleiben im Mittel | entfernt tatsächlich | gemessene Personen | Gegenbegegnungen |
|---|---|---|---|---|---|---|---|---|
| 0 % | 1 | 116 | 116 | 0,0 | 45,7 | 0,0 % | 3361 | 3471 |
| 10 % | 2 | 115 | 230 | 4,6 | 41,4 | 10,1 % | 6048 | 5576 |
| 20 % | 2 | 115 | 230 | 9,2 | 36,9 | 20,0 % | 5368 | 4434 |
| 30 % | 2 | 115 | 230 | 13,9 | 32,2 | 30,1 % | 4717 | 3398 |
| 40 % | 3 | 115 | 345 | 18,4 | 27,6 | 40,0 % | 6083 | 3636 |
| 50 % | 3 | 115 | 342 | 23,4 | 23,0 | 50,5 % | 5038 | 2481 |
| 60 % | 4 | 116 | 456 | 27,8 | 18,5 | 60,0 % | 5414 | 2078 |
| 70 % | 5 | 116 | 570 | 32,5 | 13,9 | 70,0 % | 5040 | 1471 |
| 80 % | 8 | 115 | 880 | 37,9 | 9,5 | 80,0 % | 5386 | 1045 |

Szenen, die für eine Stufe zu klein sind (k = 0), zählen dort nicht mit. Gegenbegegnungen: Paare, die bei geradem Weitergehen in 4,8 s aufeinanderträfen und von denen beide bleiben.

## Physikalische Kriterien

### Kontakt [%]

Anteil der verbleibenden Personen, die einer anderen verbleibenden Person näher kommen als die Kontaktgrenze (Mittel über die Zukünfte). Mit weniger Personen gibt es weniger mögliche Partner; der Maßstab je Stufe ist deshalb die Zeile der echten Bahnen.

| Quelle | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|
| echte Bahnen | 3,7 (2,2–5,2) | 3,3 (1,9–4,6) | 2,9 (1,6–4,1) | 2,4 (1,4–3,4) | 2,3 (1,2–3,4) | 1,8 (0,9–2,8) | 1,6 (0,9–2,3) | 1,2 (0,6–1,7) | 0,9 (0,3–1,5) |
| konstante Geschwindigkeit | 64,6 (57,1–70,3) | 61,8 (54,4–67,4) | 58,4 (51,2–64,0) | 54,1 (46,8–59,7) | 49,8 (42,6–55,3) | 44,5 (37,6–49,6) | 38,6 (32,0–43,4) | 32,0 (26,8–36,1) | 22,7 (18,0–27,2) |
| MoFlow Student (aus D1) | 33,9 (29,7–38,0) | 32,2 (28,1–35,9) | 30,5 (26,7–34,1) | 28,3 (24,7–32,2) | 25,5 (22,4–28,4) | 22,9 (19,8–25,8) | 20,0 (17,1–22,5) | 16,8 (14,7–18,9) | 12,6 (10,5–14,6) |
| MoFlow Teacher D1 (Seeds 42, 43) | 38,8 (34,9–42,2) | 36,6 (32,9–40,0) | 34,4 (30,8–38,0) | 31,9 (28,2–35,4) | 28,8 (25,6–31,7) | 25,3 (22,4–27,8) | 22,0 (19,3–24,5) | 18,6 (16,0–21,0) | 12,8 (10,9–14,6) |
| SPDiff | 52,2 (46,1–58,0) | 49,3 (43,1–55,2) | 45,8 (39,9–51,9) | 42,4 (36,7–48,2) | 37,3 (31,7–43,2) | 32,9 (27,5–38,9) | 28,5 (23,4–33,6) | 24,0 (19,5–28,7) | 17,4 (13,8–20,5) |
| Social-GRU | 33,7 (27,7–40,6) | 33,9 (28,3–40,2) | 33,6 (27,9–40,3) | 32,4 (27,3–38,2) | 32,2 (26,5–38,8) | 30,3 (25,0–36,0) | 28,0 (22,7–33,2) | 26,3 (21,3–30,7) | 20,5 (15,3–25,1) |
| Agenten-Policy 6 m (Seeds 42–46) | 17,0 (14,1–20,1) | 16,3 (13,8–19,0) | 15,8 (13,3–18,7) | 15,4 (13,0–18,2) | 15,0 (12,5–17,9) | 14,3 (11,9–16,9) | 13,2 (10,9–15,6) | 12,9 (10,8–14,8) | 11,0 (8,3–13,3) |

### Gegenbegegnungen mit Kontakt [%]

Anteil der Gegenbegegnungen, in denen sich die beiden näher kommen als die Kontaktgrenze. Dieses Maß hängt nicht von der Zahl der Partner ab.

| Quelle | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|
| echte Bahnen | 0,5 (0,2–0,7) | 0,5 (0,2–0,8) | 0,5 (0,2–0,9) | 0,5 (0,2–0,9) | 0,6 (0,2–1,1) | 0,6 (0,1–1,1) | 0,6 (0,2–1,1) | 0,5 (0,2–1,1) | 0,6 (0,0–1,4) |
| konstante Geschwindigkeit | 20,6 (18,2–24,0) | 20,2 (17,3–23,7) | 20,5 (17,7–24,4) | 20,1 (17,1–24,0) | 20,5 (17,6–24,7) | 21,0 (18,0–26,0) | 21,6 (18,1–25,8) | 22,4 (18,5–28,4) | 21,3 (18,2–25,0) |
| MoFlow Student (aus D1) | 16,5 (14,4–19,7) | 16,5 (14,4–19,6) | 16,7 (14,7–19,8) | 16,8 (14,8–19,4) | 16,9 (15,0–19,6) | 17,8 (15,3–21,3) | 17,6 (15,7–20,1) | 17,2 (15,3–20,0) | 16,7 (14,6–18,9) |
| MoFlow Teacher D1 (Seeds 42, 43) | 14,7 (13,0–17,4) | 14,8 (13,1–17,7) | 15,1 (13,4–17,8) | 15,4 (13,9–18,1) | 15,6 (13,9–18,2) | 15,5 (13,5–18,4) | 15,9 (14,2–18,6) | 16,8 (15,0–19,5) | 15,5 (14,1–17,7) |
| SPDiff | 22,6 (20,9–25,7) | 22,5 (20,8–25,7) | 22,6 (20,8–25,6) | 22,5 (20,8–25,1) | 22,4 (21,0–24,3) | 22,7 (21,0–24,5) | 22,8 (21,1–24,9) | 22,8 (21,4–24,7) | 22,3 (20,2–24,8) |
| Social-GRU | 16,5 (14,1–20,5) | 17,8 (15,5–21,4) | 19,6 (17,2–23,6) | 20,4 (18,6–23,2) | 23,2 (20,8–25,4) | 24,1 (21,2–26,6) | 26,7 (23,6–29,6) | 29,8 (25,8–35,0) | 32,2 (27,8–37,5) |
| Agenten-Policy 6 m (Seeds 42–46) | 5,9 (4,4–8,6) | 6,2 (4,8–8,6) | 6,7 (5,2–9,3) | 7,4 (6,2–9,6) | 8,4 (7,1–10,5) | 9,6 (8,4–11,5) | 10,7 (9,5–12,7) | 12,8 (10,9–15,7) | 15,1 (13,6–17,4) |

### Gegenbegegnungen, Passage abgeschlossen [%]

| Quelle | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|
| echte Bahnen | 83,9 (79,4–91,4) | 83,6 (79,4–90,8) | 83,3 (78,7–90,8) | 84,0 (79,6–91,1) | 84,5 (80,1–91,3) | 85,2 (80,5–91,9) | 83,9 (78,8–91,6) | 83,4 (79,2–90,6) | 82,8 (78,4–89,9) |
| konstante Geschwindigkeit | 68,2 (65,0–73,1) | 68,7 (65,4–73,6) | 68,2 (64,9–73,2) | 69,4 (66,1–73,9) | 69,1 (65,5–73,7) | 68,9 (64,5–74,0) | 67,5 (63,0–73,5) | 65,9 (60,6–71,1) | 66,0 (62,4–71,2) |
| MoFlow Student (aus D1) | 68,0 (64,7–73,3) | 68,5 (65,4–73,3) | 68,6 (65,3–73,6) | 68,7 (65,1–74,2) | 69,7 (66,0–74,4) | 70,0 (65,6–75,0) | 69,7 (65,4–74,9) | 68,3 (64,6–73,2) | 69,0 (65,0–75,6) |
| MoFlow Teacher D1 (Seeds 42, 43) | 70,7 (67,1–75,7) | 71,0 (67,3–75,7) | 71,1 (67,0–75,9) | 71,1 (66,8–76,2) | 72,4 (68,4–76,8) | 73,1 (68,6–77,8) | 71,8 (67,4–77,0) | 70,0 (66,2–75,2) | 70,7 (67,1–75,5) |
| SPDiff | 65,0 (62,3–69,2) | 65,7 (63,2–69,6) | 66,4 (63,8–70,2) | 67,8 (65,4–71,3) | 69,7 (67,7–72,5) | 70,9 (69,0–73,3) | 71,2 (69,5–73,8) | 72,5 (70,8–75,1) | 75,3 (72,8–78,0) |
| Social-GRU | 67,9 (64,4–73,8) | 70,0 (67,4–74,4) | 71,3 (68,8–75,6) | 73,7 (71,6–77,0) | 73,8 (71,7–77,0) | 74,7 (72,3–78,0) | 72,9 (70,0–76,0) | 70,1 (64,9–74,0) | 67,8 (62,5–72,2) |
| Agenten-Policy 6 m (Seeds 42–46) | 74,8 (70,9–81,1) | 77,4 (74,2–82,6) | 79,5 (76,4–84,1) | 82,2 (80,1–85,3) | 84,7 (83,4–86,8) | 86,1 (84,8–87,7) | 86,7 (85,7–87,9) | 85,9 (83,6–87,7) | 84,6 (82,3–86,1) |

### kleinster Abstand, Median [m]

| Quelle | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|
| echte Bahnen | 0,43 (0,41–0,45) | 0,43 (0,41–0,46) | 0,45 (0,43–0,47) | 0,46 (0,44–0,49) | 0,47 (0,45–0,51) | 0,50 (0,47–0,53) | 0,53 (0,50–0,57) | 0,57 (0,54–0,63) | 0,66 (0,62–0,72) |
| konstante Geschwindigkeit | 0,17 (0,14–0,21) | 0,19 (0,16–0,23) | 0,21 (0,17–0,26) | 0,24 (0,20–0,30) | 0,28 (0,23–0,34) | 0,32 (0,28–0,40) | 0,38 (0,33–0,46) | 0,46 (0,41–0,54) | 0,58 (0,53–0,68) |
| MoFlow Student (aus D1) | 0,38 (0,35–0,41) | 0,39 (0,36–0,42) | 0,40 (0,37–0,43) | 0,42 (0,40–0,45) | 0,44 (0,42–0,48) | 0,47 (0,45–0,51) | 0,50 (0,48–0,54) | 0,56 (0,53–0,60) | 0,65 (0,61–0,71) |
| MoFlow Teacher D1 (Seeds 42, 43) | 0,34 (0,32–0,37) | 0,35 (0,33–0,38) | 0,37 (0,35–0,40) | 0,39 (0,37–0,42) | 0,42 (0,40–0,45) | 0,45 (0,43–0,48) | 0,48 (0,46–0,52) | 0,54 (0,51–0,58) | 0,63 (0,60–0,69) |
| SPDiff | 0,26 (0,22–0,30) | 0,28 (0,24–0,32) | 0,30 (0,26–0,34) | 0,33 (0,29–0,37) | 0,36 (0,32–0,41) | 0,40 (0,36–0,45) | 0,45 (0,41–0,50) | 0,51 (0,47–0,58) | 0,63 (0,57–0,71) |
| Social-GRU | 0,37 (0,34–0,39) | 0,37 (0,34–0,40) | 0,38 (0,35–0,41) | 0,39 (0,36–0,41) | 0,40 (0,36–0,43) | 0,41 (0,38–0,45) | 0,44 (0,41–0,48) | 0,47 (0,44–0,53) | 0,55 (0,49–0,62) |
| Agenten-Policy 6 m (Seeds 42–46) | 0,41 (0,40–0,44) | 0,43 (0,41–0,45) | 0,44 (0,43–0,46) | 0,45 (0,44–0,47) | 0,46 (0,45–0,49) | 0,48 (0,46–0,51) | 0,50 (0,48–0,54) | 0,54 (0,51–0,58) | 0,60 (0,56–0,66) |

### hinter der Wand [%]

| Quelle | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|
| echte Bahnen | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) |
| konstante Geschwindigkeit | 22,05 (19,91–24,23) | 22,29 (20,10–24,58) | 22,06 (19,91–24,35) | 21,88 (19,69–24,26) | 21,54 (19,11–24,06) | 21,52 (18,93–24,13) | 21,78 (19,32–24,41) | 22,10 (19,69–24,68) | 22,15 (19,85–24,70) |
| MoFlow Student (aus D1) | 0,99 (0,59–1,52) | 1,12 (0,74–1,61) | 1,14 (0,71–1,69) | 1,23 (0,71–1,89) | 1,30 (0,76–2,05) | 1,71 (1,14–2,47) | 2,15 (1,41–3,20) | 2,54 (1,82–3,58) | 4,14 (3,01–5,68) |
| MoFlow Teacher D1 (Seeds 42, 43) | 1,45 (1,01–2,03) | 1,57 (1,12–2,16) | 1,62 (1,17–2,18) | 1,73 (1,30–2,29) | 1,81 (1,30–2,48) | 2,17 (1,58–2,86) | 2,72 (2,02–3,58) | 3,24 (2,43–4,29) | 4,57 (3,43–5,98) |
| SPDiff | 2,28 (2,00–2,66) | 2,42 (2,14–2,79) | 2,51 (2,20–2,93) | 2,74 (2,34–3,32) | 3,02 (2,52–3,77) | 3,46 (2,87–4,32) | 4,12 (3,32–5,25) | 5,27 (4,21–6,82) | 8,10 (6,44–10,39) |
| Social-GRU | 0,77 (0,37–1,31) | 0,81 (0,43–1,28) | 0,91 (0,46–1,44) | 0,83 (0,44–1,27) | 0,94 (0,51–1,41) | 0,95 (0,52–1,46) | 0,94 (0,53–1,45) | 1,03 (0,63–1,53) | 0,98 (0,61–1,44) |
| Agenten-Policy 6 m (Seeds 42–46) | 0,11 (0,02–0,21) | 0,10 (0,03–0,17) | 0,12 (0,05–0,21) | 0,11 (0,05–0,19) | 0,11 (0,05–0,18) | 0,10 (0,04–0,18) | 0,12 (0,06–0,19) | 0,10 (0,04–0,19) | 0,12 (0,07–0,17) |

### steht am Ende [%]

| Quelle | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|
| echte Bahnen | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) |
| konstante Geschwindigkeit | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) |
| MoFlow Student (aus D1) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) |
| MoFlow Teacher D1 (Seeds 42, 43) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,01) |
| SPDiff | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) |
| Social-GRU | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) |
| Agenten-Policy 6 m (Seeds 42–46) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) |

### Tempo relativ zum beobachteten, Median

| Quelle | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|
| echte Bahnen | 1,01 (0,97–1,08) | 1,02 (0,97–1,08) | 1,01 (0,97–1,08) | 1,01 (0,97–1,08) | 1,01 (0,97–1,08) | 1,01 (0,97–1,08) | 1,01 (0,97–1,08) | 1,01 (0,97–1,08) | 1,01 (0,97–1,08) |
| konstante Geschwindigkeit | 1,01 (0,99–1,02) | 1,01 (0,99–1,02) | 1,01 (0,99–1,02) | 1,01 (0,99–1,02) | 1,01 (0,99–1,02) | 1,01 (0,99–1,02) | 1,01 (0,99–1,02) | 1,01 (0,99–1,02) | 1,01 (0,99–1,02) |
| MoFlow Student (aus D1) | 0,99 (0,95–1,04) | 0,99 (0,95–1,04) | 0,99 (0,95–1,04) | 0,99 (0,95–1,04) | 1,00 (0,96–1,05) | 1,00 (0,97–1,05) | 1,01 (0,97–1,06) | 1,01 (0,98–1,06) | 1,02 (0,98–1,07) |
| MoFlow Teacher D1 (Seeds 42, 43) | 1,00 (0,96–1,05) | 1,00 (0,96–1,06) | 1,00 (0,96–1,06) | 1,00 (0,96–1,05) | 1,00 (0,97–1,06) | 1,01 (0,97–1,06) | 1,01 (0,98–1,06) | 1,01 (0,98–1,06) | 1,01 (0,98–1,06) |
| SPDiff | 1,02 (0,99–1,08) | 1,03 (0,99–1,09) | 1,04 (1,00–1,09) | 1,05 (1,01–1,10) | 1,06 (1,02–1,12) | 1,08 (1,03–1,14) | 1,09 (1,04–1,17) | 1,12 (1,06–1,20) | 1,17 (1,08–1,27) |
| Social-GRU | 0,98 (0,95–1,04) | 1,01 (0,97–1,07) | 1,03 (0,99–1,10) | 1,06 (1,01–1,14) | 1,09 (1,03–1,18) | 1,13 (1,05–1,22) | 1,15 (1,07–1,27) | 1,19 (1,08–1,32) | 1,22 (1,09–1,36) |
| Agenten-Policy 6 m (Seeds 42–46) | 0,98 (0,94–1,05) | 1,00 (0,96–1,07) | 1,02 (0,97–1,10) | 1,04 (0,99–1,13) | 1,07 (1,01–1,16) | 1,10 (1,03–1,20) | 1,13 (1,05–1,25) | 1,16 (1,07–1,30) | 1,21 (1,09–1,36) |

## Abweichung von der Vorhersage in der vollen Szene

### Abweichung von der vollen Szene, Mittel über 12 Schritte [cm]

Abstand zwischen der Bahn einer Person in der ausgedünnten und in der vollen Szene (gleiche Zukunft, gleiches Rauschen). Null hieße: Das Modell beachtet die Entfernten nicht.

| Quelle | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|
| konstante Geschwindigkeit | – | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) |
| MoFlow Student (aus D1) | – | 6,0 (5,5–6,5) | 9,0 (8,0–10,0) | 11,5 (10,3–12,8) | 14,2 (13,1–15,6) | 17,6 (16,3–19,3) | 20,7 (19,3–22,4) | 24,7 (22,9–26,7) | 30,5 (29,0–32,2) |
| MoFlow Teacher D1 (Seeds 42, 43) | – | 7,2 (6,6–7,9) | 10,8 (9,7–11,9) | 13,5 (12,4–14,9) | 16,7 (15,5–18,1) | 20,5 (19,2–22,3) | 24,1 (22,7–25,8) | 28,5 (26,8–30,4) | 35,2 (34,1–36,6) |
| SPDiff | – | 5,9 (5,6–6,3) | 9,5 (8,9–10,1) | 12,6 (12,0–13,3) | 15,7 (15,1–16,4) | 19,6 (18,5–20,9) | 24,3 (23,0–25,6) | 30,5 (28,7–32,0) | 39,7 (36,2–42,3) |
| Social-GRU | – | 5,7 (4,9–6,3) | 11,2 (9,5–12,3) | 16,7 (14,0–18,5) | 22,6 (18,9–25,2) | 29,1 (24,1–32,8) | 35,5 (29,1–40,2) | 42,5 (34,5–48,3) | 49,0 (39,1–56,6) |
| Agenten-Policy 6 m (Seeds 42–46) | – | 6,5 (5,7–7,0) | 12,0 (10,5–13,0) | 17,5 (15,2–19,1) | 23,0 (20,0–25,2) | 29,2 (25,2–32,3) | 35,6 (30,3–39,4) | 42,8 (36,1–47,7) | 50,3 (41,7–56,8) |

### Abweichung von der vollen Szene nach 4,8 s [cm]

| Quelle | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|
| konstante Geschwindigkeit | – | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) |
| MoFlow Student (aus D1) | – | 12,3 (11,2–13,4) | 18,3 (16,2–20,4) | 23,4 (20,9–26,0) | 28,9 (26,5–31,6) | 35,9 (33,1–39,3) | 42,4 (39,6–45,6) | 50,4 (47,1–54,3) | 62,5 (59,6–65,9) |
| MoFlow Teacher D1 (Seeds 42, 43) | – | 14,2 (12,9–15,7) | 21,4 (19,3–23,7) | 26,9 (24,6–29,7) | 32,9 (30,7–35,6) | 40,6 (37,9–44,1) | 47,8 (45,0–51,2) | 56,6 (53,4–60,5) | 70,3 (68,0–73,2) |
| SPDiff | – | 12,3 (11,6–13,1) | 19,6 (18,4–21,0) | 26,2 (24,9–27,7) | 32,8 (31,5–34,3) | 41,4 (38,7–44,2) | 51,5 (48,4–54,2) | 65,1 (60,7–68,6) | 84,8 (76,5–91,2) |
| Social-GRU | – | 12,9 (10,7–14,3) | 25,0 (20,5–28,1) | 37,2 (30,2–41,9) | 50,1 (40,3–57,2) | 63,6 (50,3–73,2) | 76,2 (59,3–88,3) | 88,9 (68,8–103,6) | 99,9 (75,7–118,8) |
| Agenten-Policy 6 m (Seeds 42–46) | – | 14,7 (13,0–15,8) | 26,7 (23,3–29,0) | 38,8 (33,8–42,3) | 50,9 (43,9–56,0) | 64,3 (54,8–71,3) | 77,5 (65,8–86,4) | 92,4 (77,3–103,7) | 107,3 (88,0–122,3) |

Zum Maßstab: Streuung der 20 Zukünfte einer Person untereinander in der vollen Szene (Mittel über 12 Schritte), also wie stark das Modell schon ohne Eingriff schwankt.

| Quelle | Streuung [cm] |
|---|---|
| MoFlow Student (aus D1) | 3,8 (3,5–4,1) |
| MoFlow Teacher D1 (Seeds 42, 43) | 16,3 (15,5–17,2) |
| SPDiff | 25,3 (23,9–26,8) |

### Abweichung nach 4,8 s nach Abstand zur nächsten entfernten Person [cm]

Nur die Stufen 10 % und 20 % (wenige Entfernte, der Abstand ist dort aussagekräftig). Abstand am Anker.

| Quelle | 0–1 m | 1–2 m | 2–4 m | über 4 m |
|---|---|---|---|---|
| gemessene Personen | 4553 | 4666 | 1821 | 376 |
| MoFlow Student (aus D1) | 16,3 (14,4–18,9) | 14,5 (12,8–16,2) | 13,7 (12,4–14,9) | 14,9 (12,5–17,3) |
| MoFlow Teacher D1 (Seeds 42, 43) | 18,8 (16,6–21,5) | 17,1 (15,2–19,2) | 16,0 (14,4–17,7) | 17,2 (14,5–19,6) |
| SPDiff | 19,5 (18,1–21,2) | 14,7 (13,5–16,0) | 10,5 (9,9–11,1) | 8,2 (7,1–9,4) |
| Social-GRU | 26,2 (23,0–28,1) | 15,7 (13,4–17,4) | 9,1 (7,4–10,8) | 7,6 (5,8–9,5) |
| Agenten-Policy 6 m (Seeds 42–46) | 28,6 (26,8–29,8) | 17,4 (15,8–18,5) | 9,9 (8,3–11,3) | 7,3 (5,5–8,8) |

## Echte Zukunft (mit Vorbehalt)

Die echte Zukunft der Verbleibenden entstand, als die Entfernten noch da waren. Ein Modell, das richtig in eine frei gewordene Lücke läuft, wird hier schlechter. Der Fehler misst darum vor allem, wie stark das Modell von den Nachbarn abhängt.

### ADE gegen die echte Zukunft [m] (mit Vorbehalt)

| Quelle | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|
| konstante Geschwindigkeit | 0,611 (0,587–0,634) | 0,614 (0,589–0,637) | 0,611 (0,585–0,636) | 0,610 (0,585–0,636) | 0,607 (0,582–0,632) | 0,607 (0,582–0,632) | 0,611 (0,584–0,637) | 0,610 (0,583–0,635) | 0,608 (0,582–0,633) |
| MoFlow Student (aus D1) | 0,367 (0,349–0,388) | 0,372 (0,352–0,395) | 0,376 (0,355–0,401) | 0,380 (0,359–0,405) | 0,386 (0,366–0,408) | 0,394 (0,375–0,416) | 0,407 (0,386–0,432) | 0,423 (0,403–0,446) | 0,445 (0,426–0,466) |
| MoFlow Teacher D1 (Seeds 42, 43) | 0,395 (0,377–0,416) | 0,401 (0,380–0,423) | 0,408 (0,385–0,433) | 0,412 (0,390–0,438) | 0,421 (0,399–0,444) | 0,431 (0,410–0,455) | 0,445 (0,423–0,470) | 0,461 (0,440–0,484) | 0,489 (0,470–0,509) |
| SPDiff | 0,368 (0,347–0,389) | 0,374 (0,354–0,397) | 0,382 (0,360–0,404) | 0,389 (0,370–0,409) | 0,399 (0,381–0,417) | 0,413 (0,393–0,435) | 0,437 (0,417–0,458) | 0,473 (0,450–0,494) | 0,531 (0,496–0,561) |
| Social-GRU | 0,300 (0,282–0,319) | 0,309 (0,292–0,326) | 0,329 (0,313–0,342) | 0,354 (0,341–0,366) | 0,389 (0,369–0,405) | 0,432 (0,402–0,454) | 0,480 (0,436–0,512) | 0,534 (0,473–0,576) | 0,585 (0,506–0,642) |
| Agenten-Policy 6 m (Seeds 42–46) | 0,312 (0,293–0,336) | 0,321 (0,303–0,343) | 0,336 (0,319–0,354) | 0,354 (0,340–0,368) | 0,380 (0,366–0,390) | 0,417 (0,395–0,432) | 0,459 (0,424–0,484) | 0,511 (0,458–0,547) | 0,563 (0,491–0,616) |

### ADE minus ADE derselben Personen in der vollen Szene [cm]

Gepaart: dieselbe Person, ausgedünnte minus volle Szene.

| Quelle | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|
| konstante Geschwindigkeit | – | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) | 0,0 (0,0–0,0) |
| MoFlow Student (aus D1) | – | 0,5 (0,3–0,7) | 0,9 (0,4–1,3) | 1,3 (0,8–1,9) | 1,7 (1,4–2,1) | 2,6 (2,2–3,0) | 4,1 (3,1–5,0) | 5,6 (4,5–6,7) | 8,0 (6,5–9,5) |
| MoFlow Teacher D1 (Seeds 42, 43) | – | 0,6 (0,4–0,8) | 1,2 (0,8–1,6) | 1,8 (1,3–2,2) | 2,2 (1,8–2,6) | 3,4 (2,9–4,1) | 5,0 (4,3–5,6) | 6,6 (5,9–7,2) | 9,5 (8,4–10,4) |
| SPDiff | – | 0,6 (0,5–0,8) | 1,3 (1,0–1,7) | 2,2 (1,6–2,7) | 3,1 (2,3–3,9) | 4,7 (3,3–6,0) | 7,0 (5,1–8,7) | 10,7 (8,0–12,9) | 16,7 (12,2–20,4) |
| Social-GRU | – | 0,9 (0,5–1,2) | 2,8 (1,8–3,6) | 5,5 (3,6–6,9) | 8,8 (5,9–11,0) | 13,1 (8,9–16,4) | 18,1 (12,2–22,6) | 23,4 (15,8–29,0) | 28,8 (19,3–35,8) |
| Agenten-Policy 6 m (Seeds 42–46) | – | 0,8 (0,4–1,1) | 2,2 (1,2–3,0) | 4,2 (2,5–5,4) | 6,6 (3,9–8,6) | 10,4 (6,4–13,3) | 14,7 (9,1–18,7) | 19,9 (12,7–25,0) | 25,5 (16,3–32,1) |

### FDE gegen die echte Zukunft [m] (mit Vorbehalt)

| Quelle | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|
| konstante Geschwindigkeit | 1,246 (1,188–1,308) | 1,252 (1,193–1,313) | 1,247 (1,185–1,313) | 1,246 (1,185–1,311) | 1,242 (1,183–1,307) | 1,243 (1,184–1,308) | 1,246 (1,185–1,311) | 1,245 (1,185–1,306) | 1,241 (1,177–1,304) |
| MoFlow Student (aus D1) | 0,712 (0,674–0,753) | 0,721 (0,683–0,767) | 0,727 (0,684–0,776) | 0,733 (0,690–0,782) | 0,747 (0,709–0,791) | 0,766 (0,730–0,808) | 0,792 (0,755–0,837) | 0,826 (0,789–0,868) | 0,871 (0,833–0,913) |
| MoFlow Teacher D1 (Seeds 42, 43) | 0,761 (0,719–0,802) | 0,772 (0,729–0,816) | 0,783 (0,732–0,832) | 0,790 (0,742–0,838) | 0,808 (0,764–0,851) | 0,829 (0,788–0,875) | 0,858 (0,817–0,901) | 0,894 (0,853–0,937) | 0,947 (0,908–0,987) |
| SPDiff | 0,691 (0,651–0,735) | 0,707 (0,668–0,751) | 0,725 (0,684–0,767) | 0,745 (0,707–0,783) | 0,770 (0,736–0,804) | 0,803 (0,764–0,845) | 0,862 (0,819–0,903) | 0,944 (0,887–0,992) | 1,078 (0,986–1,154) |
| Social-GRU | 0,558 (0,520–0,597) | 0,584 (0,553–0,615) | 0,635 (0,607–0,661) | 0,701 (0,668–0,728) | 0,788 (0,729–0,832) | 0,886 (0,797–0,948) | 0,991 (0,863–1,079) | 1,097 (0,931–1,212) | 1,184 (0,986–1,329) |
| Agenten-Policy 6 m (Seeds 42–46) | 0,623 (0,581–0,679) | 0,638 (0,599–0,688) | 0,669 (0,631–0,712) | 0,704 (0,673–0,739) | 0,764 (0,727–0,793) | 0,845 (0,787–0,887) | 0,933 (0,838–1,001) | 1,040 (0,906–1,135) | 1,144 (0,971–1,270) |

## Beide Aufnahmen getrennt

Ohne Bereich. Zeigt, ob das Bild an einer Aufnahme hängt.

### Kontakt [%]

| Aufnahme | Quelle | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|---|
| bot-300-065-065 | echte Bahnen | 0,9 | 0,9 | 1,0 | 0,9 | 0,8 | 0,2 | 0,2 | 0,2 | 0,0 |
| bot-300-065-065 | konstante Geschwindigkeit | 44,3 | 41,6 | 38,7 | 33,9 | 30,5 | 26,6 | 21,7 | 17,9 | 10,8 |
| bot-300-065-065 | MoFlow Student (aus D1) | 36,7 | 34,8 | 33,3 | 31,6 | 24,7 | 23,9 | 18,8 | 14,1 | 10,3 |
| bot-300-065-065 | MoFlow Teacher D1 (Seeds 42, 43) | 37,3 | 35,7 | 34,0 | 32,1 | 28,2 | 23,7 | 19,6 | 15,3 | 8,3 |
| bot-300-065-065 | SPDiff | 48,5 | 45,3 | 41,7 | 38,1 | 32,2 | 27,0 | 22,4 | 16,4 | 9,7 |
| bot-300-065-065 | Social-GRU | 42,9 | 41,7 | 38,9 | 34,9 | 34,1 | 30,4 | 24,9 | 19,0 | 11,0 |
| bot-300-065-065 | Agenten-Policy 6 m (Seeds 42–46) | 23,8 | 21,9 | 20,2 | 18,8 | 19,2 | 18,4 | 15,7 | 11,6 | 7,5 |
| bot-360-120-120 | echte Bahnen | 4,4 | 3,9 | 3,4 | 2,8 | 2,6 | 2,1 | 1,9 | 1,4 | 1,1 |
| bot-360-120-120 | konstante Geschwindigkeit | 69,5 | 66,7 | 63,1 | 59,0 | 54,5 | 48,7 | 42,7 | 35,3 | 25,4 |
| bot-360-120-120 | MoFlow Student (aus D1) | 33,3 | 31,5 | 29,8 | 27,6 | 25,6 | 22,7 | 20,3 | 17,4 | 13,1 |
| bot-360-120-120 | MoFlow Teacher D1 (Seeds 42, 43) | 39,1 | 36,9 | 34,5 | 31,9 | 28,9 | 25,7 | 22,6 | 19,4 | 13,9 |
| bot-360-120-120 | SPDiff | 53,1 | 50,2 | 46,8 | 43,4 | 38,6 | 34,4 | 29,9 | 25,8 | 19,2 |
| bot-360-120-120 | Social-GRU | 31,5 | 32,0 | 32,4 | 31,8 | 31,8 | 30,3 | 28,8 | 28,1 | 22,7 |
| bot-360-120-120 | Agenten-Policy 6 m (Seeds 42–46) | 15,4 | 14,9 | 14,7 | 14,6 | 14,0 | 13,3 | 12,6 | 13,2 | 11,8 |

### Abweichung von der vollen Szene, Mittel über 12 Schritte [cm]

| Aufnahme | Quelle | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|---|
| bot-300-065-065 | konstante Geschwindigkeit | – | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 |
| bot-300-065-065 | MoFlow Student (aus D1) | – | 7,8 | 11,1 | 14,8 | 17,6 | 21,3 | 24,9 | 28,2 | 35,7 |
| bot-300-065-065 | MoFlow Teacher D1 (Seeds 42, 43) | – | 9,4 | 13,2 | 17,0 | 20,1 | 23,9 | 27,6 | 31,3 | 38,1 |
| bot-300-065-065 | SPDiff | – | 6,3 | 10,1 | 13,8 | 15,9 | 19,3 | 22,7 | 26,3 | 31,8 |
| bot-300-065-065 | Social-GRU | – | 3,1 | 5,9 | 8,4 | 10,5 | 13,0 | 15,4 | 17,4 | 19,4 |
| bot-300-065-065 | Agenten-Policy 6 m (Seeds 42–46) | – | 4,3 | 7,9 | 11,1 | 13,9 | 16,8 | 19,6 | 21,5 | 23,9 |
| bot-360-120-120 | konstante Geschwindigkeit | – | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 |
| bot-360-120-120 | MoFlow Student (aus D1) | – | 5,6 | 8,5 | 10,7 | 13,4 | 16,8 | 19,7 | 23,9 | 29,2 |
| bot-360-120-120 | MoFlow Teacher D1 (Seeds 42, 43) | – | 6,6 | 10,2 | 12,7 | 15,8 | 19,7 | 23,3 | 27,8 | 34,5 |
| bot-360-120-120 | SPDiff | – | 5,8 | 9,3 | 12,3 | 15,7 | 19,7 | 24,7 | 31,4 | 41,6 |
| bot-360-120-120 | Social-GRU | – | 6,4 | 12,4 | 18,7 | 25,5 | 33,0 | 40,4 | 48,4 | 55,9 |
| bot-360-120-120 | Agenten-Policy 6 m (Seeds 42–46) | – | 7,0 | 13,0 | 19,1 | 25,2 | 32,2 | 39,4 | 47,8 | 56,4 |

### ADE gegen die echte Zukunft [m] (mit Vorbehalt)

| Aufnahme | Quelle | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|---|
| bot-300-065-065 | konstante Geschwindigkeit | 0,598 | 0,602 | 0,604 | 0,604 | 0,604 | 0,611 | 0,606 | 0,600 | 0,597 |
| bot-300-065-065 | MoFlow Student (aus D1) | 0,373 | 0,380 | 0,385 | 0,392 | 0,393 | 0,402 | 0,421 | 0,428 | 0,462 |
| bot-300-065-065 | MoFlow Teacher D1 (Seeds 42, 43) | 0,395 | 0,404 | 0,410 | 0,417 | 0,417 | 0,425 | 0,445 | 0,452 | 0,479 |
| bot-300-065-065 | SPDiff | 0,403 | 0,405 | 0,408 | 0,414 | 0,413 | 0,418 | 0,431 | 0,438 | 0,465 |
| bot-300-065-065 | Social-GRU | 0,336 | 0,339 | 0,342 | 0,345 | 0,350 | 0,356 | 0,371 | 0,373 | 0,382 |
| bot-300-065-065 | Agenten-Policy 6 m (Seeds 42–46) | 0,354 | 0,358 | 0,357 | 0,358 | 0,358 | 0,356 | 0,368 | 0,365 | 0,372 |
| bot-360-120-120 | konstante Geschwindigkeit | 0,614 | 0,616 | 0,613 | 0,612 | 0,608 | 0,606 | 0,612 | 0,613 | 0,611 |
| bot-360-120-120 | MoFlow Student (aus D1) | 0,365 | 0,370 | 0,374 | 0,377 | 0,384 | 0,393 | 0,404 | 0,422 | 0,441 |
| bot-360-120-120 | MoFlow Teacher D1 (Seeds 42, 43) | 0,395 | 0,401 | 0,407 | 0,411 | 0,421 | 0,432 | 0,445 | 0,464 | 0,491 |
| bot-360-120-120 | SPDiff | 0,359 | 0,367 | 0,376 | 0,383 | 0,395 | 0,412 | 0,439 | 0,481 | 0,547 |
| bot-360-120-120 | Social-GRU | 0,291 | 0,302 | 0,326 | 0,356 | 0,399 | 0,450 | 0,507 | 0,572 | 0,632 |
| bot-360-120-120 | Agenten-Policy 6 m (Seeds 42–46) | 0,302 | 0,311 | 0,331 | 0,352 | 0,385 | 0,431 | 0,481 | 0,545 | 0,607 |

## Einzelne Seeds

### Kontakt [%]

| Modell | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|
| teacher_d1_s42 | 38,8 | 36,8 | 34,9 | 32,7 | 29,0 | 25,3 | 22,1 | 18,4 | 13,0 |
| teacher_d1_s43 | 38,8 | 36,4 | 33,9 | 31,2 | 28,6 | 25,3 | 21,9 | 18,7 | 12,7 |
| agent_s42 | 18,1 | 16,9 | 17,4 | 17,2 | 16,4 | 16,2 | 15,3 | 15,6 | 12,9 |
| agent_s43 | 14,2 | 14,1 | 12,5 | 11,9 | 11,5 | 10,0 | 9,2 | 8,3 | 7,9 |
| agent_s44 | 20,6 | 20,3 | 19,8 | 18,7 | 19,4 | 19,6 | 18,4 | 17,7 | 14,1 |
| agent_s45 | 14,4 | 12,8 | 11,8 | 11,5 | 11,0 | 9,8 | 8,9 | 8,8 | 7,4 |
| agent_s46 | 17,6 | 17,3 | 17,6 | 17,9 | 16,9 | 15,9 | 14,1 | 13,9 | 12,6 |

### Gegenbegegnungen mit Kontakt [%]

| Modell | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|
| teacher_d1_s42 | 15,6 | 15,7 | 16,0 | 16,5 | 16,2 | 15,8 | 16,0 | 16,7 | 15,9 |
| teacher_d1_s43 | 13,8 | 14,0 | 14,1 | 14,4 | 15,0 | 15,3 | 15,9 | 16,8 | 15,2 |
| agent_s42 | 6,8 | 6,5 | 7,6 | 8,6 | 8,6 | 10,6 | 12,2 | 15,9 | 18,4 |
| agent_s43 | 4,3 | 4,8 | 4,3 | 5,0 | 6,1 | 6,5 | 7,8 | 8,4 | 11,1 |
| agent_s44 | 7,6 | 8,3 | 8,9 | 9,5 | 11,3 | 13,6 | 14,9 | 17,6 | 18,4 |
| agent_s45 | 4,3 | 4,2 | 4,4 | 4,7 | 5,6 | 6,2 | 6,8 | 8,6 | 9,8 |
| agent_s46 | 6,5 | 7,0 | 8,2 | 9,4 | 10,4 | 11,4 | 11,9 | 13,7 | 17,7 |

### Abweichung von der vollen Szene, Mittel über 12 Schritte [cm]

| Modell | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|
| teacher_d1_s42 | – | 7,0 | 10,7 | 13,5 | 16,5 | 20,6 | 24,1 | 28,4 | 34,8 |
| teacher_d1_s43 | – | 7,3 | 10,9 | 13,6 | 16,8 | 20,4 | 24,1 | 28,6 | 35,6 |
| agent_s42 | – | 6,3 | 11,6 | 17,0 | 22,2 | 28,6 | 35,0 | 42,6 | 51,0 |
| agent_s43 | – | 6,3 | 11,6 | 16,8 | 21,7 | 27,2 | 32,5 | 38,8 | 45,4 |
| agent_s44 | – | 6,7 | 12,9 | 18,7 | 25,0 | 31,8 | 39,2 | 47,3 | 55,1 |
| agent_s45 | – | 6,4 | 11,5 | 16,7 | 21,9 | 27,6 | 33,6 | 40,0 | 46,5 |
| agent_s46 | – | 6,7 | 12,4 | 18,3 | 24,2 | 30,9 | 37,7 | 45,2 | 53,2 |

### ADE gegen die echte Zukunft [m] (mit Vorbehalt)

| Modell | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % | 80 % |
|---|---|---|---|---|---|---|---|---|---|
| teacher_d1_s42 | 0,394 | 0,400 | 0,406 | 0,411 | 0,418 | 0,429 | 0,442 | 0,459 | 0,486 |
| teacher_d1_s43 | 0,397 | 0,402 | 0,409 | 0,414 | 0,423 | 0,433 | 0,447 | 0,463 | 0,492 |
| agent_s42 | 0,313 | 0,321 | 0,335 | 0,350 | 0,375 | 0,410 | 0,452 | 0,506 | 0,566 |
| agent_s43 | 0,309 | 0,318 | 0,334 | 0,349 | 0,371 | 0,402 | 0,437 | 0,479 | 0,522 |
| agent_s44 | 0,317 | 0,327 | 0,345 | 0,366 | 0,399 | 0,443 | 0,497 | 0,556 | 0,612 |
| agent_s45 | 0,309 | 0,318 | 0,331 | 0,346 | 0,368 | 0,400 | 0,438 | 0,484 | 0,526 |
| agent_s46 | 0,312 | 0,319 | 0,336 | 0,356 | 0,385 | 0,427 | 0,473 | 0,530 | 0,588 |

## Rechenzeit

Summe über alle Szenen dieses Berichts, ein Rechenfaden je Prozess; mehrere Prozesse liefen gleichzeitig, die Zeiten sind also nur ein grober Anhalt.

| Modell | Minuten |
|---|---|
| cvm | 0,0 |
| student | 5,6 |
| teacher_d1_s42 | 66,5 |
| teacher_d1_s43 | 66,3 |
| gru | 0,6 |
| agent_s42 | 1,6 |
| agent_s43 | 1,5 |
| agent_s44 | 1,5 |
| agent_s45 | 1,5 |
| agent_s46 | 1,5 |
| spdiff | 320,9 |

## Herkunft

- Gruppe `schnell`: Lauf `2c6be97fc2442fbe`, Stufen [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], Ziehungen [1, 2, 2, 2, 3, 3, 4, 5, 8], Zufall der Ziehungen 20261115.
  - student: `outputs/moflow_objectives/student_d1_20261115/student_D1/student_D1_IMLE_gen_set_M_8_load_enc_GT_0.00_Chamfer_1.00_REG_M_bi2009_min_max_LR0.0001_WD0.01_BS2_EP50/models/checkpoint_last.pt` (SHA-256 f439f7e03256…)
  - teacher_d1_s42: `outputs/moflow_objectives/bi2009_d1_20261113/teacher_D1/D1_FM_S10_log_m1.6465_s1.5_dire_drop_None_m0.5_k20.0_IS_NN_S_REG_M_bi2009_min_max_LR0.0001_WD0.01_CLS_1.0_BS2_EP50/models/checkpoint_last.pt` (SHA-256 6b116b4a00c4…)
  - teacher_d1_s43: `outputs/moflow_objectives/bi2009_v0d1_seed43_20261113/teacher_D1/D1_FM_S10_log_m1.6465_s1.5_dire_drop_None_m0.5_k20.0_IS_NN_S_REG_M_bi2009_min_max_LR0.0001_WD0.01_CLS_1.0_BS2_EP50/models/checkpoint_last.pt` (SHA-256 a9293eec8a7f…)
  - gru: `downloads/simple_social_step/full_pairgate_seed42/checkpoint_best.pt` (SHA-256 ab850978086b…)
  - agent_s42: `outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed42/checkpoints/last.pt` (SHA-256 6430bfd98272…)
  - agent_s43: `outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed43/checkpoints/last.pt` (SHA-256 01730efcd760…)
  - agent_s44: `outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed44/checkpoints/last.pt` (SHA-256 dca4b801a9d2…)
  - agent_s45: `outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed45/checkpoints/last.pt` (SHA-256 f320f1646de0…)
  - agent_s46: `outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed46/checkpoints/last.pt` (SHA-256 ac86815444ab…)
- Gruppe `spdiff`: Lauf `920d2cdbc4dde97a`, Stufen [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], Ziehungen [1, 2, 2, 2, 3, 3, 4, 5, 8], Zufall der Ziehungen 20261115.
  - spdiff: `outputs/spdiff_baseline/full_seed42_server_20261027/checkpoint_best.pt` (SHA-256 13b4a3ddf599…)
- Daten: val SHA-256 702dbebd189a…, train f5284dd50009…
