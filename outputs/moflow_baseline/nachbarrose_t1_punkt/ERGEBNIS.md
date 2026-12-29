# Nachbaranalyse der Baselines, Validierungsdaten

609 Zielpersonen, 22089 Paare, 17 Zeitblöcke. Punktverschiebung um 10 cm, erster vorhergesagter Schritt. In Klammern der 95-%-Bereich. Regeln und Lesart: `docs/Auftrag_Baselines_Nachbaranalyse_2026-12-26.md`.

## 1. Wie stark reagiert die Vorhersage?

Mittlere Reaktion des nächsten Orts in mm, wenn ein Nachbar 10 cm woanders steht. Bei „alle bis 2 m“ und „alle ab 2 m“ über diese Nachbarn addiert.

| Modell | einflussreichster Nachbar | alle bis 2 m | alle ab 2 m | größter Einflussanteil, Median [%] |
|---|---|---|---|---|
| Solo-MoFlow | 0 | 0 | 0 | – |
| MoFlow-Original, Teacher | 1,80 (1,54–2,10) | 4,19 (3,88–4,59) | 12,11 (11,08–13,22) | 10,3 |
| unser MoFlow, Teacher | 4,37 (4,04–4,70) | 14,19 (13,42–14,81) | 23,53 (21,62–25,35) | 11,0 |
| MoFlow-Original, Student | 1,36 (1,20–1,54) | 3,50 (3,29–3,69) | 9,97 (9,05–10,78) | 9,4 |
| unser MoFlow, Student | 3,94 (3,71–4,18) | 12,45 (11,50–13,32) | 20,05 (18,56–21,39) | 11,5 |
| Ego-MoFlow vor CAT-K | 1,61 (1,43–1,82) | 3,98 (3,68–4,38) | 13,51 (12,23–14,72) | 8,3 |
| nach CAT-K, ohne Vorausschau | 1,78 (1,60–1,99) | 4,62 (4,41–4,84) | 15,41 (14,18–16,53) | 8,1 |
| Ego-MoFlow | 25,68 (22,81–28,42) | 33,26 (25,94–40,73) | 43,99 (36,51–52,54) | 31,7 |
| Social-GRU | 12,96 (12,29–13,60) | 21,89 (19,57–24,08) | 7,90 (7,16–8,66) | 47,5 |
| Agenten-Policy | 11,33 (10,73–11,94) | 19,80 (17,55–21,92) | 2,02 (1,63–2,41) | 51,6 |
| SPDiff | 7,43 (6,94–8,10) | 30,26 (28,78–31,52) | 11,33 (10,92–11,74) | 16,3 |

## 2. Wo sitzt der Einfluss?

Einflussanteil nach der Punktverschiebung in %, dahinter der Quotient zum Nachbaranteil.

| Modell | Sichtfeld | 90°-Sektor | Umkreis 2 m |
|---|---|---|---|
| Nachbaranteil | 69,1 | 61,5 | 25,1 |
| MoFlow-Original, Teacher | 76,7 · 1,11 (1,09–1,12) | 68,3 · 1,11 (1,09–1,13) | 26,4 · 1,05 (1,02–1,09) |
| unser MoFlow, Teacher | 76,4 · 1,10 (1,10–1,12) | 67,0 · 1,09 (1,08–1,10) | 39,3 · 1,57 (1,50–1,63) |
| MoFlow-Original, Student | 77,1 · 1,12 (1,10–1,13) | 68,6 · 1,12 (1,10–1,13) | 27,1 · 1,08 (1,05–1,12) |
| unser MoFlow, Student | 77,6 · 1,12 (1,11–1,14) | 67,6 · 1,10 (1,08–1,12) | 39,3 · 1,57 (1,49–1,64) |
| Ego-MoFlow vor CAT-K | 73,7 · 1,07 (1,06–1,08) | 64,9 · 1,05 (1,04–1,07) | 24,7 · 0,99 (0,95–1,02) |
| nach CAT-K, ohne Vorausschau | 73,3 · 1,06 (1,05–1,07) | 64,5 · 1,05 (1,04–1,06) | 25,4 · 1,01 (0,98–1,04) |
| Ego-MoFlow | 77,4 · 1,12 (1,09–1,14) | 66,3 · 1,08 (1,03–1,12) | 40,8 · 1,63 (1,48–1,77) |
| Social-GRU | 93,6 · 1,35 (1,31–1,41) | 89,1 · 1,45 (1,38–1,53) | 69,0 · 2,75 (2,62–2,86) |
| Agenten-Policy | 92,4 · 1,34 (1,29–1,40) | 83,0 · 1,35 (1,29–1,43) | 85,5 · 3,41 (3,24–3,56) |
| SPDiff | 66,4 · 0,96 (0,93–0,99) | 47,5 · 0,77 (0,74–0,81) | 71,9 · 2,87 (2,73–3,00) |

## 3. Zeigen Gradient und Attention, worauf das Modell reagiert?

Jeweils gleicher einflussreichster Nachbar / mittlere Deckung in %. Zufällige Wahl trifft in 3,3 % der Fälle.

| Modell | Gradient gegen Verschiebung | Attention gegen Verschiebung | gleich verteilt gegen Verschiebung | Gradient gegen Entfernen | Attention gegen Entfernen | abgelesen in |
|---|---|---|---|---|---|---|
| MoFlow-Original, Teacher | 91,5 / 98,2 | 7,1 / 31,2 | – / 70,7 | 27,1 / 72,0 | 7,9 / 30,5 | Encoder |
| MoFlow-Original, Teacher | | 17,6 / 67,1 | | | 20,4 / 62,3 | Decoder, letzter Block |
| MoFlow-Original, Teacher | | 6,9 / 54,9 | | | 8,0 / 54,6 | Rollout über den Encoder |
| unser MoFlow, Teacher | 73,7 / 93,8 | 32,7 / 45,3 | – / 70,6 | 26,3 / 70,1 | 31,7 / 39,2 | Decoder |
| MoFlow-Original, Student | 95,1 / 98,7 | 4,3 / 30,5 | – / 72,1 | 28,1 / 72,3 | 7,7 / 30,8 | Encoder |
| MoFlow-Original, Student | | 9,9 / 65,5 | | | 14,3 / 60,6 | Decoder, letzter Block |
| MoFlow-Original, Student | | 7,9 / 60,5 | | | 9,0 / 61,0 | Rollout über den Encoder |
| unser MoFlow, Student | 73,1 / 93,7 | 29,6 / 45,7 | – / 69,0 | 30,2 / 68,7 | 31,2 / 39,3 | Decoder |
| Ego-MoFlow vor CAT-K | 85,7 / 97,1 | 6,2 / 76,4 | – / 75,2 | 29,1 / 72,9 | 5,4 / 71,3 | Encoder |
| Ego-MoFlow vor CAT-K | | 19,2 / 80,6 | | | 15,6 / 76,4 | Rollout über den Encoder |
| nach CAT-K, ohne Vorausschau | 84,9 / 97,3 | 5,6 / 77,0 | – / 75,6 | 28,2 / 73,5 | 5,1 / 71,7 | Encoder |
| nach CAT-K, ohne Vorausschau | | 14,9 / 81,1 | | | 15,4 / 76,7 | Rollout über den Encoder |
| Ego-MoFlow | 14,0 / 55,0 | 3,1 / 47,9 | – / 48,5 | 20,9 / 64,1 | 4,9 / 62,1 | Encoder |
| Ego-MoFlow | | 5,3 / 50,4 | | | 12,3 / 66,4 | Rollout über den Encoder |
| Social-GRU | 98,5 / 98,8 | 90,8 / 94,4 | – / 17,2 | 61,2 / 79,8 | 64,4 / 81,9 | Paargewicht |
| Agenten-Policy | 95,9 / 96,5 | 85,4 / 88,0 | – / 17,6 | 70,8 / 80,5 | 72,6 / 79,8 | Paargewicht |
| SPDiff | 72,7 / 91,8 | – | – / 46,3 | 22,2 / 71,3 | – | – |

## 4. Vergleiche (A − B, gepaart)

Bei Millimetern zusätzlich das Verhältnis A / B.

| A − B | Kennzahl | Unterschied | Verhältnis | Null im Bereich? |
|---|---|---|---|---|
| unser MoFlow, Teacher − MoFlow-Original, Teacher | einflussreichster Nachbar [mm] | +2,57 (+2,38 bis +2,76) | 2,43 (2,20–2,68) | nein |
| unser MoFlow, Teacher − MoFlow-Original, Teacher | alle bis 2 m [mm] | +10,00 (+9,30 bis +10,63) | 3,39 (3,08–3,64) | nein |
| unser MoFlow, Teacher − MoFlow-Original, Teacher | alle ab 2 m [mm] | +11,42 (+9,93 bis +12,84) | 1,94 (1,81–2,07) | nein |
| unser MoFlow, Teacher − MoFlow-Original, Teacher | größter Einflussanteil [Pp] | +1,0 (+0,2 bis +1,6) | – | nein |
| unser MoFlow, Teacher − MoFlow-Original, Teacher | Einfluss im Bereich Sichtfeld [Pp] | −0,3 (−1,7 bis +1,5) | – | ja |
| unser MoFlow, Teacher − MoFlow-Original, Teacher | Einfluss im Bereich 90°-Sektor [Pp] | −1,2 (−2,7 bis +0,6) | – | ja |
| unser MoFlow, Teacher − MoFlow-Original, Teacher | Einfluss im Bereich Umkreis 2 m [Pp] | +12,9 (+11,1 bis +14,7) | – | nein |
| unser MoFlow, Student − MoFlow-Original, Student | einflussreichster Nachbar [mm] | +2,58 (+2,40 bis +2,76) | 2,89 (2,63–3,19) | nein |
| unser MoFlow, Student − MoFlow-Original, Student | alle bis 2 m [mm] | +8,95 (+8,10 bis +9,72) | 3,55 (3,35–3,75) | nein |
| unser MoFlow, Student − MoFlow-Original, Student | alle ab 2 m [mm] | +10,08 (+8,96 bis +11,11) | 2,01 (1,87–2,15) | nein |
| unser MoFlow, Student − MoFlow-Original, Student | größter Einflussanteil [Pp] | +2,4 (+1,8 bis +2,9) | – | nein |
| unser MoFlow, Student − MoFlow-Original, Student | Einfluss im Bereich Sichtfeld [Pp] | +0,5 (−1,1 bis +2,4) | – | ja |
| unser MoFlow, Student − MoFlow-Original, Student | Einfluss im Bereich 90°-Sektor [Pp] | −1,0 (−2,7 bis +1,0) | – | ja |
| unser MoFlow, Student − MoFlow-Original, Student | Einfluss im Bereich Umkreis 2 m [Pp] | +12,2 (+10,4 bis +13,8) | – | nein |
| nach CAT-K, ohne Vorausschau − Ego-MoFlow vor CAT-K | einflussreichster Nachbar [mm] | +0,17 (+0,12 bis +0,23) | 1,11 (1,07–1,15) | nein |
| nach CAT-K, ohne Vorausschau − Ego-MoFlow vor CAT-K | alle bis 2 m [mm] | +0,64 (+0,31 bis +0,85) | 1,16 (1,07–1,22) | nein |
| nach CAT-K, ohne Vorausschau − Ego-MoFlow vor CAT-K | alle ab 2 m [mm] | +1,89 (+1,37 bis +2,23) | 1,14 (1,10–1,18) | nein |
| nach CAT-K, ohne Vorausschau − Ego-MoFlow vor CAT-K | größter Einflussanteil [Pp] | −0,3 (−0,5 bis −0,1) | – | nein |
| nach CAT-K, ohne Vorausschau − Ego-MoFlow vor CAT-K | Einfluss im Bereich Sichtfeld [Pp] | −0,4 (−0,6 bis −0,1) | – | nein |
| nach CAT-K, ohne Vorausschau − Ego-MoFlow vor CAT-K | Einfluss im Bereich 90°-Sektor [Pp] | −0,3 (−0,5 bis −0,1) | – | nein |
| nach CAT-K, ohne Vorausschau − Ego-MoFlow vor CAT-K | Einfluss im Bereich Umkreis 2 m [Pp] | +0,6 (+0,4 bis +0,8) | – | nein |
| Ego-MoFlow − nach CAT-K, ohne Vorausschau | einflussreichster Nachbar [mm] | +23,90 (+20,99 bis +26,63) | 14,42 (12,08–16,91) | nein |
| Ego-MoFlow − nach CAT-K, ohne Vorausschau | alle bis 2 m [mm] | +28,64 (+21,40 bis +36,08) | 7,20 (5,67–8,79) | nein |
| Ego-MoFlow − nach CAT-K, ohne Vorausschau | alle ab 2 m [mm] | +28,58 (+21,72 bis +36,56) | 2,86 (2,42–3,34) | nein |
| Ego-MoFlow − nach CAT-K, ohne Vorausschau | größter Einflussanteil [Pp] | +24,5 (+22,1 bis +26,9) | – | nein |
| Ego-MoFlow − nach CAT-K, ohne Vorausschau | Einfluss im Bereich Sichtfeld [Pp] | +4,0 (+2,0 bis +5,9) | – | nein |
| Ego-MoFlow − nach CAT-K, ohne Vorausschau | Einfluss im Bereich 90°-Sektor [Pp] | +1,8 (−0,9 bis +4,1) | – | ja |
| Ego-MoFlow − nach CAT-K, ohne Vorausschau | Einfluss im Bereich Umkreis 2 m [Pp] | +15,4 (+12,0 bis +18,8) | – | nein |

## 5. Reagieren zwei Modelle auf dieselben Nachbarn?

| Paar | gleicher einflussreichster Nachbar [%] | mittlere Deckung [%] |
|---|---|---|
| unser MoFlow, Teacher / MoFlow-Original, Teacher | 8,9 | 65,7 |
| unser MoFlow, Student / MoFlow-Original, Student | 10,2 | 65,4 |
| nach CAT-K, ohne Vorausschau / Ego-MoFlow vor CAT-K | 68,0 | 93,2 |
| Ego-MoFlow / nach CAT-K, ohne Vorausschau | 16,4 | 55,3 |
| unser MoFlow, Teacher / unser MoFlow, Student | 51,6 | 83,7 |
| MoFlow-Original, Teacher / MoFlow-Original, Student | 44,3 | 84,2 |

Alle Zielpersonen zählen bei jedem Modell.
