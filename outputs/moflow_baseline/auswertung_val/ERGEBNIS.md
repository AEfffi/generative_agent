# MoFlow-Original und Solo-MoFlow, Validierungsdaten

349 Szenen, 10072 Personenfenster, 18 Zeitblöcke, 2000 Ziehungen. In Klammern der 95-%-Bereich. Regeln: `docs/Solo_MoFlow_Festlegung_2026-12-26.md`. Dieser Lauf dient nur der technischen Prüfung, an den Baselines wird nichts eingestellt.

## Werte

| Modell | Energy Score [m] | ADE, K = 1 [m] | minADE, K = 20 [m] | Streuung der Zukünfte [m] | Kontakt [%] | hinter der Wand [%] | Tempo relativ zum echten (Median) |
|---|---|---|---|---|---|---|---|
| **Zwölf Schritte im Open-Loop, je 20 Zukünfte** | | | | | | | |
| MoFlow-Original, Teacher | 0,286 (0,266–0,308) | 0,582 (0,552–0,616) | 0,175 (0,164–0,186) | 0,591 (0,564–0,622) | 53,6 (47,0–59,2) | 1,97 (1,38–2,64) | 0,99 (0,96–1,01) |
| MoFlow Teacher D1 (Seeds 42, 43) | 0,314 (0,299–0,330) | 0,396 (0,377–0,416) | 0,258 (0,245–0,273) | 0,164 (0,155–0,174) | 38,7 (34,6–42,5) | 0,81 (0,53–1,22) | 0,99 (0,96–1,02) |
| MoFlow-Original, Student | 0,290 (0,270–0,312) | 0,574 (0,542–0,610) | 0,177 (0,166–0,188) | 0,569 (0,537–0,601) | 53,0 (46,5–58,7) | 1,72 (1,19–2,33) | 0,99 (0,95–1,01) |
| MoFlow Student (aus D1) | 0,348 (0,333–0,367) | 0,367 (0,350–0,388) | 0,326 (0,312–0,345) | 0,038 (0,035–0,042) | 34,2 (30,1–38,2) | 0,42 (0,20–0,74) | 0,98 (0,96–1,01) |
| Solo-MoFlow, Teacher im Open-Loop | 0,322 (0,300–0,348) | 0,675 (0,648–0,705) | 0,187 (0,176–0,200) | 0,706 (0,693–0,721) | 58,1 (52,2–62,7) | 15,27 (12,78–18,21) | 0,98 (0,95–1,00) |
| Solo-MoFlow, Student im Open-Loop | 0,324 (0,302–0,352) | 0,676 (0,648–0,709) | 0,188 (0,176–0,201) | 0,704 (0,691–0,719) | 57,5 (51,5–62,1) | 15,43 (12,94–18,37) | 0,97 (0,94–0,99) |
| **Closed-Loop, 20 Welten** | | | | | | | |
| Solo-MoFlow (20 Welten) | 0,481 (0,426–0,550) | 0,601 (0,544–0,671) | 0,402 (0,354–0,461) | 0,239 (0,234–0,245) | 59,3 (54,2–63,5) | 7,36 (5,83–9,07) | 0,78 (0,74–0,80) |
| vor CAT-K (20 Welten) | 0,307 (0,286–0,333) | 0,494 (0,472–0,522) | 0,229 (0,213–0,248) | 0,374 (0,367–0,381) | 63,5 (57,9–67,6) | 1,42 (1,19–1,71) | 0,94 (0,92–0,97) |
| CAT-K A ohne Vorausschau (20 Welten) | 0,278 (0,262–0,295) | 0,489 (0,471–0,510) | 0,205 (0,194–0,219) | 0,422 (0,413–0,431) | 66,2 (60,7–70,2) | 1,82 (1,45–2,27) | 1,00 (0,98–1,03) |
| Ego-MoFlow (20 Welten) | 0,277 (0,260–0,297) | 0,459 (0,438–0,484) | 0,208 (0,195–0,224) | 0,363 (0,349–0,379) | 14,0 (12,2–16,1) † | 3,38 (2,67–4,09) | 0,98 (0,96–1,01) |
| **Closed-Loop, eine Welt** | | | | | | | |
| Solo-MoFlow (eine Welt) | 0,590 (0,530–0,664) | 0,590 (0,530–0,664) | – | – | 51,3 (46,2–57,2) | 6,77 (5,14–8,50) | 0,76 (0,72–0,78) |
| vor CAT-K (eine Welt) | 0,430 (0,406–0,460) | 0,430 (0,406–0,460) | – | – | 47,9 (42,1–54,4) | 0,32 (0,14–0,57) | 0,96 (0,93–0,98) |
| CAT-K A ohne Vorausschau (eine Welt) | 0,406 (0,384–0,427) | 0,406 (0,384–0,427) | – | – | 48,1 (42,7–54,4) | 0,44 (0,20–0,80) | 1,01 (0,99–1,04) |
| Ego-MoFlow (eine Welt) | 0,398 (0,378–0,420) | 0,398 (0,378–0,420) | – | – | 11,4 (9,4–13,8) † | 0,87 (0,56–1,32) | 0,99 (0,98–1,01) |
| Agenten-Policy 6 m (Seeds 42–46) | 0,310 (0,290–0,336) | 0,310 (0,290–0,336) | – | – | 17,5 (14,7–20,7) | 0,04 (0,01–0,08) | 0,97 (0,96–0,98) |
| **Zum Vergleich** | | | | | | | |
| echte Bahnen | – | – | – | – | 3,8 (2,3–5,2) | 0,00 (0,00–0,00) | – |

† Der Kontakt ist das Ziel der Vorausschau und dort kein unabhängiges Prüfmaß.

## Vergleiche für den Haupttext (17 Bereiche)

Unterschied A − B, je Aufnahme in der Reihenfolge bot-300-065-065 / bot-360-120-120.

| Vergleich A − B | Maß | Unterschied | je Aufnahme | Lesart |
|---|---|---|---|---|
| MoFlow Teacher D1 (Seeds 42, 43) − MoFlow-Original, Teacher | Energy Score [cm] | +2,7 (+1,6 bis +3,7) | +3,0 / +2,6 | B kleiner |
| MoFlow Teacher D1 (Seeds 42, 43) − MoFlow-Original, Teacher | ADE [cm] | −18,6 (−20,6 bis −17,0) | −21,1 / −18,0 | A kleiner |
| MoFlow Teacher D1 (Seeds 42, 43) − MoFlow-Original, Teacher | minADE [cm] | +8,3 (+7,7 bis +9,0) | +9,5 / +8,0 | B kleiner |
| MoFlow Teacher D1 (Seeds 42, 43) − MoFlow-Original, Teacher | Kontakt [Prozentpunkte] | −14,8 (−18,3 bis −11,0) | −13,3 / −15,2 | A kleiner |
| MoFlow Teacher D1 (Seeds 42, 43) − MoFlow-Original, Teacher | hinter der Wand [Prozentpunkte] | −1,16 (−1,77 bis −0,51) | −1,40 / −1,11 | A kleiner |
| MoFlow Student (aus D1) − MoFlow-Original, Student | Energy Score [cm] | +5,8 (+4,1 bis +7,2) | +5,2 / +6,0 | B kleiner |
| MoFlow Student (aus D1) − MoFlow-Original, Student | ADE [cm] | −20,7 (−23,3 bis −18,5) | −23,6 / −20,0 | A kleiner |
| MoFlow Student (aus D1) − MoFlow-Original, Student | minADE [cm] | +14,9 (+13,7 bis +16,1) | +15,1 / +14,9 | B kleiner |
| MoFlow Student (aus D1) − MoFlow-Original, Student | Kontakt [Prozentpunkte] | −18,8 (−22,3 bis −14,6) | −13,0 / −20,2 | A kleiner |
| MoFlow Student (aus D1) − MoFlow-Original, Student | hinter der Wand [Prozentpunkte] | −1,31 (−1,90 bis −0,70) | −1,30 / −1,31 | A kleiner |
| Ego-MoFlow (20 Welten) − Solo-MoFlow (20 Welten) | Energy Score [cm] | −20,4 (−26,0 bis −15,4) | −35,0 / −16,9 | A kleiner |
| Ego-MoFlow (20 Welten) − Solo-MoFlow (20 Welten) | ADE [cm] | −14,2 (−19,4 bis −9,8) | −27,5 / −11,0 | A kleiner |
| Ego-MoFlow (20 Welten) − Solo-MoFlow (20 Welten) | Kontakt [Prozentpunkte] † | −45,3 (−48,1 bis −41,3) | −35,1 / −47,7 | A kleiner |
| Ego-MoFlow (20 Welten) − Solo-MoFlow (20 Welten) | hinter der Wand [Prozentpunkte] | −3,99 (−5,28 bis −2,80) | −5,84 / −3,54 | A kleiner |
| Ego-MoFlow (eine Welt) − Solo-MoFlow (eine Welt) | ADE [cm] | −19,2 (−25,3 bis −13,6) | −34,3 / −15,5 | A kleiner |
| Ego-MoFlow (eine Welt) − Solo-MoFlow (eine Welt) | Kontakt [Prozentpunkte] † | −40,0 (−43,7 bis −36,3) | −34,2 / −41,4 | A kleiner |
| Ego-MoFlow (eine Welt) − Solo-MoFlow (eine Welt) | hinter der Wand [Prozentpunkte] | −5,90 (−7,61 bis −4,29) | −6,47 / −5,76 | A kleiner |

## Vergleiche für den Anhang (15 Bereiche)

Unterschied A − B, je Aufnahme in der Reihenfolge bot-300-065-065 / bot-360-120-120.

| Vergleich A − B | Maß | Unterschied | je Aufnahme | Lesart |
|---|---|---|---|---|
| vor CAT-K (20 Welten) − Solo-MoFlow (20 Welten) | Energy Score [cm] | −17,4 (−22,6 bis −12,6) | −31,0 / −14,2 | A kleiner |
| vor CAT-K (20 Welten) − Solo-MoFlow (20 Welten) | ADE [cm] | −10,7 (−15,7 bis −6,0) | −23,5 / −7,6 | A kleiner |
| vor CAT-K (20 Welten) − Solo-MoFlow (20 Welten) | Kontakt [Prozentpunkte] | +4,2 (+2,0 bis +6,4) | +7,0 / +3,5 | B kleiner |
| vor CAT-K (20 Welten) − Solo-MoFlow (20 Welten) | hinter der Wand [Prozentpunkte] | −5,94 (−7,49 bis −4,55) | −8,24 / −5,39 | A kleiner |
| Ego-MoFlow (20 Welten) − CAT-K A ohne Vorausschau (20 Welten) | Energy Score [cm] | −0,1 (−0,4 bis +0,4) | +0,6 / −0,2 | Null im Bereich, praktisch gleichwertig |
| Ego-MoFlow (20 Welten) − CAT-K A ohne Vorausschau (20 Welten) | ADE [cm] | −3,0 (−3,6 bis −2,2) | −1,0 / −3,5 | A kleiner |
| Ego-MoFlow (20 Welten) − CAT-K A ohne Vorausschau (20 Welten) | Kontakt [Prozentpunkte] † | −52,2 (−55,1 bis −48,1) | −43,0 / −54,4 | A kleiner |
| Ego-MoFlow (20 Welten) − CAT-K A ohne Vorausschau (20 Welten) | hinter der Wand [Prozentpunkte] | +1,56 (+1,15 bis +1,95) | +1,74 / +1,51 | B kleiner |
| MoFlow-Original, Student − Solo-MoFlow, Student im Open-Loop | Energy Score [cm] | −3,4 (−4,9 bis −2,1) | −5,8 / −2,9 | A kleiner |
| MoFlow-Original, Student − Solo-MoFlow, Student im Open-Loop | ADE [cm] | −10,2 (−11,1 bis −9,3) | −12,2 / −9,7 | A kleiner |
| MoFlow-Original, Student − Solo-MoFlow, Student im Open-Loop | Kontakt [Prozentpunkte] | −4,5 (−8,3 bis −0,3) | +4,0 / −6,5 | A kleiner |
| MoFlow-Original, Student − Solo-MoFlow, Student im Open-Loop | hinter der Wand [Prozentpunkte] | −13,70 (−16,21 bis −11,62) | −20,94 / −11,97 | A kleiner |
| Agenten-Policy 6 m (Seeds 42–46) − Solo-MoFlow (eine Welt) | ADE [cm] | −28,0 (−33,1 bis −23,8) | −38,7 / −25,4 | A kleiner |
| Agenten-Policy 6 m (Seeds 42–46) − Solo-MoFlow (eine Welt) | Kontakt [Prozentpunkte] | −33,9 (−37,8 bis −30,0) | −22,6 / −36,6 | A kleiner |
| Agenten-Policy 6 m (Seeds 42–46) − Solo-MoFlow (eine Welt) | hinter der Wand [Prozentpunkte] | −6,73 (−8,48 bis −5,08) | −8,56 / −6,29 | A kleiner |

## Kontrollen

- MoFlow-Original, Teacher: Stand aus Epoche 41 von 150, minADE im Trainer 0,175 m, hier 0,175 m; Code und Daten wie beim Training.
- MoFlow-Original, Student: Stand aus Epoche 50 von 50, minADE im Trainer 0,176 m, hier 0,177 m; Code und Daten wie beim Training.
- Solo-MoFlow, Teacher im Open-Loop: Stand aus Epoche 108 von 150, minADE im Trainer 0,187 m, hier 0,187 m; Code und Daten wie beim Training.
- Solo-MoFlow, Student im Open-Loop: Stand aus Epoche 45 von 50, minADE im Trainer 0,188 m, hier 0,188 m; Code und Daten wie beim Training.
- Unsere Modelle gegen den Bericht der Endtabelle: größte Abweichung 0.0e+00.
