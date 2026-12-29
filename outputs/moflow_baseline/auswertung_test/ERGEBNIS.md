# MoFlow-Original und Solo-MoFlow, Testsatz

465 Szenen, 18349 Personenfenster, 25 Zeitblöcke, 2000 Ziehungen. In Klammern der 95-%-Bereich. Regeln: `docs/Solo_MoFlow_Festlegung_2026-12-26.md`.

## Werte

| Modell | Energy Score [m] | ADE, K = 1 [m] | minADE, K = 20 [m] | Streuung der Zukünfte [m] | Kontakt [%] | hinter der Wand [%] | Tempo relativ zum echten (Median) |
|---|---|---|---|---|---|---|---|
| **Zwölf Schritte im Open-Loop, je 20 Zukünfte** | | | | | | | |
| MoFlow-Original, Teacher | 0,282 (0,270–0,297) | 0,553 (0,533–0,580) | 0,170 (0,162–0,180) | 0,544 (0,518–0,578) | 56,0 (49,7–61,5) | 2,03 (1,53–2,55) | 0,99 (0,96–1,03) |
| MoFlow Teacher D1 (Seeds 42, 43) | 0,277 (0,260–0,297) | 0,357 (0,338–0,380) | 0,228 (0,214–0,245) | 0,160 (0,153–0,167) | 45,1 (39,7–49,1) | 0,50 (0,36–0,68) | 0,96 (0,94–0,98) |
| MoFlow-Original, Student | 0,283 (0,271–0,299) | 0,548 (0,526–0,578) | 0,171 (0,162–0,181) | 0,531 (0,505–0,564) | 56,3 (50,2–61,8) | 1,86 (1,41–2,33) | 1,00 (0,97–1,03) |
| MoFlow Student (aus D1) | 0,313 (0,295–0,337) | 0,331 (0,311–0,356) | 0,295 (0,278–0,316) | 0,035 (0,033–0,038) | 38,4 (33,4–42,9) | 0,18 (0,09–0,29) | 0,94 (0,92–0,96) |
| Solo-MoFlow, Teacher im Open-Loop | 0,306 (0,288–0,328) | 0,640 (0,613–0,673) | 0,182 (0,173–0,194) | 0,667 (0,646–0,693) | 65,6 (61,0–68,8) | 13,08 (11,71–14,64) | 0,99 (0,96–1,01) |
| Solo-MoFlow, Student im Open-Loop | 0,307 (0,289–0,329) | 0,639 (0,612–0,674) | 0,183 (0,173–0,194) | 0,665 (0,644–0,692) | 65,0 (60,4–68,2) | 13,25 (11,86–14,85) | 0,98 (0,95–1,00) |
| **Closed-Loop, 20 Welten** | | | | | | | |
| Solo-MoFlow (20 Welten) | 0,445 (0,408–0,497) | 0,559 (0,519–0,614) | 0,367 (0,336–0,412) | 0,229 (0,220–0,238) | 67,3 (62,0–71,0) | 6,05 (5,07–7,13) | 0,79 (0,76–0,81) |
| vor CAT-K (20 Welten) | 0,283 (0,265–0,305) | 0,457 (0,435–0,483) | 0,213 (0,201–0,228) | 0,349 (0,339–0,360) | 69,0 (64,7–72,1) | 1,39 (1,17–1,55) | 0,95 (0,93–0,97) |
| CAT-K A ohne Vorausschau (20 Welten) | 0,268 (0,256–0,285) | 0,466 (0,448–0,489) | 0,200 (0,191–0,211) | 0,395 (0,382–0,410) | 71,9 (67,7–74,7) | 1,83 (1,50–2,12) | 0,99 (0,97–1,01) |
| Ego-MoFlow (20 Welten) | 0,272 (0,261–0,285) | 0,437 (0,419–0,459) | 0,206 (0,199–0,215) | 0,330 (0,313–0,350) | 18,8 (16,3–20,9) † | 4,32 (3,45–5,06) | 0,95 (0,93–0,98) |
| **Closed-Loop, eine Welt** | | | | | | | |
| Solo-MoFlow (eine Welt) | 0,544 (0,503–0,604) | 0,544 (0,503–0,604) | – | – | 59,9 (54,1–64,4) | 5,36 (4,35–6,42) | 0,76 (0,74–0,79) |
| vor CAT-K (eine Welt) | 0,392 (0,366–0,422) | 0,392 (0,366–0,422) | – | – | 54,4 (49,0–59,2) | 0,24 (0,13–0,39) | 0,95 (0,93–0,97) |
| CAT-K A ohne Vorausschau (eine Welt) | 0,381 (0,362–0,406) | 0,381 (0,362–0,406) | – | – | 55,4 (50,4–59,8) | 0,25 (0,14–0,38) | 0,99 (0,97–1,01) |
| Ego-MoFlow (eine Welt) | 0,383 (0,366–0,405) | 0,383 (0,366–0,405) | – | – | 15,0 (12,7–17,0) † | 0,72 (0,49–1,02) | 0,95 (0,93–0,97) |
| Agenten-Policy 6 m (Seeds 42–46) | 0,278 (0,264–0,298) | 0,278 (0,264–0,298) | – | – | 20,3 (17,1–23,3) | 0,05 (0,02–0,09) | 0,97 (0,96–0,98) |
| **Zum Vergleich** | | | | | | | |
| echte Bahnen | – | – | – | – | 8,3 (6,0–10,3) | 0,00 (0,00–0,00) | – |

† Der Kontakt ist das Ziel der Vorausschau und dort kein unabhängiges Prüfmaß.

## Vergleiche für den Haupttext (17 Bereiche)

Unterschied A − B, je Aufnahme in der Reihenfolge bot-300-075-075 / bot-360-120-120v2 / bot-360-160-160.

| Vergleich A − B | Maß | Unterschied | je Aufnahme | Lesart |
|---|---|---|---|---|
| MoFlow Teacher D1 (Seeds 42, 43) − MoFlow-Original, Teacher | Energy Score [cm] | −0,4 (−1,6 bis +0,9) | +1,3 / +1,2 / −1,5 | Null im Bereich |
| MoFlow Teacher D1 (Seeds 42, 43) − MoFlow-Original, Teacher | ADE [cm] | −19,6 (−20,8 bis −18,6) | −22,3 / −19,0 / −19,4 | A kleiner |
| MoFlow Teacher D1 (Seeds 42, 43) − MoFlow-Original, Teacher | minADE [cm] | +5,9 (+5,1 bis +6,7) | +7,0 / +7,3 / +5,0 | B kleiner |
| MoFlow Teacher D1 (Seeds 42, 43) − MoFlow-Original, Teacher | Kontakt [Prozentpunkte] | −10,9 (−13,6 bis −8,3) | −13,4 / −15,2 / −8,5 | A kleiner |
| MoFlow Teacher D1 (Seeds 42, 43) − MoFlow-Original, Teacher | hinter der Wand [Prozentpunkte] | −1,53 (−1,99 bis −1,06) | −1,81 / −1,55 / −1,46 | A kleiner |
| MoFlow Student (aus D1) − MoFlow-Original, Student | Energy Score [cm] | +3,0 (+1,8 bis +4,5) | +4,6 / +5,5 / +1,7 | B kleiner |
| MoFlow Student (aus D1) − MoFlow-Original, Student | ADE [cm] | −21,7 (−23,0 bis −20,5) | −23,9 / −20,7 / −21,8 | A kleiner |
| MoFlow Student (aus D1) − MoFlow-Original, Student | minADE [cm] | +12,4 (+11,4 bis +13,9) | +13,7 / +14,9 / +11,1 | B kleiner |
| MoFlow Student (aus D1) − MoFlow-Original, Student | Kontakt [Prozentpunkte] | −18,0 (−20,2 bis −15,5) | −15,1 / −17,2 / −18,8 | A kleiner |
| MoFlow Student (aus D1) − MoFlow-Original, Student | hinter der Wand [Prozentpunkte] | −1,67 (−2,12 bis −1,24) | −2,38 / −1,48 / −1,62 | A kleiner |
| Ego-MoFlow (20 Welten) − Solo-MoFlow (20 Welten) | Energy Score [cm] | −17,3 (−21,6 bis −14,2) | −31,9 / −20,6 / −12,9 | A kleiner |
| Ego-MoFlow (20 Welten) − Solo-MoFlow (20 Welten) | ADE [cm] | −12,2 (−16,1 bis −9,6) | −24,5 / −15,1 / −8,5 | A kleiner |
| Ego-MoFlow (20 Welten) − Solo-MoFlow (20 Welten) | Kontakt [Prozentpunkte] † | −48,5 (−50,9 bis −45,2) | −34,9 / −47,5 / −51,5 | A kleiner |
| Ego-MoFlow (20 Welten) − Solo-MoFlow (20 Welten) | hinter der Wand [Prozentpunkte] | −1,72 (−3,09 bis −0,55) | −4,88 / −3,64 / −0,27 | A kleiner |
| Ego-MoFlow (eine Welt) − Solo-MoFlow (eine Welt) | ADE [cm] | −16,1 (−20,8 bis −13,0) | −31,9 / −20,1 / −11,3 | A kleiner |
| Ego-MoFlow (eine Welt) − Solo-MoFlow (eine Welt) | Kontakt [Prozentpunkte] † | −44,9 (−48,0 bis −40,9) | −33,8 / −44,9 / −47,0 | A kleiner |
| Ego-MoFlow (eine Welt) − Solo-MoFlow (eine Welt) | hinter der Wand [Prozentpunkte] | −4,63 (−5,64 bis −3,65) | −6,35 / −4,90 / −4,18 | A kleiner |

## Vergleiche für den Anhang (15 Bereiche)

Unterschied A − B, je Aufnahme in der Reihenfolge bot-300-075-075 / bot-360-120-120v2 / bot-360-160-160.

| Vergleich A − B | Maß | Unterschied | je Aufnahme | Lesart |
|---|---|---|---|---|
| vor CAT-K (20 Welten) − Solo-MoFlow (20 Welten) | Energy Score [cm] | −16,2 (−20,0 bis −13,5) | −26,1 / −19,2 / −12,9 | A kleiner |
| vor CAT-K (20 Welten) − Solo-MoFlow (20 Welten) | ADE [cm] | −10,1 (−13,8 bis −7,6) | −19,1 / −13,3 / −7,0 | A kleiner |
| vor CAT-K (20 Welten) − Solo-MoFlow (20 Welten) | Kontakt [Prozentpunkte] | +1,7 (0,0 bis +3,7) | +6,0 / +4,2 / −0,2 | Null im Bereich |
| vor CAT-K (20 Welten) − Solo-MoFlow (20 Welten) | hinter der Wand [Prozentpunkte] | −4,66 (−5,76 bis −3,65) | −7,72 / −5,50 / −3,70 | A kleiner |
| Ego-MoFlow (20 Welten) − CAT-K A ohne Vorausschau (20 Welten) | Energy Score [cm] | +0,3 (−0,2 bis +0,8) | +0,2 / +0,4 / +0,3 | Null im Bereich, praktisch gleichwertig |
| Ego-MoFlow (20 Welten) − CAT-K A ohne Vorausschau (20 Welten) | ADE [cm] | −2,9 (−3,5 bis −2,4) | −1,5 / −2,6 / −3,4 | A kleiner |
| Ego-MoFlow (20 Welten) − CAT-K A ohne Vorausschau (20 Welten) | Kontakt [Prozentpunkte] † | −53,0 (−54,5 bis −50,9) | −42,8 / −55,3 / −54,1 | A kleiner |
| Ego-MoFlow (20 Welten) − CAT-K A ohne Vorausschau (20 Welten) | hinter der Wand [Prozentpunkte] | +2,49 (+1,91 bis +3,00) | +2,02 / +1,68 / +2,94 | B kleiner |
| MoFlow-Original, Student − Solo-MoFlow, Student im Open-Loop | Energy Score [cm] | −2,4 (−3,7 bis −1,3) | −5,4 / −3,7 / −1,2 | A kleiner |
| MoFlow-Original, Student − Solo-MoFlow, Student im Open-Loop | ADE [cm] | −9,1 (−10,6 bis −8,0) | −12,3 / −11,0 / −7,7 | A kleiner |
| MoFlow-Original, Student − Solo-MoFlow, Student im Open-Loop | Kontakt [Prozentpunkte] | −8,7 (−12,5 bis −4,2) | −0,1 / −5,5 / −11,7 | A kleiner |
| MoFlow-Original, Student − Solo-MoFlow, Student im Open-Loop | hinter der Wand [Prozentpunkte] | −11,40 (−12,95 bis −10,15) | −19,66 / −12,48 / −9,31 | A kleiner |
| Agenten-Policy 6 m (Seeds 42–46) − Solo-MoFlow (eine Welt) | ADE [cm] | −26,6 (−31,2 bis −23,5) | −38,9 / −31,3 / −22,2 | A kleiner |
| Agenten-Policy 6 m (Seeds 42–46) − Solo-MoFlow (eine Welt) | Kontakt [Prozentpunkte] | −39,5 (−42,6 bis −35,7) | −28,3 / −41,0 / −41,1 | A kleiner |
| Agenten-Policy 6 m (Seeds 42–46) − Solo-MoFlow (eine Welt) | hinter der Wand [Prozentpunkte] | −5,31 (−6,38 bis −4,30) | −8,01 / −5,63 / −4,64 | A kleiner |

## Kontrollen

- MoFlow-Original, Teacher: Stand aus Epoche 41 von 150; Code und Daten wie beim Training.
- MoFlow-Original, Student: Stand aus Epoche 50 von 50; Code und Daten wie beim Training.
- Solo-MoFlow, Teacher im Open-Loop: Stand aus Epoche 108 von 150; Code und Daten wie beim Training.
- Solo-MoFlow, Student im Open-Loop: Stand aus Epoche 45 von 50; Code und Daten wie beim Training.
- Unsere Modelle gegen den Bericht der Endtabelle: größte Abweichung 0.0e+00.
