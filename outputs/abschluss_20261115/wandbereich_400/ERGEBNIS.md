# Wandanteil bis 4,00 m neben 4,25 m (val)

349 Szenen, 10072 Personenfenster. Anteil der Personen mit mindestens einem vorhergesagten Ort hinter der Wand, gemittelt
über die Welten, in Prozent; in Klammern der 95-%-Bereich (dieselben Zeitblöcke wie in der Endtabelle). Bei 4,25 m sind Wert
und Bereich gleich der Endtabelle; eine zweite, einfache Zählung aus den gespeicherten Bahnen ergibt dieselben Treffer.

| Modell | bis 4,25 m | bis 4,00 m | Anteil der Treffer nur aus 4,00–4,25 m |
|---|---:|---:|---:|
| echte Bahnen | 0,00 (0,00–0,00) | 0,00 (0,00–0,00) | – |
| konstante Geschwindigkeit | 22,23 (20,53–24,19) | 21,66 (19,92–23,66) | 3 % |
| Social-GRU | 0,77 (0,39–1,28) | 0,45 (0,16–0,83) | 42 % |
| Agenten-Policy (5 Seeds) | 0,12 (0,04–0,21) | 0,04 (0,01–0,08) | 64 % |
| MoFlow Teacher (2 Seeds) | 1,48 (1,06–2,07) | 0,81 (0,53–1,22) | 45 % |
| MoFlow Student | 0,98 (0,55–1,57) | 0,42 (0,20–0,74) | 58 % |
| SPDiff | 2,24 (1,92–2,62) | 1,73 (1,46–2,04) | 23 % |
| Ego-MoFlow, eine Welt | 1,24 (0,85–1,78) | 0,87 (0,56–1,32) | 30 % |
| Ego-MoFlow, 20 Welten | 4,31 (3,48–5,12) | 3,38 (2,67–4,09) | 22 % |
| Ego-MoFlow ohne Vorausschau, eine Welt | 0,67 (0,36–1,09) | 0,44 (0,20–0,80) | 34 % |
| Teacher D2a (Vergleich) | 0,84 (0,51–1,22) | 0,56 (0,29–0,87) | 33 % |

Bei Modellen mit mehreren Welten zählt jede Welt, bei mehreren Seeds das Mittel der Seeds. Nicht auf allen Szenen gezählt sind
die Vergleichszeilen CAT-K A mit 20 Welten ohne Vorausschau, CAT-K B und der Stand vor CAT-K.

## Unterschiede in Prozentpunkten

| Vergleich | bis 4,25 m | bis 4,00 m |
|---|---:|---:|
| Ego-MoFlow, eine Welt − Ego-MoFlow ohne Vorausschau, eine Welt | +0,58 (+0,35 bis +0,86) | +0,44 (+0,28 bis +0,64) |
| Ego-MoFlow, eine Welt − Social-GRU | +0,47 (−0,01 bis +0,91) | +0,43 (+0,04 bis +0,80) |
| Ego-MoFlow, eine Welt − MoFlow Student | +0,26 (−0,17 bis +0,65) | +0,46 (+0,15 bis +0,78) |
| Ego-MoFlow, eine Welt − MoFlow Teacher (2 Seeds) | −0,24 (−0,75 bis +0,22) | +0,06 (−0,34 bis +0,44) |
| MoFlow Teacher (2 Seeds) − MoFlow Student | +0,50 (+0,28 bis +0,70) | +0,39 (+0,24 bis +0,58) |
| MoFlow Teacher (2 Seeds) − Social-GRU | +0,71 (+0,23 bis +1,27) | +0,36 (+0,01 bis +0,78) |
| MoFlow Student − Social-GRU | +0,21 (−0,26 bis +0,76) | −0,03 (−0,36 bis +0,31) |
| SPDiff − MoFlow Teacher (2 Seeds) | +0,76 (+0,21 bis +1,25) | +0,92 (+0,53 bis +1,29) |
| SPDiff − Ego-MoFlow, 20 Welten | −2,07 (−2,79 bis −1,36) | −1,64 (−2,30 bis −1,02) |
