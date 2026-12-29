# Endtabelle auf val (Kapitel 4.2)

Erstellt mit `model_comparison/endtabelle_report.py` aus 349 val-Szenen (geplant 373, jede 1. Szene; Aufnahmen: bot-300-065-065, bot-360-120-120). Kein Training, alle Gewichte unverändert, test unberührt. D2a steht nur als Vergleichszeile dabei; aus test wird nichts nachgewählt.

## Kurz

_Die Notiz steht noch aus (`notiz.md`)._

## Genauigkeit gegen die echte Zukunft

ADE: mittlerer Abstand zur echten Bahn über die 12 Schritte (4,8 s). FDE: Abstand am Ende nach 4,8 s. K = 1: eine Zukunft, bei den Modellen mit 20 Zukünften der Fehler einer zufällig gezogenen Zukunft (Mittel über die 20). K = 20: je Person die beste der 20 Zukünfte, ausgesucht mit Blick auf die echte Zukunft (Orakelwert, nur bei Modellen mit 20 Zukünften). In Klammern der 95-%-Bereich.

| Modell | ADE, K = 1 [m] | FDE, K = 1 [m] | minADE, K = 20 [m] | minFDE, K = 20 [m] |
|---|---|---|---|---|
| konstante Geschwindigkeit | 0,608 (0,587–0,628) | 1,235 (1,186–1,291) | – | – |
| MoFlow Student (aus D1) | 0,367 (0,350–0,388) | 0,714 (0,679–0,756) | 0,326 (0,312–0,345) | 0,614 (0,584–0,649) |
| MoFlow Teacher D1 (Seeds 42, 43) | 0,396 (0,377–0,416) | 0,762 (0,723–0,803) | 0,258 (0,245–0,273) | 0,458 (0,432–0,485) |
| SPDiff | 0,368 (0,348–0,390) | 0,692 (0,653–0,736) | 0,188 (0,177–0,200) | 0,288 (0,269–0,311) |
| Social-GRU | 0,298 (0,281–0,318) | 0,557 (0,519–0,597) | – | – |
| Agenten-Policy 6 m (Seeds 42–46) | 0,310 (0,290–0,336) | 0,619 (0,576–0,676) | – | – |
| Ego-MoFlow (20 Welten) | 0,459 (0,438–0,484) | 0,871 (0,827–0,925) | 0,208 (0,195–0,224) | 0,300 (0,272–0,331) |
| Ego-MoFlow (eine Welt) | 0,398 (0,378–0,420) | 0,767 (0,720–0,816) | – | – |
| CAT-K A ohne Vorausschau (20 Welten) | 0,489 (0,471–0,510) | 0,913 (0,876–0,951) | 0,205 (0,194–0,219) | 0,284 (0,261–0,307) |
| CAT-K A ohne Vorausschau (eine Welt) | 0,406 (0,384–0,427) | 0,781 (0,732–0,826) | – | – |
| vor CAT-K (20 Welten) | 0,494 (0,472–0,522) | 0,949 (0,895–1,027) | 0,229 (0,213–0,248) | 0,364 (0,324–0,417) |
| vor CAT-K (eine Welt) | 0,430 (0,406–0,460) | 0,856 (0,794–0,942) | – | – |
| CAT-K B (20 Welten) | 0,550 (0,531–0,570) | 1,029 (0,993–1,065) | 0,209 (0,200–0,220) | 0,258 (0,242–0,277) |
| CAT-K B (eine Welt) | 0,421 (0,403–0,441) | 0,817 (0,777–0,859) | – | – |
| Vergleich: MoFlow Teacher D2a (Seed 42) | 0,377 (0,353–0,407) | 0,721 (0,679–0,775) | 0,255 (0,236–0,275) | 0,453 (0,423–0,490) |

## Bandbreite: Energy Score

Energy Score je Person und Zeitpunkt (β = 1, fairer Schätzer), über die 12 Schritte gemittelt: ES = ADE (K = 1) − ½ · Streuung. Streuung: mittlerer Abstand zweier verschiedener Zukünfte derselben Person. Kleiner ist besser. Er bewertet den Fächer als Ganzes; bei einer Zukunft ist er gleich dem ADE. Streuung/ADE ist das Verhältnis der Summen (nahe 1: die Zukünfte liegen so weit auseinander wie vom Ziel entfernt). Nur beschreibend, er entscheidet keine Modellwahl (Festlegung `docs/Energy_Score_Festlegung_Endtabelle_2026-12-18.md`). In Klammern der 95-%-Bereich.

| Modell | K | ADE, K = 1 [m] | Energy Score [m] | Streuung der Zukünfte [m] | Streuung/ADE |
|---|---|---|---|---|---|
| konstante Geschwindigkeit | 1 | 0,608 (0,587–0,628) | 0,608 (0,587–0,628) | – | – |
| MoFlow Student (aus D1) | 20 | 0,367 (0,350–0,388) | 0,348 (0,333–0,367) | 0,038 (0,035–0,042) | 0,10 |
| MoFlow Teacher D1 (Seeds 42, 43) | 20 | 0,396 (0,377–0,416) | 0,314 (0,299–0,330) | 0,164 (0,155–0,174) | 0,41 |
| SPDiff | 20 | 0,368 (0,348–0,390) | 0,242 (0,227–0,258) | 0,252 (0,238–0,267) | 0,68 |
| Social-GRU | 1 | 0,298 (0,281–0,318) | 0,298 (0,281–0,318) | – | – |
| Agenten-Policy 6 m (Seeds 42–46) | 1 | 0,310 (0,290–0,336) | 0,310 (0,290–0,336) | – | – |
| Ego-MoFlow (20 Welten) | 20 | 0,459 (0,438–0,484) | 0,277 (0,260–0,297) | 0,363 (0,349–0,379) | 0,79 |
| Ego-MoFlow (eine Welt) | 1 | 0,398 (0,378–0,420) | 0,398 (0,378–0,420) | – | – |
| CAT-K A ohne Vorausschau (20 Welten) | 20 | 0,489 (0,471–0,510) | 0,278 (0,262–0,295) | 0,422 (0,413–0,431) | 0,86 |
| CAT-K A ohne Vorausschau (eine Welt) | 1 | 0,406 (0,384–0,427) | 0,406 (0,384–0,427) | – | – |
| vor CAT-K (20 Welten) | 20 | 0,494 (0,472–0,522) | 0,307 (0,286–0,333) | 0,374 (0,367–0,381) | 0,76 |
| vor CAT-K (eine Welt) | 1 | 0,430 (0,406–0,460) | 0,430 (0,406–0,460) | – | – |
| CAT-K B (20 Welten) | 20 | 0,550 (0,531–0,570) | 0,269 (0,256–0,284) | 0,563 (0,544–0,580) | 1,02 |
| CAT-K B (eine Welt) | 1 | 0,421 (0,403–0,441) | 0,421 (0,403–0,441) | – | – |
| Vergleich: MoFlow Teacher D2a (Seed 42) | 20 | 0,377 (0,353–0,407) | 0,304 (0,283–0,329) | 0,147 (0,139–0,157) | 0,39 |

## Verhalten

Kontakt: Anteil der Personen, die einer anderen Person näher kommen als 0,2751 m (Paare, die am Anker schon so nah sind, zählen nicht). Gegenbegegnungen: Paare, die bei geradem Weitergehen in 4,8 s frontal aufeinanderträfen; Anteil mit Kontakt. Hinter der Wand: Vorhersage liegt irgendwann jenseits einer der beiden Wände, gezählt bis |x| = 4,00 m. Tempo: mittleres Tempo der Vorhersage geteilt durch das beobachtete (1 = so schnell wie vorher). Tempo relativ zum echten: geteilt durch das tatsächliche Tempo derselben Person in denselben 4,8 s (1 = so schnell wie in Wirklichkeit). Beide Tempowerte zählen nur die 9160 von 10072 Personeneinträgen mit bekanntem Tempo vor dem Anker. Bei 20 Zukünften zählt jede für sich, dann wird gemittelt.

| Quelle | Kontakt [%] | Gegenbegegnungen mit Kontakt [%] | hinter der Wand [%] | Tempo relativ zum beobachteten (Median) | Tempo relativ zum echten (Median) |
|---|---|---|---|---|---|
| echte Bahnen | 3,8 (2,3–5,2) | 0,5 (0,2–0,8) | 0,00 (0,00–0,00) | 1,01 (0,97–1,08) | – |
| konstante Geschwindigkeit | 64,8 (57,0–70,5) | 21,5 (20,9–22,5) | 21,66 (19,92–23,66) | 1,01 (0,99–1,03) | 0,99 (0,96–1,02) |
| MoFlow Student (aus D1) | 34,2 (30,1–38,2) | 16,3 (14,7–18,7) | 0,42 (0,20–0,74) | 0,99 (0,95–1,05) | 0,98 (0,96–1,01) |
| MoFlow Teacher D1 (Seeds 42, 43) | 38,7 (34,6–42,5) | 15,1 (13,6–17,5) | 0,81 (0,53–1,22) | 1,00 (0,96–1,05) | 0,99 (0,96–1,02) |
| SPDiff | 52,1 (45,8–57,9) | 22,5 (21,2–24,8) | 1,73 (1,46–2,04) | 1,03 (0,99–1,08) | 1,01 (1,00–1,02) |
| Social-GRU | 34,0 (28,2–40,9) | 17,6 (14,7–21,7) | 0,45 (0,16–0,83) | 0,98 (0,95–1,04) | 0,97 (0,96–0,98) |
| Agenten-Policy 6 m (Seeds 42–46) | 17,5 (14,7–20,7) | 6,1 (4,8–8,7) | 0,04 (0,01–0,08) | 0,98 (0,94–1,04) | 0,97 (0,96–0,98) |
| Ego-MoFlow (20 Welten) | 14,0 (12,2–16,1) † | 4,7 (4,0–5,5) † | 3,38 (2,67–4,09) | 1,00 (0,96–1,04) | 0,98 (0,96–1,01) |
| Ego-MoFlow (eine Welt) | 11,4 (9,4–13,8) † | 4,9 (4,2–5,9) † | 0,87 (0,56–1,32) | 1,00 (0,96–1,06) | 0,99 (0,98–1,01) |
| CAT-K A ohne Vorausschau (20 Welten) | 66,2 (60,7–70,2) | 25,1 (22,8–27,4) | 1,82 (1,45–2,27) | 1,02 (0,98–1,07) | 1,00 (0,98–1,03) |
| CAT-K A ohne Vorausschau (eine Welt) | 48,1 (42,7–54,4) | 24,6 (20,4–28,2) | 0,44 (0,20–0,80) | 1,02 (0,97–1,10) | 1,01 (0,99–1,04) |
| vor CAT-K (20 Welten) | 63,5 (57,9–67,6) | 27,4 (24,6–30,2) | 1,42 (1,19–1,71) | 0,96 (0,92–1,01) | 0,94 (0,92–0,97) |
| vor CAT-K (eine Welt) | 47,9 (42,1–54,4) | 27,7 (23,1–31,7) | 0,32 (0,14–0,57) | 0,97 (0,93–1,03) | 0,96 (0,93–0,98) |
| CAT-K B (20 Welten) | 71,5 (65,1–75,7) | 23,8 (22,7–25,2) | 5,01 (4,16–6,00) | 1,03 (0,98–1,09) | 1,01 (1,00–1,03) |
| CAT-K B (eine Welt) | 50,5 (42,1–57,6) | 25,0 (21,9–28,5) | 0,99 (0,47–1,57) | 0,98 (0,95–1,02) | 0,97 (0,95–0,99) |
| Vergleich: MoFlow Teacher D2a (Seed 42) | 42,3 (37,9–46,3) | 17,1 (14,7–20,0) | 0,56 (0,29–0,87) | 1,00 (0,96–1,06) | 0,99 (0,96–1,01) |

† Ziel der Regel, kein unabhängiges Prüfmaß: Die Vorausschau wählt Vorschläge, die diese Kontaktgrenze einhalten. Das gilt auch für die Gegenbegegnungen, weil dort dieselbe Grenze zählt.

**Orientierungsmarke Wand:** auffällig bei mehr als 1 % der Personen, bis |x| = 4,00 m (24.12.2026, nach den val- und vor den test-Zahlen gesetzt). Darüber [%]: konstante Geschwindigkeit 21,66 (19,92–23,66), SPDiff 1,73 (1,46–2,04), Ego-MoFlow (20 Welten) 3,38 (2,67–4,09), CAT-K A ohne Vorausschau (20 Welten) 1,82 (1,45–2,27), vor CAT-K (20 Welten) 1,42 (1,19–1,71), CAT-K B (20 Welten) 5,01 (4,16–6,00). Darunter: MoFlow Student (aus D1) 0,42 (0,20–0,74), MoFlow Teacher D1 (Seeds 42, 43) 0,81 (0,53–1,22), Social-GRU 0,45 (0,16–0,83), Agenten-Policy 6 m (Seeds 42–46) 0,04 (0,01–0,08), Ego-MoFlow (eine Welt) 0,87 (0,56–1,32), CAT-K A ohne Vorausschau (eine Welt) 0,44 (0,20–0,80), vor CAT-K (eine Welt) 0,32 (0,14–0,57), CAT-K B (eine Welt) 0,99 (0,47–1,57), Vergleich: MoFlow Teacher D2a (Seed 42) 0,56 (0,29–0,87). Bereich enthält die Marke, also nicht gesichert: MoFlow Teacher D1 (Seeds 42, 43) 0,81 (0,53–1,22), Ego-MoFlow (eine Welt) 0,87 (0,56–1,32), CAT-K B (eine Welt) 0,99 (0,47–1,57).

Zur Kontrolle dieselben Bahnen mit dem früheren Wandbereich bis 4,25 m [%]: echte Bahnen 0,00, konstante Geschwindigkeit 22,23, MoFlow Student (aus D1) 0,98, MoFlow Teacher D1 (Seeds 42, 43) 1,48, SPDiff 2,24, Social-GRU 0,77, Agenten-Policy 6 m (Seeds 42–46) 0,12, Ego-MoFlow (20 Welten) 4,31, Ego-MoFlow (eine Welt) 1,24, CAT-K A ohne Vorausschau (20 Welten) 2,49, CAT-K A ohne Vorausschau (eine Welt) 0,67, vor CAT-K (20 Welten) 1,91, vor CAT-K (eine Welt) 0,56, CAT-K B (20 Welten) 6,17, CAT-K B (eine Welt) 1,25, Vergleich: MoFlow Teacher D2a (Seed 42) 0,84.

Der val-Lauf selbst zählte bis 4,25 m; die Werte bis 4,00 m sind ein Nachtrag aus denselben Vorhersagen (Unterordner `wand_400`).

## Gegenbegegnungen und Seitenwahl

Alle 10518 Gegenbegegnungen der Kohorte (dieselben wie in der Spalte „Gegenbegegnungen mit Kontakt“), jede Zukunft für sich, dann gemittelt. Vier Ausgänge, die sich ausschließen und zusammen 100 % ergeben: Kontakt; ohne Kontakt keine abgeschlossene Passage; ohne Kontakt rechts vorbei; ohne Kontakt links vorbei. Die Seite zählt aus Sicht der gehenden Personen (Paarachse aus den beobachteten Laufrichtungen, nicht die Kamera) im Moment des kleinsten Abstands; rechts vorbei heißt, beide halten sich rechts. Die Rechtsquote bezieht sich nur auf die kontaktfreien Passagen; deren Anteil steht als Nenner daneben (viel Kontakt heißt kleiner Nenner). Gleiche Seite wie echt: auf den Paaren, die in Wirklichkeit kontaktfrei vorbeigehen, der Anteil der kontaktfreien Modell-Passagen auf derselben Seite. In bi2009 ist 50 % kein natürliches Soll; maßgeblich ist der Vergleich mit den echten Bahnen.

| Quelle | Kontakt [%] | ohne Kontakt, keine Passage [%] | ohne Kontakt, rechts vorbei [%] | ohne Kontakt, links vorbei [%] | kontaktfreie Passagen (Nenner) [%] | rechts unter den kontaktfreien Passagen [%] | gleiche Seite wie echt [%] |
|---|---|---|---|---|---|---|---|
| echte Bahnen | 0,5 (0,2–0,8) | 15,7 (8,0–20,3) | 42,2 (32,6–52,1) | 41,7 (31,7–52,8) | 83,9 (79,3–91,6) | 50,3 (38,7–61,8) | – |
| konstante Geschwindigkeit | 21,5 (20,9–22,5) | 10,0 (6,0–12,6) | 35,4 (30,5–40,3) | 33,1 (27,9–39,3) | 68,5 (66,1–72,2) | 51,7 (44,1–58,6) | 80,9 (79,2–82,8) |
| MoFlow Student (aus D1) | 16,3 (14,7–18,7) | 14,5 (7,4–18,8) | 39,1 (35,2–43,5) | 30,1 (25,1–36,9) | 69,2 (65,8–74,9) | 56,5 (49,4–62,9) | 87,1 (83,1–91,2) |
| MoFlow Teacher D1 (Seeds 42, 43) | 15,1 (13,6–17,5) | 13,7 (6,7–17,9) | 39,3 (34,8–44,2) | 32,0 (25,8–39,2) | 71,2 (67,8–76,4) | 55,1 (47,4–62,7) | 85,7 (81,3–90,2) |
| SPDiff | 22,5 (21,2–24,8) | 12,0 (5,7–15,8) | 35,1 (27,8–42,9) | 30,4 (22,5–39,0) | 65,5 (62,3–70,5) | 53,6 (42,2–65,3) | 89,5 (86,3–91,9) |
| Social-GRU | 17,6 (14,7–21,7) | 15,2 (6,9–19,9) | 34,4 (27,1–42,1) | 32,9 (24,4–42,4) | 67,3 (64,2–72,9) | 51,1 (39,6–62,9) | 93,3 (91,5–94,9) |
| Agenten-Policy 6 m (Seeds 42–46) | 6,1 (4,8–8,7) | 19,1 (9,8–24,1) | 40,2 (32,3–48,9) | 34,6 (25,0–45,2) | 74,8 (70,9–81,5) | 53,8 (42,3–65,8) | 90,7 (88,2–93,3) |
| Ego-MoFlow (20 Welten) | 4,7 (4,0–5,5) † | 20,1 (11,7–27,2) | 40,8 (36,0–46,4) | 34,4 (25,3–44,5) | 75,1 (68,6–83,2) | 54,3 (45,5–64,0) | 86,0 (82,7–89,3) |
| Ego-MoFlow (eine Welt) | 4,9 (4,2–5,9) † | 18,6 (10,0–25,5) | 42,2 (36,5–49,4) | 34,3 (25,1–44,5) | 76,5 (70,1–84,6) | 55,1 (45,9–65,5) | 86,9 (83,8–89,9) |
| CAT-K A ohne Vorausschau (20 Welten) | 25,1 (22,8–27,4) | 14,5 (7,4–20,9) | 33,2 (29,9–36,9) | 27,3 (20,9–34,6) | 60,4 (55,8–67,0) | 54,9 (47,0–62,8) | 86,1 (82,5–89,6) |
| CAT-K A ohne Vorausschau (eine Welt) | 24,6 (20,4–28,2) | 11,9 (5,6–17,6) | 41,6 (37,0–46,9) | 21,9 (15,8–28,9) | 63,4 (60,4–68,5) | 65,5 (56,6–74,3) | 88,5 (83,6–92,8) |
| vor CAT-K (20 Welten) | 27,4 (24,6–30,2) | 18,3 (10,4–25,0) | 29,6 (27,4–33,0) | 24,6 (19,6–30,6) | 54,2 (49,7–61,0) | 54,6 (48,5–61,3) | 86,4 (83,4–89,4) |
| vor CAT-K (eine Welt) | 27,7 (23,1–31,7) | 15,7 (8,4–21,9) | 36,8 (33,3–41,4) | 19,7 (15,0–25,2) | 56,5 (53,3–62,5) | 65,1 (58,2–72,6) | 88,4 (84,0–92,5) |
| CAT-K B (20 Welten) | 23,8 (22,7–25,2) | 14,2 (7,9–19,4) | 33,0 (30,1–36,7) | 29,0 (23,6–35,5) | 62,0 (57,6–68,1) | 53,3 (46,5–59,9) | 80,0 (77,0–83,4) |
| CAT-K B (eine Welt) | 25,0 (21,9–28,5) | 19,1 (12,6–23,5) | 20,9 (15,6–28,2) | 35,1 (25,6–43,6) | 55,9 (49,6–64,4) | 37,3 (27,3–50,9) | 86,5 (80,6–90,8) |
| Vergleich: MoFlow Teacher D2a (Seed 42) | 17,1 (14,7–20,0) | 15,0 (7,9–20,0) | 37,8 (33,0–44,0) | 30,1 (25,3–36,0) | 67,9 (61,9–74,4) | 55,7 (49,4–62,5) | 84,5 (79,7–88,5) |

† Ziel der Regel, kein unabhängiges Prüfmaß: Die Vorausschau wählt Vorschläge, die diese Kontaktgrenze einhalten. Das gilt auch für die Gegenbegegnungen, weil dort dieselbe Grenze zählt.

Kontrolle mit einem Fenster je Paar (2444 Paare; je Aufnahme und Personenpaar die Gegenbegegnung mit der Zeit bis zum Zusammentreffen am nächsten an 2 s):

| Quelle | Kontakt [%] | kontaktfreie Passagen (Nenner) [%] | rechts unter den kontaktfreien Passagen [%] | gleiche Seite wie echt [%] |
|---|---|---|---|---|
| echte Bahnen | 0,4 (0,1–0,6) | 91,8 (89,4–95,2) | 49,7 (38,4–60,9) | – |
| konstante Geschwindigkeit | 22,7 (21,3–24,6) | 71,7 (69,2–74,0) | 49,9 (39,6–60,0) | 88,9 (87,4–90,3) |
| MoFlow Student (aus D1) | 15,5 (13,5–18,5) | 76,6 (74,4–78,7) | 53,2 (45,2–61,4) | 90,8 (88,0–93,7) |
| MoFlow Teacher D1 (Seeds 42, 43) | 13,9 (12,3–16,5) | 78,5 (76,0–80,7) | 52,5 (43,6–61,4) | 90,0 (87,1–93,2) |
| SPDiff | 18,7 (17,0–21,3) | 74,7 (73,5–76,2) | 50,5 (37,9–62,6) | 93,8 (91,6–95,4) |
| Social-GRU | 14,6 (12,5–17,8) | 76,6 (74,2–79,4) | 49,5 (37,8–61,3) | 96,0 (94,7–97,4) |
| Agenten-Policy 6 m (Seeds 42–46) | 6,3 (4,9–8,5) | 83,2 (81,0–86,2) | 51,2 (40,0–62,6) | 94,0 (92,3–95,8) |
| Ego-MoFlow (20 Welten) | 4,5 (4,0–5,3) † | 84,2 (79,5–88,9) | 51,4 (41,7–61,2) | 90,2 (88,2–92,0) |
| Ego-MoFlow (eine Welt) | 4,9 (4,2–6,1) † | 85,0 (80,8–89,0) | 51,7 (41,8–62,1) | 91,5 (89,4–93,2) |
| CAT-K A ohne Vorausschau (20 Welten) | 23,5 (21,3–26,8) | 68,1 (64,5–71,8) | 51,4 (41,4–61,3) | 91,7 (89,4–93,6) |
| CAT-K A ohne Vorausschau (eine Welt) | 21,0 (17,8–25,3) | 72,1 (69,7–74,2) | 59,4 (48,4–70,7) | 93,9 (90,9–96,2) |
| vor CAT-K (20 Welten) | 26,2 (23,8–29,3) | 62,9 (59,3–66,8) | 51,8 (44,0–59,8) | 91,5 (89,5–93,3) |
| vor CAT-K (eine Welt) | 24,4 (20,4–28,9) | 66,1 (64,1–68,3) | 60,9 (52,1–69,8) | 93,6 (90,9–96,0) |
| CAT-K B (20 Welten) | 23,9 (22,6–25,7) | 67,9 (64,9–71,1) | 50,7 (42,9–58,5) | 85,0 (82,7–87,1) |
| CAT-K B (eine Welt) | 26,6 (22,2–30,3) | 62,2 (57,1–68,6) | 39,6 (29,4–52,5) | 91,3 (86,2–94,8) |
| Vergleich: MoFlow Teacher D2a (Seed 42) | 15,8 (13,2–19,1) | 75,3 (70,4–79,9) | 53,1 (46,0–61,8) | 89,1 (85,2–91,9) |

Kontrolle je Strom: Wer weicht aus? Seitliche Abweichung jeder Person zum Zeitpunkt des kleinsten Abstands, bezogen auf ihre eigene beobachtete Laufrichtung, auf den kontaktfreien Passagen; „weicht aus“ ab 5 cm.

| Quelle | +x-Strom: weicht nach rechts aus [%] | +x-Strom: weicht nach links aus [%] | +x-Strom: Abweichung nach rechts [cm] | -x-Strom: weicht nach rechts aus [%] | -x-Strom: weicht nach links aus [%] | -x-Strom: Abweichung nach rechts [cm] |
|---|---|---|---|---|---|---|
| echte Bahnen | 44,5 (34,2–54,9) | 38,7 (29,2–48,2) | 4,7 (−5,0–14,4) | 34,4 (29,7–40,7) | 49,9 (42,9–57,1) | −12,6 (−24,8–−2,2) |
| konstante Geschwindigkeit | 45,7 (41,1–50,0) | 40,3 (36,7–43,9) | 4,3 (−2,6–10,9) | 40,3 (38,2–42,7) | 47,2 (43,9–49,6) | −4,3 (−7,4–−1,0) |
| MoFlow Student (aus D1) | 45,5 (34,2–54,1) | 33,9 (26,7–43,1) | 6,0 (−1,5–11,9) | 36,9 (30,6–44,0) | 44,9 (37,2–50,4) | −3,8 (−7,4–1,6) |
| MoFlow Teacher D1 (Seeds 42, 43) | 46,5 (36,2–54,0) | 34,6 (28,1–43,3) | 6,0 (−1,7–11,9) | 38,3 (33,3–44,1) | 44,1 (37,2–48,4) | −4,1 (−8,1–2,0) |
| SPDiff | 51,0 (41,3–59,0) | 30,0 (23,4–37,5) | 9,9 (2,9–15,9) | 29,2 (24,7–34,4) | 51,1 (44,0–58,0) | −10,6 (−19,1–−3,7) |
| Social-GRU | 39,2 (28,7–51,8) | 39,6 (28,4–50,1) | 0,1 (−7,1–7,9) | 30,8 (27,0–35,7) | 46,0 (38,4–53,2) | −6,9 (−14,0–−0,8) |
| Agenten-Policy 6 m (Seeds 42–46) | 45,1 (36,3–52,9) | 34,2 (26,8–43,2) | 4,3 (−2,6–10,2) | 38,1 (32,6–44,8) | 43,2 (34,4–51,4) | −5,5 (−14,0–2,0) |
| Ego-MoFlow (20 Welten) | 46,3 (38,3–52,5) | 35,9 (29,3–43,0) | 5,9 (0,3–11,1) | 37,8 (34,0–42,1) | 44,3 (38,7–48,3) | −4,4 (−8,4–0,7) |
| Ego-MoFlow (eine Welt) | 47,2 (39,4–54,6) | 33,2 (25,6–40,5) | 6,7 (1,4–12,5) | 37,9 (33,9–42,9) | 42,5 (36,3–47,0) | −2,8 (−6,8–2,4) |
| CAT-K A ohne Vorausschau (20 Welten) | 46,8 (38,4–53,2) | 34,1 (28,0–41,1) | 6,8 (0,6–12,1) | 34,5 (30,6–39,9) | 45,4 (39,5–49,3) | −4,2 (−7,7–0,7) |
| CAT-K A ohne Vorausschau (eine Welt) | 54,9 (44,9–62,6) | 21,6 (14,8–29,9) | 13,2 (7,1–18,8) | 38,7 (32,6–46,6) | 36,0 (27,7–41,6) | 1,2 (−2,4–6,9) |
| vor CAT-K (20 Welten) | 43,6 (36,1–49,1) | 35,0 (29,9–41,0) | 4,7 (−0,2–8,5) | 33,3 (29,7–38,0) | 43,5 (37,8–47,6) | −2,8 (−5,3–0,9) |
| vor CAT-K (eine Welt) | 50,4 (40,8–57,7) | 24,5 (18,5–32,0) | 10,3 (5,3–14,7) | 35,1 (28,6–43,8) | 33,7 (26,0–39,1) | 1,3 (−1,6–5,7) |
| CAT-K B (20 Welten) | 46,1 (39,8–51,0) | 37,9 (32,8–43,0) | 5,2 (−0,1–9,8) | 36,3 (32,6–41,0) | 46,4 (41,1–50,0) | −4,7 (−8,0–0,4) |
| CAT-K B (eine Welt) | 22,0 (15,0–31,1) | 57,5 (46,0–65,9) | −13,8 (−19,7–−5,1) | 23,8 (17,1–33,7) | 52,8 (39,6–62,8) | −8,8 (−15,3–0,3) |
| Vergleich: MoFlow Teacher D2a (Seed 42) | 47,2 (38,9–52,9) | 32,4 (28,2–38,8) | 7,0 (0,4–13,1) | 40,2 (32,3–48,4) | 42,9 (35,0–49,6) | −2,8 (−7,7–4,9) |

## Modellvergleiche

Unterschied A − B auf denselben Personen und denselben Bootstrap-Ziehungen, in Klammern der 95-%-Bereich. Alle Paare standen vor dem test-Lauf fest, nach Kenntnis der val-Zahlen (`docs/Modellvergleiche_Festlegung_2026-12-25.md`). Bezug ist je Maß das auf val beste Modell; auf test bleiben die Paare gleich. Kleiner ist bei allen Maßen außer der Streuung besser, ein positiver Wert spricht also für B.

Die Bereiche sind nicht für Mehrfachvergleiche korrigiert. Mit dem Abschnitt zur Vorausschau sind es 60; auch ohne echten Unterschied schließt im Mittel etwa jeder zwanzigste die Null aus. Sie beschreiben die Schwankung innerhalb der Aufnahmen bei festen Trainingsständen. Rechts stehen deshalb die Werte je Aufnahme, in der Reihenfolge `bot-300-065-065` / `bot-360-120-120`.

### Hauptvergleiche

| Vergleich A − B | Maß | Unterschied | je Aufnahme | Null im Bereich |
|---|---|---|---|---|
| **Energy Score gegen SPDiff** |  |  |  |  |
| Social-GRU − SPDiff | Energy Score [cm] | +5,6 (+5,0 bis +6,1) | +6,9 / +5,3 | nein |
| Agenten-Policy 6 m (Seeds 42–46) − SPDiff | Energy Score [cm] | +6,8 (+6,0 bis +7,9) | +8,8 / +6,3 | nein |
| MoFlow Teacher D1 (Seeds 42, 43) − SPDiff | Energy Score [cm] | +7,2 (+6,4 bis +7,8) | +5,4 / +7,6 | nein |
| MoFlow Student (aus D1) − SPDiff | Energy Score [cm] | +10,6 (+9,7 bis +11,4) | +8,4 / +11,2 | nein |
| Ego-MoFlow (20 Welten) − SPDiff | Energy Score [cm] | +3,5 (+2,1 bis +4,7) | +1,0 / +4,2 | nein |
| Ego-MoFlow (eine Welt) − SPDiff | Energy Score [cm] | +15,6 (+13,9 bis +17,1) | +13,3 / +16,2 | nein |
| **ADE gegen Social-GRU, nur Modelle mit einer Vorhersage** |  |  |  |  |
| Agenten-Policy 6 m (Seeds 42–46) − Social-GRU | ADE [cm] | +1,2 (+0,5 bis +2,3) | +2,0 / +1,1 | nein |
| Ego-MoFlow (eine Welt) − Social-GRU | ADE [cm] | +10,0 (+8,1 bis +11,8) | +6,4 / +10,9 | nein |
| **Kontakt gegen Agenten-Policy, nur Modelle ohne Kontaktregel** |  |  |  |  |
| Social-GRU − Agenten-Policy 6 m (Seeds 42–46) | Kontakt [Prozentpunkte] | +16,5 (+12,6 bis +21,0) | +18,4 / +16,0 | nein |
| SPDiff − Agenten-Policy 6 m (Seeds 42–46) | Kontakt [Prozentpunkte] | +34,6 (+28,4 bis +39,7) | +23,4 / +37,3 | nein |
| MoFlow Teacher D1 (Seeds 42, 43) − Agenten-Policy 6 m (Seeds 42–46) | Kontakt [Prozentpunkte] | +21,2 (+17,3 bis +24,1) | +13,3 / +23,1 | nein |
| MoFlow Student (aus D1) − Agenten-Policy 6 m (Seeds 42–46) | Kontakt [Prozentpunkte] | +16,7 (+12,8 bis +19,7) | +12,6 / +17,7 | nein |
| **Hinter der Wand gegen Agenten-Policy** |  |  |  |  |
| Social-GRU − Agenten-Policy 6 m (Seeds 42–46) | hinter der Wand [Prozentpunkte] | +0,41 (+0,12 bis +0,78) | +1,63 / +0,11 | nein |
| SPDiff − Agenten-Policy 6 m (Seeds 42–46) | hinter der Wand [Prozentpunkte] | +1,69 (+1,40 bis +2,01) | +3,84 / +1,17 | nein |
| MoFlow Teacher D1 (Seeds 42, 43) − Agenten-Policy 6 m (Seeds 42–46) | hinter der Wand [Prozentpunkte] | +0,77 (+0,48 bis +1,18) | +1,59 / +0,57 | nein |
| MoFlow Student (aus D1) − Agenten-Policy 6 m (Seeds 42–46) | hinter der Wand [Prozentpunkte] | +0,37 (+0,16 bis +0,69) | +1,15 / +0,19 | nein |
| Ego-MoFlow (20 Welten) − Agenten-Policy 6 m (Seeds 42–46) | hinter der Wand [Prozentpunkte] | +3,33 (+2,63 bis +4,06) | +5,16 / +2,89 | nein |
| Ego-MoFlow (eine Welt) − Agenten-Policy 6 m (Seeds 42–46) | hinter der Wand [Prozentpunkte] | +0,83 (+0,51 bis +1,29) | +2,09 / +0,53 | nein |
| **Feinabstimmung mit CAT-K gegen vorher, beide ohne Vorausschau** |  |  |  |  |
| CAT-K A ohne Vorausschau (20 Welten) − vor CAT-K (20 Welten) | Energy Score [cm] | −2,9 (−4,2 bis −1,8) | −4,7 / −2,5 | nein |
| CAT-K A ohne Vorausschau (20 Welten) − vor CAT-K (20 Welten) | ADE [cm] | −0,5 (−1,7 bis +0,6) | −2,9 / +0,1 | **ja** |
| CAT-K A ohne Vorausschau (20 Welten) − vor CAT-K (20 Welten) | Kontakt [Prozentpunkte] | +2,7 (+2,0 bis +3,4) | +0,8 / +3,2 | nein |
| CAT-K A ohne Vorausschau (20 Welten) − vor CAT-K (20 Welten) | hinter der Wand [Prozentpunkte] | +0,40 (+0,21 bis +0,62) | +0,66 / +0,33 | nein |
| CAT-K A ohne Vorausschau (eine Welt) − vor CAT-K (eine Welt) | ADE [cm] | −2,5 (−4,1 bis −1,0) | −4,9 / −1,9 | nein |
| CAT-K A ohne Vorausschau (eine Welt) − vor CAT-K (eine Welt) | Kontakt [Prozentpunkte] | +0,1 (−1,2 bis +1,5) | +0,6 / 0,0 | **ja** |
| CAT-K A ohne Vorausschau (eine Welt) − vor CAT-K (eine Welt) | hinter der Wand [Prozentpunkte] | +0,12 (−0,02 bis +0,31) | +0,21 / +0,10 | **ja** |

### Ergänzende Vergleiche

| Vergleich A − B | Maß | Unterschied | je Aufnahme | Null im Bereich |
|---|---|---|---|---|
| **Energy Score gegen Social-GRU** |  |  |  |  |
| MoFlow Teacher D1 (Seeds 42, 43) − Social-GRU | Energy Score [cm] | +1,6 (+0,6 bis +2,4) | −1,5 / +2,3 | nein |
| Ego-MoFlow (20 Welten) − Social-GRU | Energy Score [cm] | −2,1 (−3,6 bis −0,6) | −5,9 / −1,1 | nein |
| **SPDiff gegen MoFlow-Teacher** |  |  |  |  |
| SPDiff − MoFlow Teacher D1 (Seeds 42, 43) | Kontakt [Prozentpunkte] | +13,4 (+10,0 bis +16,5) | +10,1 / +14,2 | nein |
| SPDiff − MoFlow Teacher D1 (Seeds 42, 43) | hinter der Wand [Prozentpunkte] | +0,92 (+0,53 bis +1,29) | +2,25 / +0,60 | nein |
| **MoFlow-Student gegen Teacher** |  |  |  |  |
| MoFlow Student (aus D1) − MoFlow Teacher D1 (Seeds 42, 43) | Energy Score [cm] | +3,5 (+2,6 bis +4,1) | +3,0 / +3,6 | nein |
| MoFlow Student (aus D1) − MoFlow Teacher D1 (Seeds 42, 43) | ADE [cm] | −2,8 (−3,7 bis −2,2) | −2,6 / −2,9 | nein |
| MoFlow Student (aus D1) − MoFlow Teacher D1 (Seeds 42, 43) | Streuung [cm] | −12,6 (−13,3 bis −11,9) | −11,1 / −12,9 | nein |
| MoFlow Student (aus D1) − MoFlow Teacher D1 (Seeds 42, 43) | Kontakt [Prozentpunkte] | −4,5 (−6,2 bis −2,9) | −0,7 / −5,5 | nein |
| MoFlow Student (aus D1) − MoFlow Teacher D1 (Seeds 42, 43) | hinter der Wand [Prozentpunkte] | −0,39 (−0,58 bis −0,24) | −0,44 / −0,38 | nein |
| **MoFlow-Teacher D1 gegen D2a** |  |  |  |  |
| MoFlow Teacher D1 (Seeds 42, 43) − Vergleich: MoFlow Teacher D2a (Seed 42) | Energy Score [cm] | +1,0 (−0,3 bis +2,2) | +0,8 / +1,0 | **ja** |
| MoFlow Teacher D1 (Seeds 42, 43) − Vergleich: MoFlow Teacher D2a (Seed 42) | ADE [cm] | +1,8 (+0,5 bis +3,1) | +1,7 / +1,8 | nein |
| MoFlow Teacher D1 (Seeds 42, 43) − Vergleich: MoFlow Teacher D2a (Seed 42) | Kontakt [Prozentpunkte] | −3,6 (−5,6 bis −1,9) | −4,4 / −3,4 | nein |
| MoFlow Teacher D1 (Seeds 42, 43) − Vergleich: MoFlow Teacher D2a (Seed 42) | hinter der Wand [Prozentpunkte] | +0,25 (−0,09 bis +0,66) | +1,07 / +0,06 | **ja** |
| **Ego-MoFlow, 20 Welten gegen eine Welt** |  |  |  |  |
| Ego-MoFlow (20 Welten) − Ego-MoFlow (eine Welt) | hinter der Wand [Prozentpunkte] | +2,50 (+1,91 bis +3,08) | +3,07 / +2,37 | nein |
| **Kontakt von Ego-MoFlow gegen Agenten-Policy** |  |  |  |  |
| Ego-MoFlow (20 Welten) − Agenten-Policy 6 m (Seeds 42–46) | Kontakt [Prozentpunkte] | −3,5 (−6,3 bis −1,0) † | −11,7 / −1,5 | nein |
| Ego-MoFlow (eine Welt) − Agenten-Policy 6 m (Seeds 42–46) | Kontakt [Prozentpunkte] | −6,1 (−8,3 bis −4,2) † | −11,6 / −4,8 | nein |
| **Kontakt gegen die echten Bahnen** |  |  |  |  |
| Agenten-Policy 6 m (Seeds 42–46) − echte Bahnen | Kontakt [Prozentpunkte] | +13,7 (+10,1 bis +17,7) | +23,8 / +11,2 | nein |
| Ego-MoFlow (eine Welt) − echte Bahnen | Kontakt [Prozentpunkte] | +7,5 (+5,2 bis +10,0) † | +12,3 / +6,4 | nein |
| **Konstante Geschwindigkeit gegen das jeweilige Bezugsmodell** |  |  |  |  |
| konstante Geschwindigkeit − SPDiff | Energy Score [cm] | +36,6 (+35,0 bis +37,9) | +32,7 / +37,5 | nein |
| konstante Geschwindigkeit − Social-GRU | ADE [cm] | +31,0 (+29,0 bis +32,6) | +25,8 / +32,2 | nein |
| konstante Geschwindigkeit − Agenten-Policy 6 m (Seeds 42–46) | Kontakt [Prozentpunkte] | +47,3 (+39,0 bis +54,0) | +22,6 / +53,3 | nein |
| konstante Geschwindigkeit − Agenten-Policy 6 m (Seeds 42–46) | hinter der Wand [Prozentpunkte] | +21,62 (+19,88 bis +23,62) | +25,86 / +20,61 | nein |

† Ziel der Regel, kein unabhängiges Prüfmaß: Die Vorausschau wählt Vorschläge, die diese Kontaktgrenze einhalten. Das gilt auch für die Gegenbegegnungen, weil dort dieselbe Grenze zählt.

Mit gegen ohne Vorausschau zählt ebenfalls zu den Hauptvergleichen und steht wegen der eigenen Lesart im nächsten Abschnitt.

## Gepaarte Unterschiede: mit gegen ohne Vorausschau

Derselbe Generator, dieselbe Zahl der Welten, dieselben Personen und Bootstrap-Ziehungen; Unterschied = mit Vorausschau minus ohne. Vergleich und Lesart standen am 11.12. vor dem ersten Lauf fest (`docs/Orakel_Vorabfestlegung_2026-12-11.md`). Die Festlegung vom 21.12. (`docs/Ego_MoFlow_Festlegung_2026-12-21.md`) übernimmt sie, nennt bei der Wand aber einen Unterschied statt eines Anteils; deshalb stehen beide Lesarten da.

| Vergleich | Energy Score [cm] | ADE, K = 1 [cm] | Streuung [cm] | Kontakt [Prozentpunkte] | Gegenbegegnungen mit Kontakt [Prozentpunkte] | hinter der Wand [Prozentpunkte] | Tempo relativ zum echten |
|---|---|---|---|---|---|---|---|
| Ego-MoFlow (20 Welten) − CAT-K A ohne Vorausschau (20 Welten) | −0,1 (−0,4 bis +0,4) | −3,0 (−3,6 bis −2,2) | −5,9 (−6,8 bis −4,7) | −52,2 (−55,1 bis −48,1) † | −20,4 (−22,1 bis −18,7) † | +1,56 (+1,15 bis +1,95) | −0,02 (−0,03 bis −0,01) |
| Ego-MoFlow (eine Welt) − CAT-K A ohne Vorausschau (eine Welt) | −0,7 (−1,5 bis 0,0) | −0,7 (−1,5 bis 0,0) | – | −36,7 (−40,8 bis −33,0) † | −19,7 (−22,7 bis −16,0) † | +0,44 (+0,28 bis +0,64) | −0,02 (−0,03 bis −0,01) |

† Ziel der Regel, kein unabhängiges Prüfmaß: Die Vorausschau wählt Vorschläge, die diese Kontaktgrenze einhalten. Das gilt auch für die Gegenbegegnungen, weil dort dieselbe Grenze zählt.

- **Ego-MoFlow (20 Welten) − CAT-K A ohne Vorausschau (20 Welten):** Energy Score gleich gut (Grenze ±1 cm); ADE nicht auffällig (ab +3 cm); Wand mit 3,38 % auffällig nach der Marke vom 24.12. (über 1 %, bis 4,00 m); mit dem früheren Bereich bis 4,25 m sind es 4,31 %, auffällig nach der Lesart vom 11.12. (über 2 %) und nicht auffällig nach der vom 21.12. (ab +2 Prozentpunkten, hier +1,82 (+1,36 bis +2,27)).
- **Ego-MoFlow (eine Welt) − CAT-K A ohne Vorausschau (eine Welt):** Energy Score gleich gut (Grenze ±1 cm); ADE nicht auffällig (ab +3 cm); Wand mit 0,87 % nicht auffällig nach der Marke vom 24.12. (über 1 %, bis 4,00 m); mit dem früheren Bereich bis 4,25 m sind es 1,24 %, nicht auffällig nach der Lesart vom 11.12. (über 2 %) und nicht auffällig nach der vom 21.12. (ab +2 Prozentpunkten, hier +0,58 (+0,35 bis +0,86)).

## Vorgehen

- **Szenen:** 349 val-Szenen aus 2 Aufnahmen, unverändert; die Szenen liegen 0,4 s auseinander und überlappen fast ganz. Gleiche Modelle, Checkpoints und Zufallszahlen wie in der Ausdünnung bei 0 % (Modell-Seed 42 + Szenenindex); Pfade und SHA-256 werden vor dem Rechnen geprüft.
- **Wer zählt:** die Kohorte von Messung A (10072 Personeneinträge: volle echte Zukunft, zwei gültige letzte Punkte), wie in allen Abschlussrechnungen. Kontakt zählt unter diesen Personen.
- **K = 1 und K = 20:** Jede Zukunft ist einzeln gespeichert. K = 1 ist das Mittel über die Zukünfte; Teacher, Student und SPDiff ordnen ihre Zukünfte nicht nach Wahrscheinlichkeit, jede ist eine gleichberechtigte Ziehung. Social-GRU, Agenten-Policy und konstante Geschwindigkeit haben nur eine.
- **Bereich in Klammern:** 95 % aus 2000 Bootstrap-Ziehungen über Zeitblöcke von 8 s (18 Blöcke), je Aufnahme getrennt gezogen. Benachbarte Blöcke teilen Personen; der Bereich ist eher zu schmal.
- **Mehrere Seeds:** Teacher D1 (42, 43) und Agenten-Policy (42–46) stehen als Mittel ihrer Seeds; die Spanne der Seeds steht unten. Student, SPDiff, Social-GRU, Ego-MoFlow und D2a haben je einen Seed.
- **Ego-MoFlow:** Jede Person wählt in jedem Schritt einen von 20 Vorschlägen, dann gehen alle gleichzeitig (Closed-Loop, 12 Schritte). Mit Vorausschau zählen unter den 15 zentralsten Vorschlägen nur die, die über 2 s mindestens die Kontaktgrenze Abstand zu allen anderen halten; bei einer Welt gilt der zentralste davon, bei 20 Welten wird zufällig unter ihnen gezogen. Hält keiner die Grenze ein, gilt der mit dem größten Abstand. Ohne Vorausschau gilt bei einer Welt der zentralste Vorschlag (Medoid), bei 20 Welten wird zufällig unter den 15 zentralsten gezogen. „Vor CAT-K“ ist der Student vor der Feinabstimmung, „CAT-K B“ die Feinabstimmung ohne Formanker.
- **Vergleichszeile D2a:** kein Endmodell (Entscheidung E2, `AUSWAHLREGEL_E2.md`); sie zeigt, was die Vorab-Regel gewählt hätte. Aus test wird nichts nachgewählt.

## Einzelne Seeds und Spanne

Spanne: kleinster bis größter Seed.

### Genauigkeit

| Modell | ADE, K = 1 [m] | FDE, K = 1 [m] | minADE, K = 20 [m] | minFDE, K = 20 [m] |
|---|---|---|---|---|
| teacher_d1_s42 | 0,394 | 0,761 | 0,257 | 0,457 |
| teacher_d1_s43 | 0,397 | 0,763 | 0,259 | 0,459 |
| Spanne MoFlow Teacher D1 (Seeds 42, 43) | 0,394–0,397 | 0,761–0,763 | 0,257–0,259 | 0,457–0,459 |
| agent_s42 | 0,313 | 0,621 | – | – |
| agent_s43 | 0,307 | 0,612 | – | – |
| agent_s44 | 0,315 | 0,630 | – | – |
| agent_s45 | 0,307 | 0,614 | – | – |
| agent_s46 | 0,309 | 0,619 | – | – |
| Spanne Agenten-Policy 6 m (Seeds 42–46) | 0,307–0,315 | 0,612–0,630 | – | – |

### Bandbreite

| Modell | Energy Score [m] | Streuung der Zukünfte [m] | Streuung/ADE |
|---|---|---|---|
| teacher_d1_s42 | 0,313 | 0,163 | 0,41 |
| teacher_d1_s43 | 0,314 | 0,165 | 0,41 |
| Spanne MoFlow Teacher D1 (Seeds 42, 43) | 0,313–0,314 | 0,163–0,165 | 0,41–0,41 |
| agent_s42 | 0,313 | – | – |
| agent_s43 | 0,307 | – | – |
| agent_s44 | 0,315 | – | – |
| agent_s45 | 0,307 | – | – |
| agent_s46 | 0,309 | – | – |
| Spanne Agenten-Policy 6 m (Seeds 42–46) | 0,307–0,315 | – | – |

### Verhalten

| Modell | Kontakt [%] | Gegenbegegnungen mit Kontakt [%] | hinter der Wand [%] | Tempo relativ zum beobachteten (Median) | Tempo relativ zum echten (Median) |
|---|---|---|---|---|---|
| teacher_d1_s42 | 38,7 | 16,0 | 0,66 | 1,00 | 0,99 |
| teacher_d1_s43 | 38,7 | 14,2 | 0,96 | 1,00 | 0,99 |
| Spanne MoFlow Teacher D1 (Seeds 42, 43) | 38,7–38,7 | 14,2–16,0 | 0,66–0,96 | 1,00–1,00 | 0,99–0,99 |
| agent_s42 | 18,9 | 7,2 | 0,04 | 0,98 | 0,97 |
| agent_s43 | 15,0 | 4,7 | 0,05 | 0,99 | 0,97 |
| agent_s44 | 20,5 | 7,4 | 0,04 | 0,98 | 0,97 |
| agent_s45 | 14,4 | 4,3 | 0,03 | 0,98 | 0,96 |
| agent_s46 | 18,7 | 7,1 | 0,05 | 0,98 | 0,97 |
| Spanne Agenten-Policy 6 m (Seeds 42–46) | 14,4–20,5 | 4,3–7,4 | 0,03–0,05 | 0,98–0,99 | 0,96–0,97 |

## Aufnahmen getrennt

### Genauigkeit

| Aufnahme | Quelle | ADE, K = 1 [m] | FDE, K = 1 [m] | minADE, K = 20 [m] | minFDE, K = 20 [m] |
|---|---|---|---|---|---|
| bot-300-065-065 | konstante Geschwindigkeit | 0,594 (0,573–0,618) | 1,240 (1,179–1,326) | – | – |
| bot-300-065-065 | MoFlow Student (aus D1) | 0,370 (0,351–0,388) | 0,709 (0,645–0,769) | 0,329 (0,312–0,346) | 0,608 (0,551–0,663) |
| bot-300-065-065 | MoFlow Teacher D1 (Seeds 42, 43) | 0,396 (0,382–0,410) | 0,759 (0,707–0,815) | 0,270 (0,254–0,291) | 0,477 (0,419–0,548) |
| bot-300-065-065 | SPDiff | 0,405 (0,385–0,423) | 0,755 (0,705–0,807) | 0,204 (0,197–0,211) | 0,296 (0,278–0,313) |
| bot-300-065-065 | Social-GRU | 0,335 (0,318–0,350) | 0,633 (0,580–0,684) | – | – |
| bot-300-065-065 | Agenten-Policy 6 m (Seeds 42–46) | 0,355 (0,328–0,382) | 0,713 (0,651–0,776) | – | – |
| bot-300-065-065 | Ego-MoFlow (20 Welten) | 0,471 (0,449–0,489) | 0,889 (0,822–0,953) | 0,208 (0,198–0,216) | 0,274 (0,237–0,310) |
| bot-300-065-065 | Ego-MoFlow (eine Welt) | 0,399 (0,376–0,420) | 0,761 (0,682–0,846) | – | – |
| bot-300-065-065 | CAT-K A ohne Vorausschau (20 Welten) | 0,481 (0,462–0,496) | 0,898 (0,833–0,961) | 0,204 (0,193–0,213) | 0,261 (0,221–0,302) |
| bot-300-065-065 | CAT-K A ohne Vorausschau (eine Welt) | 0,389 (0,370–0,406) | 0,734 (0,663–0,803) | – | – |
| bot-300-065-065 | vor CAT-K (20 Welten) | 0,511 (0,490–0,531) | 1,029 (0,938–1,122) | 0,240 (0,225–0,257) | 0,393 (0,328–0,469) |
| bot-300-065-065 | vor CAT-K (eine Welt) | 0,438 (0,408–0,469) | 0,928 (0,811–1,046) | – | – |
| bot-300-065-065 | CAT-K B (20 Welten) | 0,535 (0,505–0,557) | 0,998 (0,931–1,042) | 0,204 (0,195–0,211) | 0,240 (0,225–0,254) |
| bot-300-065-065 | CAT-K B (eine Welt) | 0,438 (0,405–0,468) | 0,853 (0,761–0,954) | – | – |
| bot-300-065-065 | Vergleich: MoFlow Teacher D2a (Seed 42) | 0,379 (0,362–0,395) | 0,705 (0,643–0,767) | 0,270 (0,255–0,290) | 0,472 (0,412–0,541) |
| bot-360-120-120 | konstante Geschwindigkeit | 0,611 (0,586–0,637) | 1,234 (1,175–1,300) | – | – |
| bot-360-120-120 | MoFlow Student (aus D1) | 0,367 (0,346–0,392) | 0,715 (0,675–0,767) | 0,326 (0,309–0,349) | 0,615 (0,580–0,659) |
| bot-360-120-120 | MoFlow Teacher D1 (Seeds 42, 43) | 0,395 (0,373–0,421) | 0,762 (0,716–0,813) | 0,256 (0,240–0,273) | 0,454 (0,425–0,483) |
| bot-360-120-120 | SPDiff | 0,359 (0,337–0,386) | 0,677 (0,635–0,727) | 0,185 (0,172–0,199) | 0,286 (0,263–0,315) |
| bot-360-120-120 | Social-GRU | 0,289 (0,269–0,311) | 0,539 (0,496–0,585) | – | – |
| bot-360-120-120 | Agenten-Policy 6 m (Seeds 42–46) | 0,300 (0,279–0,329) | 0,596 (0,551–0,662) | – | – |
| bot-360-120-120 | Ego-MoFlow (20 Welten) | 0,456 (0,430–0,488) | 0,867 (0,816–0,935) | 0,209 (0,192–0,228) | 0,307 (0,273–0,347) |
| bot-360-120-120 | Ego-MoFlow (eine Welt) | 0,398 (0,373–0,426) | 0,768 (0,715–0,830) | – | – |
| bot-360-120-120 | CAT-K A ohne Vorausschau (20 Welten) | 0,491 (0,468–0,517) | 0,916 (0,874–0,964) | 0,205 (0,192–0,222) | 0,289 (0,263–0,319) |
| bot-360-120-120 | CAT-K A ohne Vorausschau (eine Welt) | 0,410 (0,382–0,437) | 0,792 (0,734–0,848) | – | – |
| bot-360-120-120 | vor CAT-K (20 Welten) | 0,490 (0,465–0,525) | 0,930 (0,869–1,021) | 0,226 (0,208–0,251) | 0,357 (0,311–0,421) |
| bot-360-120-120 | vor CAT-K (eine Welt) | 0,428 (0,401–0,466) | 0,838 (0,770–0,941) | – | – |
| bot-360-120-120 | CAT-K B (20 Welten) | 0,554 (0,532–0,579) | 1,037 (0,996–1,084) | 0,210 (0,199–0,225) | 0,262 (0,242–0,288) |
| bot-360-120-120 | CAT-K B (eine Welt) | 0,416 (0,395–0,440) | 0,809 (0,762–0,854) | – | – |
| bot-360-120-120 | Vergleich: MoFlow Teacher D2a (Seed 42) | 0,377 (0,348–0,415) | 0,725 (0,674–0,792) | 0,251 (0,229–0,276) | 0,449 (0,415–0,492) |

### Bandbreite

| Aufnahme | Quelle | Energy Score [m] | Streuung der Zukünfte [m] | Streuung/ADE |
|---|---|---|---|---|
| bot-300-065-065 | konstante Geschwindigkeit | 0,594 (0,573–0,618) | – | – |
| bot-300-065-065 | MoFlow Student (aus D1) | 0,350 (0,332–0,368) | 0,040 (0,038–0,042) | 0,11 (0,10–0,11) |
| bot-300-065-065 | MoFlow Teacher D1 (Seeds 42, 43) | 0,320 (0,306–0,339) | 0,151 (0,138–0,161) | 0,38 (0,34–0,41) |
| bot-300-065-065 | SPDiff | 0,266 (0,256–0,277) | 0,277 (0,256–0,294) | 0,68 (0,66–0,70) |
| bot-300-065-065 | Social-GRU | 0,335 (0,318–0,350) | – | – |
| bot-300-065-065 | Agenten-Policy 6 m (Seeds 42–46) | 0,355 (0,328–0,382) | – | – |
| bot-300-065-065 | Ego-MoFlow (20 Welten) | 0,276 (0,258–0,291) | 0,390 (0,375–0,402) | 0,83 (0,80–0,86) |
| bot-300-065-065 | Ego-MoFlow (eine Welt) | 0,399 (0,376–0,420) | – | – |
| bot-300-065-065 | CAT-K A ohne Vorausschau (20 Welten) | 0,270 (0,255–0,283) | 0,422 (0,404–0,435) | 0,88 (0,85–0,91) |
| bot-300-065-065 | CAT-K A ohne Vorausschau (eine Welt) | 0,389 (0,370–0,406) | – | – |
| bot-300-065-065 | vor CAT-K (20 Welten) | 0,317 (0,296–0,339) | 0,388 (0,377–0,397) | 0,76 (0,72–0,79) |
| bot-300-065-065 | vor CAT-K (eine Welt) | 0,438 (0,408–0,469) | – | – |
| bot-300-065-065 | CAT-K B (20 Welten) | 0,266 (0,255–0,277) | 0,538 (0,494–0,568) | 1,01 (0,97–1,03) |
| bot-300-065-065 | CAT-K B (eine Welt) | 0,438 (0,405–0,468) | – | – |
| bot-300-065-065 | Vergleich: MoFlow Teacher D2a (Seed 42) | 0,313 (0,297–0,331) | 0,133 (0,120–0,144) | 0,35 (0,31–0,38) |
| bot-360-120-120 | konstante Geschwindigkeit | 0,611 (0,586–0,637) | – | – |
| bot-360-120-120 | MoFlow Student (aus D1) | 0,348 (0,329–0,372) | 0,038 (0,034–0,042) | 0,10 (0,10–0,11) |
| bot-360-120-120 | MoFlow Teacher D1 (Seeds 42, 43) | 0,312 (0,294–0,333) | 0,167 (0,157–0,179) | 0,42 (0,41–0,43) |
| bot-360-120-120 | SPDiff | 0,236 (0,219–0,256) | 0,246 (0,231–0,264) | 0,69 (0,65–0,71) |
| bot-360-120-120 | Social-GRU | 0,289 (0,269–0,311) | – | – |
| bot-360-120-120 | Agenten-Policy 6 m (Seeds 42–46) | 0,300 (0,279–0,329) | – | – |
| bot-360-120-120 | Ego-MoFlow (20 Welten) | 0,278 (0,256–0,302) | 0,357 (0,342–0,375) | 0,78 (0,76–0,81) |
| bot-360-120-120 | Ego-MoFlow (eine Welt) | 0,398 (0,373–0,426) | – | – |
| bot-360-120-120 | CAT-K A ohne Vorausschau (20 Welten) | 0,280 (0,260–0,302) | 0,423 (0,411–0,433) | 0,86 (0,83–0,89) |
| bot-360-120-120 | CAT-K A ohne Vorausschau (eine Welt) | 0,410 (0,382–0,437) | – | – |
| bot-360-120-120 | vor CAT-K (20 Welten) | 0,305 (0,280–0,338) | 0,371 (0,363–0,379) | 0,76 (0,71–0,80) |
| bot-360-120-120 | vor CAT-K (eine Welt) | 0,428 (0,401–0,466) | – | – |
| bot-360-120-120 | CAT-K B (20 Welten) | 0,269 (0,253–0,289) | 0,569 (0,547–0,587) | 1,03 (0,99–1,06) |
| bot-360-120-120 | CAT-K B (eine Welt) | 0,416 (0,395–0,440) | – | – |
| bot-360-120-120 | Vergleich: MoFlow Teacher D2a (Seed 42) | 0,302 (0,276–0,334) | 0,150 (0,140–0,164) | 0,40 (0,38–0,41) |

### Verhalten

| Aufnahme | Quelle | Kontakt [%] | Gegenbegegnungen mit Kontakt [%] | hinter der Wand [%] | Tempo relativ zum beobachteten (Median) | Tempo relativ zum echten (Median) |
|---|---|---|---|---|---|---|
| bot-300-065-065 | echte Bahnen | 0,9 (0,0–3,1) | 0,6 (0,0–2,1) | 0,00 (0,00–0,00) | 1,00 (0,98–1,02) | – |
| bot-300-065-065 | konstante Geschwindigkeit | 47,4 (35,5–56,8) | 26,1 (23,2–30,5) | 25,92 (22,09–30,03) | 1,01 (1,00–1,02) | 1,01 (1,00–1,02) |
| bot-300-065-065 | MoFlow Student (aus D1) | 37,3 (25,3–47,4) | 24,7 (18,5–29,6) | 1,21 (0,38–2,36) | 0,98 (0,95–1,00) | 0,98 (0,97–0,99) |
| bot-300-065-065 | MoFlow Teacher D1 (Seeds 42, 43) | 38,0 (25,8–47,7) | 24,7 (20,4–28,7) | 1,65 (0,90–2,69) | 0,98 (0,95–1,00) | 0,98 (0,96–0,99) |
| bot-300-065-065 | SPDiff | 48,2 (34,1–59,7) | 27,7 (24,3–32,5) | 3,90 (3,35–4,41) | 1,00 (0,98–1,01) | 1,00 (0,99–1,01) |
| bot-300-065-065 | Social-GRU | 43,1 (29,3–55,2) | 29,5 (26,1–35,1) | 1,69 (0,48–3,14) | 0,97 (0,96–0,98) | 0,97 (0,97–0,98) |
| bot-300-065-065 | Agenten-Policy 6 m (Seeds 42–46) | 24,8 (16,5–32,4) | 15,4 (13,7–17,9) | 0,06 (0,00–0,16) | 0,96 (0,94–0,97) | 0,96 (0,95–0,97) |
| bot-300-065-065 | Ego-MoFlow (20 Welten) | 13,1 (9,1–16,2) † | 6,4 (5,7–7,5) † | 5,23 (4,24–6,61) | 0,99 (0,97–1,00) | 0,99 (0,98–1,01) |
| bot-300-065-065 | Ego-MoFlow (eine Welt) | 13,2 (8,6–17,4) † | 7,1 (5,4–9,2) † | 2,16 (0,90–4,16) | 0,98 (0,96–1,00) | 0,99 (0,97–1,01) |
| bot-300-065-065 | CAT-K A ohne Vorausschau (20 Welten) | 56,0 (43,7–65,6) | 29,7 (26,8–32,9) | 3,48 (2,74–4,57) | 0,98 (0,97–1,00) | 0,99 (0,97–1,00) |
| bot-300-065-065 | CAT-K A ohne Vorausschau (eine Welt) | 48,4 (36,8–57,4) | 27,8 (22,4–32,8) | 1,28 (0,33–2,74) | 0,97 (0,96–1,00) | 0,99 (0,97–1,00) |
| bot-300-065-065 | vor CAT-K (20 Welten) | 55,2 (42,3–65,6) | 32,1 (29,1–35,2) | 2,82 (2,13–3,92) | 0,93 (0,92–0,95) | 0,94 (0,91–0,97) |
| bot-300-065-065 | vor CAT-K (eine Welt) | 47,8 (36,3–56,4) | 28,7 (22,5–34,1) | 1,08 (0,27–2,55) | 0,93 (0,92–0,95) | 0,94 (0,91–0,98) |
| bot-300-065-065 | CAT-K B (20 Welten) | 58,7 (46,4–67,3) | 28,3 (26,1–31,2) | 7,41 (6,52–8,36) | 0,99 (0,97–1,01) | 0,99 (0,98–1,01) |
| bot-300-065-065 | CAT-K B (eine Welt) | 53,0 (38,9–63,8) | 24,8 (19,7–30,1) | 0,98 (0,30–2,04) | 1,02 (1,00–1,04) | 1,03 (1,01–1,05) |
| bot-300-065-065 | Vergleich: MoFlow Teacher D2a (Seed 42) | 42,5 (29,6–52,5) | 28,2 (23,3–31,8) | 0,58 (0,25–0,93) | 0,98 (0,97–1,01) | 0,98 (0,97–1,00) |
| bot-360-120-120 | echte Bahnen | 4,5 (2,8–6,1) | 0,4 (0,1–0,7) | 0,00 (0,00–0,00) | 1,03 (0,96–1,13) | – |
| bot-360-120-120 | konstante Geschwindigkeit | 69,0 (60,7–74,8) | 20,9 (20,3–21,7) | 20,64 (18,78–22,80) | 1,01 (0,99–1,04) | 0,98 (0,93–1,02) |
| bot-360-120-120 | MoFlow Student (aus D1) | 33,4 (29,1–37,9) | 15,2 (13,9–17,2) | 0,23 (0,08–0,49) | 1,00 (0,95–1,09) | 0,99 (0,95–1,02) |
| bot-360-120-120 | MoFlow Teacher D1 (Seeds 42, 43) | 38,9 (34,3–42,9) | 13,8 (12,6–15,9) | 0,61 (0,33–1,04) | 1,01 (0,96–1,10) | 0,99 (0,95–1,03) |
| bot-360-120-120 | SPDiff | 53,1 (45,7–60,0) | 21,9 (20,6–24,1) | 1,21 (0,97–1,47) | 1,04 (0,99–1,12) | 1,01 (0,99–1,03) |
| bot-360-120-120 | Social-GRU | 31,8 (25,5–39,4) | 16,0 (13,0–19,8) | 0,15 (0,01–0,36) | 0,99 (0,94–1,08) | 0,97 (0,96–0,98) |
| bot-360-120-120 | Agenten-Policy 6 m (Seeds 42–46) | 15,7 (12,9–18,8) | 4,9 (3,8–7,2) | 0,04 (0,01–0,08) | 0,99 (0,93–1,10) | 0,97 (0,95–0,99) |
| bot-360-120-120 | Ego-MoFlow (20 Welten) | 14,2 (12,2–16,7) † | 4,5 (3,7–5,3) † | 2,93 (2,15–3,71) | 1,00 (0,95–1,08) | 0,98 (0,94–1,02) |
| bot-360-120-120 | Ego-MoFlow (eine Welt) | 10,9 (8,8–13,7) † | 4,7 (3,9–5,6) † | 0,57 (0,34–0,88) | 1,01 (0,95–1,10) | 0,99 (0,97–1,02) |
| bot-360-120-120 | CAT-K A ohne Vorausschau (20 Welten) | 68,6 (62,7–72,6) | 24,5 (21,8–26,9) | 1,42 (1,06–1,85) | 1,03 (0,98–1,12) | 1,01 (0,98–1,04) |
| bot-360-120-120 | CAT-K A ohne Vorausschau (eine Welt) | 48,0 (42,0–55,2) | 24,2 (19,3–28,1) | 0,23 (0,07–0,54) | 1,05 (0,98–1,16) | 1,03 (1,00–1,06) |
| bot-360-120-120 | vor CAT-K (20 Welten) | 65,5 (59,6–69,8) | 26,8 (23,7–29,8) | 1,09 (0,86–1,32) | 0,97 (0,92–1,04) | 0,95 (0,91–0,98) |
| bot-360-120-120 | vor CAT-K (eine Welt) | 48,0 (41,2–55,6) | 27,6 (22,3–32,0) | 0,14 (0,03–0,29) | 0,99 (0,92–1,08) | 0,96 (0,93–0,99) |
| bot-360-120-120 | CAT-K B (20 Welten) | 74,6 (67,9–78,8) | 23,2 (21,9–24,6) | 4,44 (3,46–5,55) | 1,05 (0,98–1,15) | 1,02 (1,00–1,05) |
| bot-360-120-120 | CAT-K B (eine Welt) | 49,9 (40,2–58,1) | 25,1 (21,7–28,8) | 1,00 (0,37–1,71) | 0,96 (0,91–1,03) | 0,94 (0,92–0,97) |
| bot-360-120-120 | Vergleich: MoFlow Teacher D2a (Seed 42) | 42,3 (37,5–46,4) | 15,6 (13,3–18,5) | 0,55 (0,24–0,94) | 1,01 (0,96–1,10) | 0,99 (0,96–1,02) |

### Seitenwahl

| Aufnahme | Quelle | Kontakt [%] | ohne Kontakt, keine Passage [%] | ohne Kontakt, rechts vorbei [%] | ohne Kontakt, links vorbei [%] | kontaktfreie Passagen (Nenner) [%] | rechts unter den kontaktfreien Passagen [%] | gleiche Seite wie echt [%] |
|---|---|---|---|---|---|---|---|---|
| bot-300-065-065 | echte Bahnen | 0,6 (0,0–2,1) | 0,0 (0,0–0,0) | 56,3 (51,5–60,5) | 43,1 (39,0–48,1) | 99,4 (97,9–100,0) | 56,7 (51,7–60,8) | – |
| bot-300-065-065 | konstante Geschwindigkeit | 26,1 (23,2–30,5) | 0,3 (0,0–1,0) | 39,3 (34,1–43,0) | 34,2 (30,9–37,8) | 73,5 (69,4–76,1) | 53,5 (47,7–57,6) | 83,8 (80,5–87,2) |
| bot-300-065-065 | MoFlow Student (aus D1) | 24,7 (18,5–29,6) | 0,0 (0,0–0,0) | 41,3 (35,6–48,8) | 34,0 (27,6–41,6) | 75,3 (70,4–81,5) | 54,9 (47,0–63,4) | 91,1 (86,4–95,5) |
| bot-300-065-065 | MoFlow Teacher D1 (Seeds 42, 43) | 24,7 (20,4–28,7) | 0,0 (0,0–0,1) | 40,4 (34,2–47,3) | 34,9 (28,2–43,0) | 75,2 (71,3–79,6) | 53,7 (44,4–62,3) | 90,3 (87,3–93,4) |
| bot-300-065-065 | SPDiff | 27,7 (24,3–32,5) | 0,0 (0,0–0,0) | 41,9 (35,8–46,2) | 30,4 (27,1–34,4) | 72,3 (67,5–75,7) | 58,0 (51,5–62,1) | 89,3 (84,2–92,7) |
| bot-300-065-065 | Social-GRU | 29,5 (26,1–35,1) | 0,0 (0,0–0,0) | 40,5 (34,6–44,9) | 30,1 (24,6–36,2) | 70,5 (64,9–73,9) | 57,4 (49,3–63,0) | 94,8 (91,0–97,8) |
| bot-300-065-065 | Agenten-Policy 6 m (Seeds 42–46) | 15,4 (13,7–17,9) | 0,2 (0,0–0,7) | 44,5 (38,9–49,2) | 39,8 (35,3–46,5) | 84,3 (81,6–86,3) | 52,8 (45,6–58,1) | 90,9 (87,0–93,6) |
| bot-300-065-065 | Ego-MoFlow (20 Welten) | 6,4 (5,7–7,5) † | 0,2 (0,0–0,4) | 52,6 (44,8–58,6) | 40,7 (35,0–48,7) | 93,3 (92,4–94,0) | 56,3 (48,0–62,5) | 86,6 (82,5–89,5) |
| bot-300-065-065 | Ego-MoFlow (eine Welt) | 7,1 (5,4–9,2) † | 0,1 (0,0–0,2) | 54,8 (47,1–61,3) | 38,0 (31,7–46,6) | 92,8 (90,7–94,5) | 59,0 (50,3–65,9) | 88,7 (84,4–91,6) |
| bot-300-065-065 | CAT-K A ohne Vorausschau (20 Welten) | 29,7 (26,8–32,9) | 0,2 (0,0–0,3) | 41,2 (34,1–47,9) | 28,9 (23,5–35,0) | 70,1 (67,0–72,9) | 58,7 (49,3–66,8) | 89,0 (84,6–92,4) |
| bot-300-065-065 | CAT-K A ohne Vorausschau (eine Welt) | 27,8 (22,4–32,8) | 0,1 (0,0–0,2) | 51,0 (41,8–58,8) | 21,1 (16,2–26,2) | 72,2 (67,2–77,4) | 70,7 (61,6–77,6) | 91,6 (87,2–95,2) |
| bot-300-065-065 | vor CAT-K (20 Welten) | 32,1 (29,1–35,2) | 0,7 (0,2–1,0) | 38,1 (30,3–45,6) | 29,2 (23,3–36,1) | 67,3 (64,3–70,0) | 56,6 (45,8–66,1) | 90,9 (87,4–93,7) |
| bot-300-065-065 | vor CAT-K (eine Welt) | 28,7 (22,5–34,1) | 0,5 (0,1–0,9) | 48,2 (37,7–58,0) | 22,5 (16,9–29,0) | 70,8 (65,9–76,5) | 68,2 (56,6–76,9) | 93,0 (90,3–95,9) |
| bot-300-065-065 | CAT-K B (20 Welten) | 28,3 (26,1–31,2) | 0,3 (0,0–0,5) | 40,8 (34,4–46,0) | 30,6 (26,4–35,8) | 71,4 (68,7–73,4) | 57,1 (49,1–63,4) | 82,8 (78,6–86,4) |
| bot-300-065-065 | CAT-K B (eine Welt) | 24,8 (19,7–30,1) | 0,1 (0,0–0,2) | 51,7 (43,6–60,4) | 23,4 (18,8–28,2) | 75,1 (69,9–80,1) | 68,8 (60,9–76,1) | 86,9 (82,8–90,8) |
| bot-300-065-065 | Vergleich: MoFlow Teacher D2a (Seed 42) | 28,2 (23,3–31,8) | 0,0 (0,0–0,0) | 40,5 (33,9–47,4) | 31,3 (24,5–37,9) | 71,8 (68,2–76,7) | 56,4 (47,2–65,4) | 91,6 (88,0–94,6) |
| bot-360-120-120 | echte Bahnen | 0,4 (0,1–0,7) | 17,7 (9,9–22,2) | 40,3 (29,5–51,4) | 41,5 (30,1–54,3) | 81,8 (77,3–89,8) | 49,3 (35,6–62,7) | – |
| bot-360-120-120 | konstante Geschwindigkeit | 20,9 (20,3–21,7) | 11,3 (7,2–13,8) | 34,9 (29,1–40,5) | 32,9 (27,1–40,2) | 67,8 (65,3–72,0) | 51,5 (42,3–59,5) | 80,4 (78,6–82,4) |
| bot-360-120-120 | MoFlow Student (aus D1) | 15,2 (13,9–17,2) | 16,4 (9,1–20,4) | 38,8 (34,4–43,7) | 29,6 (23,9–37,5) | 68,4 (64,9–74,7) | 56,7 (48,5–64,0) | 86,4 (81,7–91,2) |
| bot-360-120-120 | MoFlow Teacher D1 (Seeds 42, 43) | 13,8 (12,6–15,9) | 15,5 (8,4–19,6) | 39,1 (34,1–44,6) | 31,6 (24,6–39,9) | 70,7 (67,1–76,5) | 55,3 (46,4–64,0) | 85,0 (80,0–90,2) |
| bot-360-120-120 | SPDiff | 21,9 (20,6–24,1) | 13,6 (7,0–17,3) | 34,2 (25,9–43,1) | 30,4 (21,6–40,5) | 64,6 (61,4–70,1) | 52,9 (39,3–66,2) | 89,5 (85,9–92,1) |
| bot-360-120-120 | Social-GRU | 16,0 (13,0–19,8) | 17,1 (8,7–21,8) | 33,6 (25,2–42,3) | 33,3 (23,6–44,9) | 66,9 (63,5–73,2) | 50,2 (36,4–63,9) | 93,1 (91,1–94,8) |
| bot-360-120-120 | Agenten-Policy 6 m (Seeds 42–46) | 4,9 (3,8–7,2) | 21,5 (12,1–26,3) | 39,7 (30,6–49,5) | 33,9 (23,1–46,5) | 73,6 (69,6–80,8) | 53,9 (39,9–67,7) | 90,6 (87,8–93,7) |
| bot-360-120-120 | Ego-MoFlow (20 Welten) | 4,5 (3,7–5,3) † | 22,7 (13,6–30,4) | 39,2 (33,5–45,3) | 33,5 (23,4–45,2) | 72,8 (65,8–81,4) | 53,9 (43,2–65,3) | 85,9 (82,0–89,8) |
| bot-360-120-120 | Ego-MoFlow (eine Welt) | 4,7 (3,9–5,6) † | 21,0 (12,1–28,2) | 40,5 (34,3–48,4) | 33,8 (23,4–45,7) | 74,3 (67,7–83,0) | 54,5 (43,4–66,8) | 86,6 (82,9–90,2) |
| bot-360-120-120 | CAT-K A ohne Vorausschau (20 Welten) | 24,5 (21,8–26,9) | 16,3 (8,8–23,3) | 32,1 (28,6–36,0) | 27,0 (19,9–35,8) | 59,2 (54,1–66,3) | 54,3 (44,9–63,5) | 85,6 (81,3–89,6) |
| bot-360-120-120 | CAT-K A ohne Vorausschau (eine Welt) | 24,2 (19,3–28,1) | 13,5 (6,8–19,5) | 40,3 (35,3–46,0) | 22,0 (15,2–30,3) | 62,3 (59,4–68,0) | 64,7 (54,2–74,9) | 88,0 (81,8–92,9) |
| bot-360-120-120 | vor CAT-K (20 Welten) | 26,8 (23,7–29,8) | 20,7 (12,8–27,7) | 28,5 (26,5–31,5) | 24,0 (18,4–30,9) | 52,5 (47,9–59,3) | 54,3 (47,0–62,0) | 85,7 (82,0–89,1) |
| bot-360-120-120 | vor CAT-K (eine Welt) | 27,6 (22,3–32,0) | 17,7 (10,1–24,1) | 35,3 (31,9–39,7) | 19,4 (14,1–25,6) | 54,7 (51,8–60,7) | 64,6 (56,5–73,3) | 87,6 (82,0–92,4) |
| bot-360-120-120 | CAT-K B (20 Welten) | 23,2 (21,9–24,6) | 16,0 (9,7–21,4) | 32,0 (28,7–35,8) | 28,7 (22,7–36,3) | 60,8 (55,9–67,1) | 52,7 (44,7–60,2) | 79,6 (76,2–83,4) |
| bot-360-120-120 | CAT-K B (eine Welt) | 25,1 (21,7–28,8) | 21,6 (15,7–25,8) | 16,8 (12,2–22,8) | 36,6 (25,8–46,5) | 53,4 (46,7–63,0) | 31,5 (21,4–45,8) | 86,4 (79,4–91,6) |
| bot-360-120-120 | Vergleich: MoFlow Teacher D2a (Seed 42) | 15,6 (13,3–18,5) | 17,0 (9,5–22,1) | 37,5 (32,1–44,5) | 29,9 (24,5–36,7) | 67,4 (60,7–74,8) | 55,6 (48,5–63,1) | 83,5 (77,4–88,0) |

| Aufnahme | Szenen | Personeneinträge | davon streng | Gegenbegegnungen |
|---|---|---|---|---|
| bot-300-065-065 | 152 | 1948 | 1066 | 1221 |
| bot-360-120-120 | 197 | 8124 | 6271 | 9297 |

## Kontrollen

### K = 1: Mittel über die Zukünfte gegen eine feste Zukunft

Feste Zukunft k je Szene nach der Regel aus H6 (Zufall aus [20261116, Szenenindex]). Beide schätzen denselben Fehler einer gezogenen Zukunft; die feste Zukunft trägt das Würfelglück einer einzelnen Ziehung.

| Modell | ADE, K = 1 [m] | ADE, feste Zukunft k [m] | FDE, K = 1 [m] | FDE, feste Zukunft k [m] |
|---|---|---|---|---|
| MoFlow Student (aus D1) | 0,367 (0,350–0,388) | 0,368 (0,351–0,388) | 0,714 (0,679–0,756) | 0,714 (0,679–0,756) |
| MoFlow Teacher D1 (Seeds 42, 43) | 0,396 (0,377–0,416) | 0,394 (0,377–0,414) | 0,762 (0,723–0,803) | 0,758 (0,722–0,795) |
| SPDiff | 0,368 (0,348–0,390) | 0,370 (0,349–0,391) | 0,692 (0,653–0,736) | 0,695 (0,657–0,737) |
| Ego-MoFlow (20 Welten) | 0,459 (0,438–0,484) | 0,457 (0,435–0,483) | 0,871 (0,827–0,925) | 0,869 (0,823–0,923) |
| CAT-K A ohne Vorausschau (20 Welten) | 0,489 (0,471–0,510) | 0,487 (0,467–0,508) | 0,913 (0,876–0,951) | 0,909 (0,868–0,952) |
| vor CAT-K (20 Welten) | 0,494 (0,472–0,522) | 0,494 (0,473–0,521) | 0,949 (0,895–1,027) | 0,949 (0,896–1,023) |
| CAT-K B (20 Welten) | 0,550 (0,531–0,570) | 0,546 (0,525–0,568) | 1,029 (0,993–1,065) | 1,021 (0,979–1,061) |
| Vergleich: MoFlow Teacher D2a (Seed 42) | 0,377 (0,353–0,407) | 0,378 (0,354–0,407) | 0,721 (0,679–0,775) | 0,722 (0,681–0,776) |

### Direkter Tempovergleich

Personeneinträge, die sich in Wirklichkeit gar nicht bewegen und deshalb herausfallen: 0. Quotienten über 10, die gekappt werden: 0. Bei 0 und 0 stehen beide Tempowerte auf denselben Personen, und die Kappung bleibt ohne Wirkung.

### Strenge Kohorte gegen frühere Auswertungen

Strenge Kohorte `target_mask` (volle Vergangenheit und Zukunft, 7337 Personeneinträge), wie in der Auswertung beim Training. Die früheren Dateien liegen neben den Checkpoints; ihr Zufall kann anders gezogen sein, deterministische Modelle müssen gleich herauskommen.

| Modell | Auswertung | ADE, K = 1 [m] | FDE, K = 1 [m] | minADE, K = 20 [m] | minFDE, K = 20 [m] |
|---|---|---|---|---|---|
| egomf_w6b_a | Endtabelle, streng | 0,406 | 0,801 | – | – |
| egomf_w6b_b | Endtabelle, streng | 0,400 | 0,786 | – | – |
| egomf_student | Endtabelle, streng | 0,418 | 0,834 | – | – |
| egomf_w6b_a_o2s_top15 | Endtabelle, streng | 0,391 | 0,764 | – | – |
| egomf_w6b_a_o2z_top15 | Endtabelle, streng | 0,450 | 0,867 | 0,203 | 0,293 |
| egomf_w6b_a_top15 | Endtabelle, streng | 0,488 | 0,926 | 0,201 | 0,279 |
| egomf_student_top15 | Endtabelle, streng | 0,481 | 0,928 | 0,214 | 0,328 |
| egomf_w6b_b_top15 | Endtabelle, streng | 0,546 | 1,044 | 0,204 | 0,252 |
| cvm | Endtabelle, streng | 0,613 | 1,264 | – | – |
| cvm | früher (`eval_val`, 7337 Personen) | 0,613 | 1,264 | – | – |
| student | Endtabelle, streng | 0,373 | 0,740 | 0,332 | 0,637 |
| student | früher (`student_D1_IMLE_gen_set_M_8_load_enc_GT_0.00_Chamfer_1.00_REG_M_bi2009_min_max_LR0.0001_WD0.01_BS2_EP50`, 7337 Personen) | 0,374 | 0,742 | 0,333 | 0,639 |
| teacher_d1_s42 | Endtabelle, streng | 0,399 | 0,788 | 0,268 | 0,489 |
| teacher_d1_s42 | früher (`D1_FM_S10_log_m1.6465_s1.5_dire_drop_None_m0.5_k20.0_IS_NN_S_REG_M_bi2009_min_max_LR0.0001_WD0.01_CLS_1.0_BS2_EP50`, 7337 Personen) | 0,399 | 0,787 | 0,268 | 0,494 |
| teacher_d1_s43 | Endtabelle, streng | 0,400 | 0,787 | 0,267 | 0,483 |
| teacher_d1_s43 | früher (`D1_FM_S10_log_m1.6465_s1.5_dire_drop_None_m0.5_k20.0_IS_NN_S_REG_M_bi2009_min_max_LR0.0001_WD0.01_CLS_1.0_BS2_EP50`, 7337 Personen) | 0,400 | 0,786 | 0,267 | 0,483 |
| gru | Endtabelle, streng | 0,294 | 0,566 | – | – |
| gru | früher (`eval_val`, 7337 Personen) | 0,294 | 0,566 | – | – |
| agent_s42 | Endtabelle, streng | 0,302 | 0,609 | – | – |
| agent_s43 | Endtabelle, streng | 0,297 | 0,602 | – | – |
| agent_s44 | Endtabelle, streng | 0,308 | 0,629 | – | – |
| agent_s45 | Endtabelle, streng | 0,296 | 0,604 | – | – |
| agent_s46 | Endtabelle, streng | 0,298 | 0,610 | – | – |
| spdiff | Endtabelle, streng | 0,363 | 0,705 | 0,188 | 0,295 |
| spdiff | früher (`comparison_val_9533380_20261027T082350`, 7337 Personen) | 0,363 | 0,705 | 0,188 | 0,295 |
| teacher_d2a | Endtabelle, streng | 0,381 | 0,745 | 0,263 | 0,482 |
| teacher_d2a | früher (`D2a_FM_S10_log_m1.6465_s1.5_dire_drop_None_m0.5_k20.0_IS_NN_S_REG_M_bi2009_min_max_LR0.0002_WD0.01_CLS_1.0_BS2_EP80`, 7337 Personen) | 0,383 | 0,753 | 0,287 | 0,542 |

### Abgleich mit der Ausdünnung bei 0 %

Die bis zu 125 Szenen, die auch die Ausdünnung hat (`outputs/ego_moflow/ego_moflow_w6b_20261205/vergleich_ausduennung (ego_moflow_w6b)`, `outputs/ego_moflow/ego_moflow_w6b_20261205/vergleich_ausduennung (ego_moflow)`, `outputs/ego_moflow/ego_moflow_orakel_20261211/volle_szene (orakel)`, `outputs/ego_moflow/ego_moflow_orakel_20261211/welten (welten)`, `outputs/ego_moflow/ego_moflow_w6b_20261205/bandbreite_katze (katze_welten)`, `outputs/abschluss_20261115/ausduennung_10 (schnell)`, `outputs/abschluss_20261115/ausduennung_10 (spdiff)`, `outputs/moflow_d3_bau/pruefmasse_e2 (e2)`), müssen dort bei Stufe 0 dasselbe ergeben. Fehler in m (ADE, FDE als Mittel und Bestwert, ab v3 auch die Streuung der Zukünfte für den Energy Score), Zählmaße als Anteil (Kontakt, Wand, Ausgang der Paare; größte und mittlere Abweichung), Tempo je Zukunft. Gleich heißt: Fehler höchstens 10 µm (Rundung float32), Tempo höchstens 1e-4 und Zählmaße im Mittel höchstens 1e-06 auf demselben Gerät bzw. 5e-04, wenn eine Seite auf der GPU lief (SPDiff); dort darf eine Kontaktschwelle selten kippen.

| Modell | Szenen | Personen | größte Abweichung Fehler [m] | Streuung geprüft | Zählmaße, größte | Zählmaße, Mittel | Tempo | gleich |
|---|---|---|---|---|---|---|---|---|
| egomf_w6b_a | 116 | 3361 | 0.0e+00 | ja | 0.0e+00 | 0.0e+00 | 0.0e+00 | ja |
| egomf_w6b_b | 116 | 3361 | 0.0e+00 | ja | 0.0e+00 | 0.0e+00 | 0.0e+00 | ja |
| egomf_student | 116 | 3361 | 0.0e+00 | ja | 0.0e+00 | 0.0e+00 | 0.0e+00 | ja |
| egomf_w6b_a_o2s_top15 | 116 | 3361 | 0.0e+00 | ja | 0.0e+00 | 0.0e+00 | 0.0e+00 | ja |
| egomf_w6b_a_o2z_top15 | 116 | 3361 | 2.4e-07 | ja | 2.4e-08 | 2.4e-09 | 0.0e+00 | ja |
| egomf_w6b_a_top15 | 116 | 3361 | 1.8e-07 | ja | 2.4e-08 | 3.7e-09 | 0.0e+00 | ja |
| egomf_student_top15 | 116 | 3361 | 2.1e-07 | ja | 2.4e-08 | 3.6e-09 | 0.0e+00 | ja |
| egomf_w6b_b_top15 | 116 | 3361 | 2.3e-07 | ja | 2.4e-08 | 4.1e-09 | 0.0e+00 | ja |
| echt | 116 | 3361 | 0.0e+00 | ja | 0.0e+00 | 0.0e+00 | 0.0e+00 | ja |
| cvm | 116 | 3361 | 0.0e+00 | ja | 0.0e+00 | 0.0e+00 | 0.0e+00 | ja |
| student | 116 | 3361 | 2.4e-07 | ja | 2.4e-08 | 8.0e-10 | 0.0e+00 | ja |
| teacher_d1_s42 | 116 | 3361 | 2.1e-07 | ja | 2.4e-08 | 2.5e-09 | 0.0e+00 | ja |
| teacher_d1_s43 | 116 | 3361 | 2.3e-07 | ja | 2.4e-08 | 2.3e-09 | 0.0e+00 | ja |
| gru | 116 | 3361 | 0.0e+00 | ja | 0.0e+00 | 0.0e+00 | 0.0e+00 | ja |
| agent_s42 | 116 | 3361 | 0.0e+00 | ja | 0.0e+00 | 0.0e+00 | 0.0e+00 | ja |
| agent_s43 | 116 | 3361 | 0.0e+00 | ja | 0.0e+00 | 0.0e+00 | 0.0e+00 | ja |
| agent_s44 | 116 | 3361 | 0.0e+00 | ja | 0.0e+00 | 0.0e+00 | 0.0e+00 | ja |
| agent_s45 | 116 | 3361 | 0.0e+00 | ja | 0.0e+00 | 0.0e+00 | 0.0e+00 | ja |
| agent_s46 | 116 | 3361 | 0.0e+00 | ja | 0.0e+00 | 0.0e+00 | 0.0e+00 | ja |
| spdiff | 116 | 3361 | 1.5e-05 | ja | 2.4e-08 | 3.3e-09 | 1.1e-05 | **nein** |
| teacher_d2a | 116 | 3361 | 2.2e-07 | ja | 2.4e-08 | 2.4e-09 | 0.0e+00 | ja |

## Rechenzeit

Nicht gemessen: Die Zeitmessung ist seit dem 22.12.2026 gestrichen (`docs/Endauswertung_Plan_2026-12-22.md`).

## Herkunft

- Gruppe `ego_medoid`: Lauf `8340f3cbef21b3fe`, geprüft gegen `outputs/ego_moflow/ego_moflow_w6b_20261205/vergleich_ausduennung/lauf_ego_moflow_w6b.json` (`62d1ebb7ddd06b3e`).
  - egomf_w6b_a: `outputs/ego_moflow/ego_moflow_w6b_20261205/w6b_a_seed42/checkpoints/last.pt` (SHA-256 aff9b9f3f931…)
  - egomf_w6b_b: `outputs/ego_moflow/ego_moflow_w6b_20261205/w6b_b_seed42/checkpoints/last.pt` (SHA-256 2c2169207226…)
  - Code der Schrittwahl: SHA-256 wie in `docs/Ego_MoFlow_Festlegung_2026-12-21.md`
- Gruppe `ego_medoid_alt`: Lauf `43abc9390ae1d1cb`, geprüft gegen `outputs/ego_moflow/ego_moflow_w6b_20261205/vergleich_ausduennung/lauf_ego_moflow.json` (`a33a08e430bc68d3`).
  - egomf_student: `outputs/ego_moflow/ego_moflow_20261205/student_seed42/checkpoints/last.pt` (SHA-256 2a802036ba00…)
  - Code der Schrittwahl: SHA-256 wie in `docs/Ego_MoFlow_Festlegung_2026-12-21.md`
- Gruppe `ego_voraus`: Lauf `c7711578be13c607`, geprüft gegen `outputs/ego_moflow/ego_moflow_orakel_20261211/volle_szene/lauf_orakel.json` (`5c830ecc79f86f39`).
  - egomf_w6b_a_o2s_top15: `outputs/ego_moflow/ego_moflow_w6b_20261205/w6b_a_seed42/checkpoints/last.pt` (SHA-256 aff9b9f3f931…)
  - Code der Schrittwahl: SHA-256 wie in `docs/Ego_MoFlow_Festlegung_2026-12-21.md`
- Gruppe `ego_voraus_welten`: Lauf `4ae7492e65759386`, geprüft gegen `outputs/ego_moflow/ego_moflow_orakel_20261211/welten/lauf_welten.json` (`65c538b7ba7266d7`).
  - egomf_w6b_a_o2z_top15: `outputs/ego_moflow/ego_moflow_w6b_20261205/w6b_a_seed42/checkpoints/last.pt` (SHA-256 aff9b9f3f931…)
  - Code der Schrittwahl: SHA-256 wie in `docs/Ego_MoFlow_Festlegung_2026-12-21.md`
- Gruppe `ego_welten`: Lauf `b8f7010262cc58ae`, geprüft gegen `outputs/ego_moflow/ego_moflow_w6b_20261205/bandbreite_katze/lauf_katze_welten.json` (`91cd59c5260474f3`).
  - egomf_w6b_a_top15: `outputs/ego_moflow/ego_moflow_w6b_20261205/w6b_a_seed42/checkpoints/last.pt` (SHA-256 aff9b9f3f931…)
  - egomf_student_top15: `outputs/ego_moflow/ego_moflow_20261205/student_seed42/checkpoints/last.pt` (SHA-256 2a802036ba00…)
  - egomf_w6b_b_top15: `outputs/ego_moflow/ego_moflow_w6b_20261205/w6b_b_seed42/checkpoints/last.pt` (SHA-256 2c2169207226…)
  - Code der Schrittwahl: SHA-256 wie in `docs/Ego_MoFlow_Festlegung_2026-12-21.md`
- Gruppe `schnell`: Lauf `83a2bd202bf6ac0a`, geprüft gegen `outputs/abschluss_20261115/ausduennung_10/lauf_schnell.json` (`2c6be97fc2442fbe`).
  - student: `outputs/moflow_objectives/student_d1_20261115/student_D1/student_D1_IMLE_gen_set_M_8_load_enc_GT_0.00_Chamfer_1.00_REG_M_bi2009_min_max_LR0.0001_WD0.01_BS2_EP50/models/checkpoint_last.pt` (SHA-256 f439f7e03256…)
  - teacher_d1_s42: `outputs/moflow_objectives/bi2009_d1_20261113/teacher_D1/D1_FM_S10_log_m1.6465_s1.5_dire_drop_None_m0.5_k20.0_IS_NN_S_REG_M_bi2009_min_max_LR0.0001_WD0.01_CLS_1.0_BS2_EP50/models/checkpoint_last.pt` (SHA-256 6b116b4a00c4…)
  - teacher_d1_s43: `outputs/moflow_objectives/bi2009_v0d1_seed43_20261113/teacher_D1/D1_FM_S10_log_m1.6465_s1.5_dire_drop_None_m0.5_k20.0_IS_NN_S_REG_M_bi2009_min_max_LR0.0001_WD0.01_CLS_1.0_BS2_EP50/models/checkpoint_last.pt` (SHA-256 a9293eec8a7f…)
  - gru: `downloads/simple_social_step/full_pairgate_seed42/checkpoint_best.pt` (SHA-256 ab850978086b…)
  - agent_s42: `outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed42/checkpoints/last.pt` (SHA-256 6430bfd98272…)
  - agent_s43: `outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed43/checkpoints/last.pt` (SHA-256 01730efcd760…)
  - agent_s44: `outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed44/checkpoints/last.pt` (SHA-256 dca4b801a9d2…)
  - agent_s45: `outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed45/checkpoints/last.pt` (SHA-256 f320f1646de0…)
  - agent_s46: `outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed46/checkpoints/last.pt` (SHA-256 ac86815444ab…)
- Gruppe `spdiff`: Lauf `720f66f06b9a1863`, geprüft gegen `outputs/abschluss_20261115/ausduennung_10/lauf_spdiff.json` (`920d2cdbc4dde97a`).
  - spdiff: `outputs/spdiff_baseline/full_seed42_server_20261027/checkpoint_best.pt` (SHA-256 13b4a3ddf599…)
  - SPDiff: 20 Zukünfte, ddim mit 50 Schritten
- Gruppe `vergleich`: Lauf `c2005179605f1d06`, geprüft gegen `outputs/moflow_d3_bau/pruefmasse_e2/lauf_e2.json` (`f17c8fc0fc60190b`).
  - teacher_d2a: `outputs/moflow_objectives/bi2009_d2_20261126/teacher_D2a/D2a_FM_S10_log_m1.6465_s1.5_dire_drop_None_m0.5_k20.0_IS_NN_S_REG_M_bi2009_min_max_LR0.0002_WD0.01_CLS_1.0_BS2_EP80/models/checkpoint_best_avg.pt` (SHA-256 8fd520a4c7b0…)
- Daten: val SHA-256 702dbebd189a…, train f5284dd50009…; Kontaktgrenze 0.2750649154186249 m (aus train)
