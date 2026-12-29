# Endtabelle auf test (Kapitel 4.2)

Erstellt mit `model_comparison/endtabelle_report.py` aus 465 test-Szenen (geplant 501, jede 1. Szene; Aufnahmen: bot-300-075-075, bot-360-120-120v2, bot-360-160-160). Kein Training, alle Gewichte unverändert; einmaliger Lauf auf test mit den eingefrorenen Checkpoints (Sperre `TEST_GESPERRT.json`). D2a steht nur als Vergleichszeile dabei; aus test wird nichts nachgewählt.

## Kurz

_Die Notiz steht noch aus (`notiz.md`)._

## Genauigkeit gegen die echte Zukunft

ADE: mittlerer Abstand zur echten Bahn über die 12 Schritte (4,8 s). FDE: Abstand am Ende nach 4,8 s. K = 1: eine Zukunft, bei den Modellen mit 20 Zukünften der Fehler einer zufällig gezogenen Zukunft (Mittel über die 20). K = 20: je Person die beste der 20 Zukünfte, ausgesucht mit Blick auf die echte Zukunft (Orakelwert, nur bei Modellen mit 20 Zukünften). In Klammern der 95-%-Bereich.

| Modell | ADE, K = 1 [m] | FDE, K = 1 [m] | minADE, K = 20 [m] | minFDE, K = 20 [m] |
|---|---|---|---|---|
| konstante Geschwindigkeit | 0,617 (0,596–0,642) | 1,237 (1,181–1,308) | – | – |
| MoFlow Student (aus D1) | 0,331 (0,311–0,356) | 0,621 (0,577–0,679) | 0,295 (0,278–0,316) | 0,533 (0,495–0,584) |
| MoFlow Teacher D1 (Seeds 42, 43) | 0,357 (0,338–0,380) | 0,667 (0,627–0,714) | 0,228 (0,214–0,245) | 0,379 (0,349–0,415) |
| SPDiff | 0,351 (0,331–0,378) | 0,648 (0,604–0,707) | 0,178 (0,168–0,190) | 0,259 (0,240–0,285) |
| Social-GRU | 0,276 (0,262–0,294) | 0,509 (0,480–0,548) | – | – |
| Agenten-Policy 6 m (Seeds 42–46) | 0,278 (0,264–0,298) | 0,548 (0,516–0,592) | – | – |
| Ego-MoFlow (20 Welten) | 0,437 (0,419–0,459) | 0,824 (0,788–0,869) | 0,206 (0,199–0,215) | 0,296 (0,284–0,312) |
| Ego-MoFlow (eine Welt) | 0,383 (0,366–0,405) | 0,728 (0,694–0,770) | – | – |
| CAT-K A ohne Vorausschau (20 Welten) | 0,466 (0,448–0,489) | 0,860 (0,825–0,903) | 0,200 (0,191–0,211) | 0,271 (0,256–0,290) |
| CAT-K A ohne Vorausschau (eine Welt) | 0,381 (0,362–0,406) | 0,716 (0,679–0,765) | – | – |
| vor CAT-K (20 Welten) | 0,457 (0,435–0,483) | 0,854 (0,807–0,911) | 0,213 (0,201–0,228) | 0,317 (0,289–0,353) |
| vor CAT-K (eine Welt) | 0,392 (0,366–0,422) | 0,750 (0,695–0,817) | – | – |
| CAT-K B (20 Welten) | 0,531 (0,511–0,555) | 0,990 (0,952–1,033) | 0,205 (0,197–0,215) | 0,255 (0,243–0,271) |
| CAT-K B (eine Welt) | 0,417 (0,393–0,443) | 0,806 (0,756–0,867) | – | – |
| Vergleich: MoFlow Teacher D2a (Seed 42) | 0,344 (0,325–0,369) | 0,639 (0,597–0,691) | 0,225 (0,211–0,241) | 0,375 (0,347–0,409) |

## Bandbreite: Energy Score

Energy Score je Person und Zeitpunkt (β = 1, fairer Schätzer), über die 12 Schritte gemittelt: ES = ADE (K = 1) − ½ · Streuung. Streuung: mittlerer Abstand zweier verschiedener Zukünfte derselben Person. Kleiner ist besser. Er bewertet den Fächer als Ganzes; bei einer Zukunft ist er gleich dem ADE. Streuung/ADE ist das Verhältnis der Summen (nahe 1: die Zukünfte liegen so weit auseinander wie vom Ziel entfernt). Nur beschreibend, er entscheidet keine Modellwahl (Festlegung `docs/Energy_Score_Festlegung_Endtabelle_2026-12-18.md`). In Klammern der 95-%-Bereich.

| Modell | K | ADE, K = 1 [m] | Energy Score [m] | Streuung der Zukünfte [m] | Streuung/ADE |
|---|---|---|---|---|---|
| konstante Geschwindigkeit | 1 | 0,617 (0,596–0,642) | 0,617 (0,596–0,642) | – | – |
| MoFlow Student (aus D1) | 20 | 0,331 (0,311–0,356) | 0,313 (0,295–0,337) | 0,035 (0,033–0,038) | 0,11 |
| MoFlow Teacher D1 (Seeds 42, 43) | 20 | 0,357 (0,338–0,380) | 0,277 (0,260–0,297) | 0,160 (0,153–0,167) | 0,45 |
| SPDiff | 20 | 0,351 (0,331–0,378) | 0,227 (0,213–0,246) | 0,247 (0,234–0,265) | 0,70 |
| Social-GRU | 1 | 0,276 (0,262–0,294) | 0,276 (0,262–0,294) | – | – |
| Agenten-Policy 6 m (Seeds 42–46) | 1 | 0,278 (0,264–0,298) | 0,278 (0,264–0,298) | – | – |
| Ego-MoFlow (20 Welten) | 20 | 0,437 (0,419–0,459) | 0,272 (0,261–0,285) | 0,330 (0,313–0,350) | 0,75 |
| Ego-MoFlow (eine Welt) | 1 | 0,383 (0,366–0,405) | 0,383 (0,366–0,405) | – | – |
| CAT-K A ohne Vorausschau (20 Welten) | 20 | 0,466 (0,448–0,489) | 0,268 (0,256–0,285) | 0,395 (0,382–0,410) | 0,85 |
| CAT-K A ohne Vorausschau (eine Welt) | 1 | 0,381 (0,362–0,406) | 0,381 (0,362–0,406) | – | – |
| vor CAT-K (20 Welten) | 20 | 0,457 (0,435–0,483) | 0,283 (0,265–0,305) | 0,349 (0,339–0,360) | 0,76 |
| vor CAT-K (eine Welt) | 1 | 0,392 (0,366–0,422) | 0,392 (0,366–0,422) | – | – |
| CAT-K B (20 Welten) | 20 | 0,531 (0,511–0,555) | 0,264 (0,253–0,277) | 0,535 (0,513–0,559) | 1,01 |
| CAT-K B (eine Welt) | 1 | 0,417 (0,393–0,443) | 0,417 (0,393–0,443) | – | – |
| Vergleich: MoFlow Teacher D2a (Seed 42) | 20 | 0,344 (0,325–0,369) | 0,271 (0,254–0,292) | 0,147 (0,139–0,155) | 0,43 |

## Verhalten

Kontakt: Anteil der Personen, die einer anderen Person näher kommen als 0,2751 m (Paare, die am Anker schon so nah sind, zählen nicht). Gegenbegegnungen: Paare, die bei geradem Weitergehen in 4,8 s frontal aufeinanderträfen; Anteil mit Kontakt. Hinter der Wand: Vorhersage liegt irgendwann jenseits einer der beiden Wände, gezählt bis |x| = 4,00 m. Tempo: mittleres Tempo der Vorhersage geteilt durch das beobachtete (1 = so schnell wie vorher). Tempo relativ zum echten: geteilt durch das tatsächliche Tempo derselben Person in denselben 4,8 s (1 = so schnell wie in Wirklichkeit). Beide Tempowerte zählen nur die 16995 von 18349 Personeneinträgen mit bekanntem Tempo vor dem Anker. Bei 20 Zukünften zählt jede für sich, dann wird gemittelt.

| Quelle | Kontakt [%] | Gegenbegegnungen mit Kontakt [%] | hinter der Wand [%] | Tempo relativ zum beobachteten (Median) | Tempo relativ zum echten (Median) |
|---|---|---|---|---|---|
| echte Bahnen | 8,3 (6,0–10,3) | 1,6 (1,0–2,1) | 0,00 (0,00–0,00) | 1,06 (0,99–1,13) | – |
| konstante Geschwindigkeit | 72,5 (66,7–76,1) | 23,0 (22,1–23,9) | 20,02 (18,78–21,60) | 1,02 (1,00–1,04) | 0,98 (0,94–1,01) |
| MoFlow Student (aus D1) | 38,4 (33,4–42,9) | 18,5 (16,0–21,3) | 0,18 (0,09–0,29) | 1,00 (0,96–1,04) | 0,94 (0,92–0,96) |
| MoFlow Teacher D1 (Seeds 42, 43) | 45,1 (39,7–49,1) | 17,4 (15,2–19,8) | 0,50 (0,36–0,68) | 1,01 (0,97–1,05) | 0,96 (0,94–0,98) |
| SPDiff | 59,1 (54,3–62,9) | 24,9 (22,8–27,2) | 1,70 (1,34–2,11) | 1,04 (0,99–1,10) | 0,99 (0,98–1,00) |
| Social-GRU | 39,6 (34,3–44,7) | 19,3 (16,6–22,1) | 0,36 (0,11–0,75) | 1,02 (0,97–1,08) | 0,98 (0,97–0,98) |
| Agenten-Policy 6 m (Seeds 42–46) | 20,3 (17,1–23,3) | 6,8 (5,7–8,0) | 0,05 (0,02–0,09) | 1,02 (0,96–1,09) | 0,97 (0,96–0,98) |
| Ego-MoFlow (20 Welten) | 18,8 (16,3–20,9) † | 6,3 (5,6–7,0) † | 4,32 (3,45–5,06) | 1,00 (0,97–1,04) | 0,95 (0,93–0,98) |
| Ego-MoFlow (eine Welt) | 15,0 (12,7–17,0) † | 6,0 (5,3–6,6) † | 0,72 (0,49–1,02) | 1,00 (0,96–1,04) | 0,95 (0,93–0,97) |
| CAT-K A ohne Vorausschau (20 Welten) | 71,9 (67,7–74,7) | 28,0 (25,8–30,4) | 1,83 (1,50–2,12) | 1,04 (1,00–1,09) | 0,99 (0,97–1,01) |
| CAT-K A ohne Vorausschau (eine Welt) | 55,4 (50,4–59,8) | 28,9 (25,6–32,7) | 0,25 (0,14–0,38) | 1,05 (0,99–1,10) | 0,99 (0,97–1,01) |
| vor CAT-K (20 Welten) | 69,0 (64,7–72,1) | 30,1 (27,8–32,5) | 1,39 (1,17–1,55) | 1,01 (0,95–1,07) | 0,95 (0,93–0,97) |
| vor CAT-K (eine Welt) | 54,4 (49,0–59,2) | 31,3 (27,9–34,9) | 0,24 (0,13–0,39) | 1,02 (0,95–1,09) | 0,95 (0,93–0,97) |
| CAT-K B (20 Welten) | 77,4 (73,0–80,1) | 26,4 (25,1–27,8) | 5,11 (4,23–6,09) | 1,08 (1,02–1,15) | 1,02 (1,00–1,04) |
| CAT-K B (eine Welt) | 52,7 (48,0–57,1) | 26,9 (24,6–29,3) | 2,25 (1,58–2,81) | 0,97 (0,93–1,00) | 0,91 (0,88–0,95) |
| Vergleich: MoFlow Teacher D2a (Seed 42) | 48,9 (44,4–52,3) | 20,1 (17,6–22,4) | 0,54 (0,36–0,75) | 1,02 (0,98–1,06) | 0,97 (0,96–0,99) |

† Ziel der Regel, kein unabhängiges Prüfmaß: Die Vorausschau wählt Vorschläge, die diese Kontaktgrenze einhalten. Das gilt auch für die Gegenbegegnungen, weil dort dieselbe Grenze zählt.

**Orientierungsmarke Wand:** auffällig bei mehr als 1 % der Personen, bis |x| = 4,00 m (24.12.2026, nach den val- und vor den test-Zahlen gesetzt). Darüber [%]: konstante Geschwindigkeit 20,02 (18,78–21,60), SPDiff 1,70 (1,34–2,11), Ego-MoFlow (20 Welten) 4,32 (3,45–5,06), CAT-K A ohne Vorausschau (20 Welten) 1,83 (1,50–2,12), vor CAT-K (20 Welten) 1,39 (1,17–1,55), CAT-K B (20 Welten) 5,11 (4,23–6,09), CAT-K B (eine Welt) 2,25 (1,58–2,81). Darunter: MoFlow Student (aus D1) 0,18 (0,09–0,29), MoFlow Teacher D1 (Seeds 42, 43) 0,50 (0,36–0,68), Social-GRU 0,36 (0,11–0,75), Agenten-Policy 6 m (Seeds 42–46) 0,05 (0,02–0,09), Ego-MoFlow (eine Welt) 0,72 (0,49–1,02), CAT-K A ohne Vorausschau (eine Welt) 0,25 (0,14–0,38), vor CAT-K (eine Welt) 0,24 (0,13–0,39), Vergleich: MoFlow Teacher D2a (Seed 42) 0,54 (0,36–0,75). Bereich enthält die Marke, also nicht gesichert: Ego-MoFlow (eine Welt) 0,72 (0,49–1,02).

Zur Kontrolle dieselben Bahnen mit dem früheren Wandbereich bis 4,25 m [%]: echte Bahnen 0,00, konstante Geschwindigkeit 20,55, MoFlow Student (aus D1) 0,58, MoFlow Teacher D1 (Seeds 42, 43) 1,06, SPDiff 2,12, Social-GRU 0,66, Agenten-Policy 6 m (Seeds 42–46) 0,10, Ego-MoFlow (20 Welten) 5,28, Ego-MoFlow (eine Welt) 1,10, CAT-K A ohne Vorausschau (20 Welten) 2,48, CAT-K A ohne Vorausschau (eine Welt) 0,32, vor CAT-K (20 Welten) 1,87, vor CAT-K (eine Welt) 0,34, CAT-K B (20 Welten) 6,15, CAT-K B (eine Welt) 2,58, Vergleich: MoFlow Teacher D2a (Seed 42) 0,90.

## Gegenbegegnungen und Seitenwahl

Alle 23377 Gegenbegegnungen der Kohorte (dieselben wie in der Spalte „Gegenbegegnungen mit Kontakt“), jede Zukunft für sich, dann gemittelt. Vier Ausgänge, die sich ausschließen und zusammen 100 % ergeben: Kontakt; ohne Kontakt keine abgeschlossene Passage; ohne Kontakt rechts vorbei; ohne Kontakt links vorbei. Die Seite zählt aus Sicht der gehenden Personen (Paarachse aus den beobachteten Laufrichtungen, nicht die Kamera) im Moment des kleinsten Abstands; rechts vorbei heißt, beide halten sich rechts. Die Rechtsquote bezieht sich nur auf die kontaktfreien Passagen; deren Anteil steht als Nenner daneben (viel Kontakt heißt kleiner Nenner). Gleiche Seite wie echt: auf den Paaren, die in Wirklichkeit kontaktfrei vorbeigehen, der Anteil der kontaktfreien Modell-Passagen auf derselben Seite. In bi2009 ist 50 % kein natürliches Soll; maßgeblich ist der Vergleich mit den echten Bahnen.

| Quelle | Kontakt [%] | ohne Kontakt, keine Passage [%] | ohne Kontakt, rechts vorbei [%] | ohne Kontakt, links vorbei [%] | kontaktfreie Passagen (Nenner) [%] | rechts unter den kontaktfreien Passagen [%] | gleiche Seite wie echt [%] |
|---|---|---|---|---|---|---|---|
| echte Bahnen | 1,6 (1,0–2,1) | 11,0 (8,1–13,8) | 39,6 (35,1–45,2) | 47,7 (42,8–52,4) | 87,4 (84,6–90,5) | 45,4 (40,4–51,1) | – |
| konstante Geschwindigkeit | 23,0 (22,1–23,9) | 8,9 (7,1–10,1) | 32,3 (29,9–35,2) | 35,9 (33,3–38,3) | 68,2 (67,0–69,7) | 47,4 (44,0–51,3) | 79,6 (78,4–81,0) |
| MoFlow Student (aus D1) | 18,5 (16,0–21,3) | 10,0 (7,7–11,9) | 35,8 (31,5–40,3) | 35,7 (31,2–40,7) | 71,5 (67,6–75,1) | 50,1 (44,4–55,9) | 89,8 (86,3–92,6) |
| MoFlow Teacher D1 (Seeds 42, 43) | 17,4 (15,2–19,8) | 9,7 (7,6–11,7) | 35,8 (31,1–40,4) | 37,1 (32,3–42,5) | 72,9 (69,2–76,4) | 49,1 (42,9–54,9) | 88,8 (85,5–91,6) |
| SPDiff | 24,9 (22,8–27,2) | 8,2 (6,2–9,9) | 32,1 (28,0–36,8) | 34,9 (30,9–38,9) | 67,0 (64,0–69,9) | 47,9 (42,2–53,9) | 90,9 (88,9–92,6) |
| Social-GRU | 19,3 (16,6–22,1) | 7,3 (5,6–9,0) | 35,3 (30,2–40,0) | 38,1 (33,4–43,3) | 73,4 (69,6–77,1) | 48,0 (41,7–54,0) | 95,0 (93,6–96,2) |
| Agenten-Policy 6 m (Seeds 42–46) | 6,8 (5,7–8,0) | 12,1 (9,0–15,1) | 39,4 (34,0–45,0) | 41,7 (36,6–47,2) | 81,1 (77,5–84,5) | 48,6 (42,1–54,8) | 92,2 (90,7–93,8) |
| Ego-MoFlow (20 Welten) | 6,3 (5,6–7,0) † | 15,9 (12,9–18,4) | 37,9 (34,3–41,3) | 39,9 (35,3–45,0) | 77,8 (75,1–81,0) | 48,7 (43,7–53,5) | 88,3 (86,0–90,5) |
| Ego-MoFlow (eine Welt) | 6,0 (5,3–6,6) † | 14,2 (11,5–16,4) | 39,2 (35,1–43,2) | 40,6 (35,9–46,0) | 79,8 (77,4–82,7) | 49,1 (43,5–54,3) | 89,1 (86,8–91,2) |
| CAT-K A ohne Vorausschau (20 Welten) | 28,0 (25,8–30,4) | 9,3 (7,9–10,5) | 30,8 (27,1–34,1) | 31,9 (28,3–36,3) | 62,7 (59,9–65,2) | 49,1 (43,0–54,4) | 88,8 (85,9–91,0) |
| CAT-K A ohne Vorausschau (eine Welt) | 28,9 (25,6–32,7) | 6,3 (5,1–7,5) | 38,5 (33,5–43,1) | 26,3 (22,0–31,4) | 64,8 (60,2–68,8) | 59,4 (52,2–65,3) | 90,3 (87,1–92,8) |
| vor CAT-K (20 Welten) | 30,1 (27,8–32,5) | 11,0 (9,2–13,1) | 29,0 (25,2–32,3) | 29,9 (26,5–33,6) | 58,9 (55,2–61,9) | 49,2 (43,4–54,3) | 90,1 (87,5–92,0) |
| vor CAT-K (eine Welt) | 31,3 (27,9–34,9) | 8,2 (6,0–10,6) | 35,8 (30,6–40,6) | 24,8 (20,9–29,2) | 60,6 (55,3–65,4) | 59,1 (52,2–64,7) | 91,2 (88,4–93,4) |
| CAT-K B (20 Welten) | 26,4 (25,1–27,8) | 9,0 (7,8–10,1) | 32,0 (29,2–34,7) | 32,5 (29,6–35,9) | 64,6 (62,5–66,5) | 49,6 (45,1–53,7) | 83,8 (80,9–86,3) |
| CAT-K B (eine Welt) | 26,9 (24,6–29,3) | 13,9 (11,9–15,7) | 20,6 (16,9–24,1) | 38,5 (33,9–43,7) | 59,1 (56,3–62,3) | 34,8 (28,5–41,3) | 89,8 (85,8–92,8) |
| Vergleich: MoFlow Teacher D2a (Seed 42) | 20,1 (17,6–22,4) | 8,8 (7,0–10,7) | 33,5 (28,1–38,9) | 37,6 (32,3–43,6) | 71,1 (67,7–74,3) | 47,1 (39,8–54,4) | 86,8 (82,9–90,1) |

† Ziel der Regel, kein unabhängiges Prüfmaß: Die Vorausschau wählt Vorschläge, die diese Kontaktgrenze einhalten. Das gilt auch für die Gegenbegegnungen, weil dort dieselbe Grenze zählt.

Kontrolle mit einem Fenster je Paar (5159 Paare; je Aufnahme und Personenpaar die Gegenbegegnung mit der Zeit bis zum Zusammentreffen am nächsten an 2 s):

| Quelle | Kontakt [%] | kontaktfreie Passagen (Nenner) [%] | rechts unter den kontaktfreien Passagen [%] | gleiche Seite wie echt [%] |
|---|---|---|---|---|
| echte Bahnen | 1,0 (0,7–1,3) | 93,3 (91,7–95,0) | 46,4 (41,8–52,1) | – |
| konstante Geschwindigkeit | 24,9 (23,5–26,4) | 69,5 (67,7–71,6) | 45,7 (40,5–52,0) | 87,1 (85,2–89,4) |
| MoFlow Student (aus D1) | 15,6 (13,4–18,4) | 78,9 (75,1–82,0) | 49,5 (45,0–54,5) | 93,1 (90,5–95,1) |
| MoFlow Teacher D1 (Seeds 42, 43) | 14,7 (12,8–17,0) | 79,8 (76,6–82,6) | 48,5 (43,8–53,6) | 91,9 (89,3–93,9) |
| SPDiff | 19,5 (17,7–21,8) | 75,7 (73,1–77,9) | 46,9 (41,5–53,2) | 94,7 (93,4–95,9) |
| Social-GRU | 14,4 (12,1–17,3) | 81,2 (77,6–84,3) | 47,1 (42,0–52,9) | 97,2 (96,3–98,1) |
| Agenten-Policy 6 m (Seeds 42–46) | 5,7 (4,8–6,8) | 88,1 (85,5–90,4) | 47,9 (42,7–53,7) | 95,0 (93,9–96,2) |
| Ego-MoFlow (20 Welten) | 5,2 (4,6–5,7) † | 86,1 (83,6–88,6) | 47,6 (43,2–52,5) | 91,8 (90,0–93,3) |
| Ego-MoFlow (eine Welt) | 5,0 (4,1–5,8) † | 87,3 (85,1–89,5) | 47,7 (42,9–52,9) | 92,7 (91,0–94,1) |
| CAT-K A ohne Vorausschau (20 Welten) | 24,2 (22,1–27,0) | 70,1 (66,9–72,7) | 47,1 (42,1–52,0) | 92,9 (91,0–94,4) |
| CAT-K A ohne Vorausschau (eine Welt) | 24,0 (21,0–27,8) | 72,4 (68,1–76,0) | 54,9 (49,7–60,1) | 95,1 (93,1–96,6) |
| vor CAT-K (20 Welten) | 25,7 (23,5–28,6) | 67,7 (63,6–70,9) | 47,1 (42,2–51,9) | 93,6 (91,8–95,1) |
| vor CAT-K (eine Welt) | 25,8 (22,8–29,2) | 69,5 (64,6–73,6) | 54,9 (49,6–60,1) | 95,3 (93,5–96,8) |
| CAT-K B (20 Welten) | 24,5 (23,3–25,9) | 70,0 (68,0–71,8) | 47,6 (43,4–51,8) | 88,3 (85,6–90,3) |
| CAT-K B (eine Welt) | 24,2 (21,8–27,2) | 67,3 (63,4–70,6) | 36,9 (31,2–42,8) | 93,5 (90,4–95,7) |
| Vergleich: MoFlow Teacher D2a (Seed 42) | 17,7 (15,8–19,7) | 77,5 (74,4–80,2) | 46,6 (41,0–52,5) | 90,7 (87,2–93,3) |

Kontrolle je Strom: Wer weicht aus? Seitliche Abweichung jeder Person zum Zeitpunkt des kleinsten Abstands, bezogen auf ihre eigene beobachtete Laufrichtung, auf den kontaktfreien Passagen; „weicht aus“ ab 5 cm.

| Quelle | +x-Strom: weicht nach rechts aus [%] | +x-Strom: weicht nach links aus [%] | +x-Strom: Abweichung nach rechts [cm] | -x-Strom: weicht nach rechts aus [%] | -x-Strom: weicht nach links aus [%] | -x-Strom: Abweichung nach rechts [cm] |
|---|---|---|---|---|---|---|
| echte Bahnen | 38,5 (33,5–45,0) | 43,6 (37,6–49,3) | −3,0 (−7,8–3,1) | 37,5 (32,3–42,2) | 42,8 (37,8–48,6) | −1,5 (−6,0–2,5) |
| konstante Geschwindigkeit | 40,9 (38,7–43,4) | 44,7 (42,1–46,9) | −1,5 (−4,0–1,4) | 41,1 (38,6–43,4) | 43,5 (41,2–46,1) | −1,1 (−3,8–1,5) |
| MoFlow Student (aus D1) | 39,2 (32,3–46,1) | 37,5 (29,7–46,6) | 0,1 (−6,7–6,0) | 39,3 (33,0–45,8) | 37,4 (31,8–43,1) | 1,1 (−3,7–5,5) |
| MoFlow Teacher D1 (Seeds 42, 43) | 39,8 (32,6–47,3) | 38,8 (31,1–48,0) | 0,2 (−7,2–6,8) | 39,4 (33,8–45,2) | 39,0 (33,3–44,7) | 0,6 (−4,3–5,0) |
| SPDiff | 43,7 (38,0–50,4) | 35,2 (29,0–41,3) | 4,2 (−0,7–9,8) | 33,7 (29,9–37,8) | 43,7 (39,3–48,1) | −4,0 (−7,1–−0,9) |
| Social-GRU | 36,9 (30,1–43,9) | 40,6 (32,8–49,2) | −2,0 (−7,7–3,4) | 38,3 (32,7–43,2) | 36,6 (31,4–43,1) | 0,9 (−3,0–4,0) |
| Agenten-Policy 6 m (Seeds 42–46) | 38,9 (32,8–45,6) | 40,8 (33,7–48,0) | −1,7 (−7,4–4,3) | 40,9 (35,1–45,3) | 37,1 (32,1–44,0) | 1,7 (−2,8–4,9) |
| Ego-MoFlow (20 Welten) | 38,0 (33,5–43,0) | 41,9 (36,9–47,3) | −0,9 (−5,4–3,8) | 40,8 (35,2–45,5) | 39,1 (34,3–45,1) | 1,1 (−3,5–4,9) |
| Ego-MoFlow (eine Welt) | 39,7 (34,5–45,4) | 38,6 (32,6–45,0) | 0,7 (−4,0–5,4) | 41,4 (34,4–47,3) | 36,2 (31,0–42,9) | 2,4 (−2,2–6,2) |
| CAT-K A ohne Vorausschau (20 Welten) | 38,3 (32,8–43,5) | 39,5 (33,9–46,1) | 0,1 (−4,8–4,7) | 40,4 (35,0–45,4) | 37,2 (32,5–42,9) | 1,3 (−3,1–5,0) |
| CAT-K A ohne Vorausschau (eine Welt) | 45,6 (38,4–52,7) | 28,4 (21,4–36,3) | 6,3 (1,3–10,8) | 47,4 (39,5–54,6) | 24,9 (19,5–31,7) | 6,8 (2,1–10,9) |
| vor CAT-K (20 Welten) | 36,0 (30,7–41,2) | 39,9 (34,5–46,0) | −0,5 (−4,8–3,3) | 40,6 (35,3–45,4) | 34,3 (29,8–39,8) | 2,0 (−1,5–5,0) |
| vor CAT-K (eine Welt) | 42,7 (35,9–49,1) | 29,1 (22,4–37,0) | 5,2 (0,9–9,1) | 46,9 (40,1–53,0) | 22,4 (17,8–28,7) | 6,1 (2,7–9,1) |
| CAT-K B (20 Welten) | 40,6 (36,4–44,7) | 40,6 (35,9–45,7) | −0,2 (−4,9–4,1) | 42,1 (37,9–46,1) | 38,6 (34,9–42,9) | 1,7 (−2,3–5,2) |
| CAT-K B (eine Welt) | 16,0 (11,5–21,4) | 60,3 (52,2–68,2) | −17,0 (−23,9–−10,5) | 34,8 (27,8–41,6) | 36,8 (30,8–43,3) | −0,1 (−4,7–4,1) |
| Vergleich: MoFlow Teacher D2a (Seed 42) | 36,8 (29,7–44,1) | 41,0 (33,2–50,0) | −1,8 (−9,5–4,6) | 37,0 (30,3–43,9) | 42,2 (34,9–50,5) | −1,8 (−8,3–3,9) |

## Modellvergleiche

Unterschied A − B auf denselben Personen und denselben Bootstrap-Ziehungen, in Klammern der 95-%-Bereich. Alle Paare standen vor dem test-Lauf fest, nach Kenntnis der val-Zahlen (`docs/Modellvergleiche_Festlegung_2026-12-25.md`). Bezug ist je Maß das auf val beste Modell; auf test bleiben die Paare gleich. Kleiner ist bei allen Maßen außer der Streuung besser, ein positiver Wert spricht also für B.

Die Bereiche sind nicht für Mehrfachvergleiche korrigiert. Mit dem Abschnitt zur Vorausschau sind es 60; auch ohne echten Unterschied schließt im Mittel etwa jeder zwanzigste die Null aus. Sie beschreiben die Schwankung innerhalb der Aufnahmen bei festen Trainingsständen. Rechts stehen deshalb die Werte je Aufnahme, in der Reihenfolge `bot-300-075-075` / `bot-360-120-120v2` / `bot-360-160-160`.

### Hauptvergleiche

| Vergleich A − B | Maß | Unterschied | je Aufnahme | Null im Bereich |
|---|---|---|---|---|
| **Energy Score gegen SPDiff** |  |  |  |  |
| Social-GRU − SPDiff | Energy Score [cm] | +4,8 (+4,4 bis +5,3) | +5,8 / +5,2 / +4,5 | nein |
| Agenten-Policy 6 m (Seeds 42–46) − SPDiff | Energy Score [cm] | +5,1 (+4,6 bis +5,6) | +6,4 / +5,4 / +4,7 | nein |
| MoFlow Teacher D1 (Seeds 42, 43) − SPDiff | Energy Score [cm] | +5,0 (+4,1 bis +5,9) | +4,0 / +4,9 / +5,3 | nein |
| MoFlow Student (aus D1) − SPDiff | Energy Score [cm] | +8,6 (+7,6 bis +9,8) | +7,8 / +9,3 / +8,4 | nein |
| Ego-MoFlow (20 Welten) − SPDiff | Energy Score [cm] | +4,5 (+3,5 bis +5,3) | +1,5 / +4,3 / +5,1 | nein |
| Ego-MoFlow (eine Welt) − SPDiff | Energy Score [cm] | +15,6 (+14,7 bis +16,5) | +13,4 / +16,7 / +15,5 | nein |
| **ADE gegen Social-GRU, nur Modelle mit einer Vorhersage** |  |  |  |  |
| Agenten-Policy 6 m (Seeds 42–46) − Social-GRU | ADE [cm] | +0,2 (−0,3 bis +0,8) | +0,6 / +0,3 / +0,1 | **ja** |
| Ego-MoFlow (eine Welt) − Social-GRU | ADE [cm] | +10,7 (+10,1 bis +11,4) | +7,6 / +11,5 / +11,0 | nein |
| **Kontakt gegen Agenten-Policy, nur Modelle ohne Kontaktregel** |  |  |  |  |
| Social-GRU − Agenten-Policy 6 m (Seeds 42–46) | Kontakt [Prozentpunkte] | +19,3 (+16,5 bis +22,1) | +19,8 / +24,0 / +17,1 | nein |
| SPDiff − Agenten-Policy 6 m (Seeds 42–46) | Kontakt [Prozentpunkte] | +38,7 (+36,1 bis +40,8) | +28,1 / +44,7 / +38,3 | nein |
| MoFlow Teacher D1 (Seeds 42, 43) − Agenten-Policy 6 m (Seeds 42–46) | Kontakt [Prozentpunkte] | +24,7 (+22,2 bis +26,9) | +16,4 / +27,3 / +25,2 | nein |
| MoFlow Student (aus D1) − Agenten-Policy 6 m (Seeds 42–46) | Kontakt [Prozentpunkte] | +18,0 (+15,7 bis +20,2) | +13,9 / +24,4 / +16,1 | nein |
| **Hinter der Wand gegen Agenten-Policy** |  |  |  |  |
| Social-GRU − Agenten-Policy 6 m (Seeds 42–46) | hinter der Wand [Prozentpunkte] | +0,31 (+0,05 bis +0,70) | +1,85 / +0,04 / +0,13 | nein |
| SPDiff − Agenten-Policy 6 m (Seeds 42–46) | hinter der Wand [Prozentpunkte] | +1,65 (+1,28 bis +2,07) | +2,92 / +1,16 / +1,61 | nein |
| MoFlow Teacher D1 (Seeds 42, 43) − Agenten-Policy 6 m (Seeds 42–46) | hinter der Wand [Prozentpunkte] | +0,45 (+0,31 bis +0,64) | +1,39 / +0,16 / +0,39 | nein |
| MoFlow Student (aus D1) − Agenten-Policy 6 m (Seeds 42–46) | hinter der Wand [Prozentpunkte] | +0,14 (+0,05 bis +0,25) | +0,27 / +0,05 / +0,15 | nein |
| Ego-MoFlow (20 Welten) − Agenten-Policy 6 m (Seeds 42–46) | hinter der Wand [Prozentpunkte] | +4,27 (+3,39 bis +5,02) | +5,11 / +2,78 / +4,76 | nein |
| Ego-MoFlow (eine Welt) − Agenten-Policy 6 m (Seeds 42–46) | hinter der Wand [Prozentpunkte] | +0,68 (+0,43 bis +0,98) | +1,67 / +0,73 / +0,46 | nein |
| **Feinabstimmung mit CAT-K gegen vorher, beide ohne Vorausschau** |  |  |  |  |
| CAT-K A ohne Vorausschau (20 Welten) − vor CAT-K (20 Welten) | Energy Score [cm] | −1,5 (−2,5 bis −0,6) | −6,0 / −1,7 / −0,4 | nein |
| CAT-K A ohne Vorausschau (20 Welten) − vor CAT-K (20 Welten) | ADE [cm] | +0,9 (−0,1 bis +1,7) | −4,0 / +0,8 / +1,8 | **ja** |
| CAT-K A ohne Vorausschau (20 Welten) − vor CAT-K (20 Welten) | Kontakt [Prozentpunkte] | +2,9 (+2,4 bis +3,4) | +1,9 / +3,7 / +2,7 | nein |
| CAT-K A ohne Vorausschau (20 Welten) − vor CAT-K (20 Welten) | hinter der Wand [Prozentpunkte] | +0,44 (+0,30 bis +0,59) | +0,83 / +0,18 / +0,49 | nein |
| CAT-K A ohne Vorausschau (eine Welt) − vor CAT-K (eine Welt) | ADE [cm] | −1,1 (−2,3 bis +0,1) | −6,8 / −1,4 / +0,2 | **ja** |
| CAT-K A ohne Vorausschau (eine Welt) − vor CAT-K (eine Welt) | Kontakt [Prozentpunkte] | +0,9 (+0,1 bis +2,0) | +1,8 / +0,6 / +0,9 | nein |
| CAT-K A ohne Vorausschau (eine Welt) − vor CAT-K (eine Welt) | hinter der Wand [Prozentpunkte] | +0,01 (−0,05 bis +0,06) | −0,09 / +0,04 / +0,01 | **ja** |

### Ergänzende Vergleiche

| Vergleich A − B | Maß | Unterschied | je Aufnahme | Null im Bereich |
|---|---|---|---|---|
| **Energy Score gegen Social-GRU** |  |  |  |  |
| MoFlow Teacher D1 (Seeds 42, 43) − Social-GRU | Energy Score [cm] | +0,2 (−0,6 bis +1,0) | −1,7 / −0,3 / +0,7 | **ja** |
| Ego-MoFlow (20 Welten) − Social-GRU | Energy Score [cm] | −0,4 (−1,2 bis +0,3) | −4,2 / −0,8 / +0,6 | **ja** |
| **SPDiff gegen MoFlow-Teacher** |  |  |  |  |
| SPDiff − MoFlow Teacher D1 (Seeds 42, 43) | Kontakt [Prozentpunkte] | +14,0 (+12,1 bis +16,1) | +11,7 / +17,3 / +13,0 | nein |
| SPDiff − MoFlow Teacher D1 (Seeds 42, 43) | hinter der Wand [Prozentpunkte] | +1,20 (+0,87 bis +1,55) | +1,53 / +0,99 / +1,22 | nein |
| **MoFlow-Student gegen Teacher** |  |  |  |  |
| MoFlow Student (aus D1) − MoFlow Teacher D1 (Seeds 42, 43) | Energy Score [cm] | +3,6 (+3,0 bis +4,4) | +3,8 / +4,4 / +3,2 | nein |
| MoFlow Student (aus D1) − MoFlow Teacher D1 (Seeds 42, 43) | ADE [cm] | −2,6 (−3,2 bis −1,9) | −2,0 / −2,1 / −3,0 | nein |
| MoFlow Student (aus D1) − MoFlow Teacher D1 (Seeds 42, 43) | Streuung [cm] | −12,4 (−12,9 bis −11,9) | −11,5 / −13,0 / −12,3 | nein |
| MoFlow Student (aus D1) − MoFlow Teacher D1 (Seeds 42, 43) | Kontakt [Prozentpunkte] | −6,7 (−8,7 bis −4,3) | −2,5 / −2,9 / −9,2 | nein |
| MoFlow Student (aus D1) − MoFlow Teacher D1 (Seeds 42, 43) | hinter der Wand [Prozentpunkte] | −0,32 (−0,43 bis −0,23) | −1,12 / −0,11 / −0,25 | nein |
| **MoFlow-Teacher D1 gegen D2a** |  |  |  |  |
| MoFlow Teacher D1 (Seeds 42, 43) − Vergleich: MoFlow Teacher D2a (Seed 42) | Energy Score [cm] | +0,6 (−0,1 bis +1,3) | +0,8 / −0,6 / +1,1 | **ja** |
| MoFlow Teacher D1 (Seeds 42, 43) − Vergleich: MoFlow Teacher D2a (Seed 42) | ADE [cm] | +1,3 (+0,5 bis +2,0) | +1,6 / 0,0 / +1,8 | nein |
| MoFlow Teacher D1 (Seeds 42, 43) − Vergleich: MoFlow Teacher D2a (Seed 42) | Kontakt [Prozentpunkte] | −3,8 (−5,2 bis −2,4) | −2,9 / −6,4 / −2,8 | nein |
| MoFlow Teacher D1 (Seeds 42, 43) − Vergleich: MoFlow Teacher D2a (Seed 42) | hinter der Wand [Prozentpunkte] | −0,04 (−0,23 bis +0,16) | −0,20 / −0,40 / +0,16 | **ja** |
| **Ego-MoFlow, 20 Welten gegen eine Welt** |  |  |  |  |
| Ego-MoFlow (20 Welten) − Ego-MoFlow (eine Welt) | hinter der Wand [Prozentpunkte] | +3,60 (+2,73 bis +4,29) | +3,44 / +2,05 / +4,30 | nein |
| **Kontakt von Ego-MoFlow gegen Agenten-Policy** |  |  |  |  |
| Ego-MoFlow (20 Welten) − Agenten-Policy 6 m (Seeds 42–46) | Kontakt [Prozentpunkte] | −1,5 (−3,9 bis +0,3) † | −4,9 / −0,4 / −1,4 | **ja** |
| Ego-MoFlow (eine Welt) − Agenten-Policy 6 m (Seeds 42–46) | Kontakt [Prozentpunkte] | −5,3 (−7,5 bis −3,6) † | −5,5 / −3,8 / −5,9 | nein |
| **Kontakt gegen die echten Bahnen** |  |  |  |  |
| Agenten-Policy 6 m (Seeds 42–46) − echte Bahnen | Kontakt [Prozentpunkte] | +12,1 (+8,8 bis +15,7) | +16,2 / +13,7 / +10,6 | nein |
| Ego-MoFlow (eine Welt) − echte Bahnen | Kontakt [Prozentpunkte] | +6,8 (+4,9 bis +8,9) † | +10,7 / +9,8 / +4,7 | nein |
| **Konstante Geschwindigkeit gegen das jeweilige Bezugsmodell** |  |  |  |  |
| konstante Geschwindigkeit − SPDiff | Energy Score [cm] | +39,0 (+37,4 bis +40,8) | +33,8 / +38,0 / +40,4 | nein |
| konstante Geschwindigkeit − Social-GRU | ADE [cm] | +34,1 (+32,4 bis +36,0) | +28,1 / +32,8 / +35,9 | nein |
| konstante Geschwindigkeit − Agenten-Policy 6 m (Seeds 42–46) | Kontakt [Prozentpunkte] | +52,1 (+46,9 bis +55,6) | +32,3 / +54,3 / +55,1 | nein |
| konstante Geschwindigkeit − Agenten-Policy 6 m (Seeds 42–46) | hinter der Wand [Prozentpunkte] | +19,97 (+18,72 bis +21,55) | +24,61 / +21,80 / +18,26 | nein |

† Ziel der Regel, kein unabhängiges Prüfmaß: Die Vorausschau wählt Vorschläge, die diese Kontaktgrenze einhalten. Das gilt auch für die Gegenbegegnungen, weil dort dieselbe Grenze zählt.

Mit gegen ohne Vorausschau zählt ebenfalls zu den Hauptvergleichen und steht wegen der eigenen Lesart im nächsten Abschnitt.

## Gepaarte Unterschiede: mit gegen ohne Vorausschau

Derselbe Generator, dieselbe Zahl der Welten, dieselben Personen und Bootstrap-Ziehungen; Unterschied = mit Vorausschau minus ohne. Vergleich und Lesart standen am 11.12. vor dem ersten Lauf fest (`docs/Orakel_Vorabfestlegung_2026-12-11.md`). Die Festlegung vom 21.12. (`docs/Ego_MoFlow_Festlegung_2026-12-21.md`) übernimmt sie, nennt bei der Wand aber einen Unterschied statt eines Anteils; deshalb stehen beide Lesarten da.

| Vergleich | Energy Score [cm] | ADE, K = 1 [cm] | Streuung [cm] | Kontakt [Prozentpunkte] | Gegenbegegnungen mit Kontakt [Prozentpunkte] | hinter der Wand [Prozentpunkte] | Tempo relativ zum echten |
|---|---|---|---|---|---|---|---|
| Ego-MoFlow (20 Welten) − CAT-K A ohne Vorausschau (20 Welten) | +0,3 (−0,2 bis +0,8) | −2,9 (−3,5 bis −2,4) | −6,6 (−7,1 bis −5,9) | −53,0 (−54,5 bis −50,9) † | −21,7 (−23,6 bis −20,0) † | +2,49 (+1,91 bis +3,00) | −0,04 (−0,05 bis −0,03) |
| Ego-MoFlow (eine Welt) − CAT-K A ohne Vorausschau (eine Welt) | +0,2 (−0,5 bis +0,8) | +0,2 (−0,5 bis +0,8) | – | −40,3 (−43,3 bis −37,3) † | −22,9 (−26,4 bis −19,8) † | +0,48 (+0,28 bis +0,70) | −0,04 (−0,05 bis −0,02) |

† Ziel der Regel, kein unabhängiges Prüfmaß: Die Vorausschau wählt Vorschläge, die diese Kontaktgrenze einhalten. Das gilt auch für die Gegenbegegnungen, weil dort dieselbe Grenze zählt.

- **Ego-MoFlow (20 Welten) − CAT-K A ohne Vorausschau (20 Welten):** Energy Score gleich gut (Grenze ±1 cm); ADE nicht auffällig (ab +3 cm); Wand mit 4,32 % auffällig nach der Marke vom 24.12. (über 1 %, bis 4,00 m); mit dem früheren Bereich bis 4,25 m sind es 5,28 %, auffällig nach der Lesart vom 11.12. (über 2 %) und auffällig nach der vom 21.12. (ab +2 Prozentpunkten, hier +2,80 (+2,16 bis +3,35)).
- **Ego-MoFlow (eine Welt) − CAT-K A ohne Vorausschau (eine Welt):** Energy Score gleich gut (Grenze ±1 cm); ADE nicht auffällig (ab +3 cm); Wand mit 0,72 % nicht auffällig nach der Marke vom 24.12. (über 1 %, bis 4,00 m); mit dem früheren Bereich bis 4,25 m sind es 1,10 %, nicht auffällig nach der Lesart vom 11.12. (über 2 %) und nicht auffällig nach der vom 21.12. (ab +2 Prozentpunkten, hier +0,77 (+0,51 bis +1,04)).

## Vorgehen

- **Szenen:** 465 test-Szenen aus 3 Aufnahmen, unverändert; die Szenen liegen 0,4 s auseinander und überlappen fast ganz. Gleiche Modelle, Checkpoints und Zufallszahlen wie in der Ausdünnung bei 0 % (Modell-Seed 42 + Szenenindex); Pfade und SHA-256 werden vor dem Rechnen geprüft.
- **Wer zählt:** die Kohorte von Messung A (18349 Personeneinträge: volle echte Zukunft, zwei gültige letzte Punkte), wie in allen Abschlussrechnungen. Kontakt zählt unter diesen Personen.
- **K = 1 und K = 20:** Jede Zukunft ist einzeln gespeichert. K = 1 ist das Mittel über die Zukünfte; Teacher, Student und SPDiff ordnen ihre Zukünfte nicht nach Wahrscheinlichkeit, jede ist eine gleichberechtigte Ziehung. Social-GRU, Agenten-Policy und konstante Geschwindigkeit haben nur eine.
- **Bereich in Klammern:** 95 % aus 2000 Bootstrap-Ziehungen über Zeitblöcke von 8 s (25 Blöcke), je Aufnahme getrennt gezogen. Benachbarte Blöcke teilen Personen; der Bereich ist eher zu schmal.
- **Mehrere Seeds:** Teacher D1 (42, 43) und Agenten-Policy (42–46) stehen als Mittel ihrer Seeds; die Spanne der Seeds steht unten. Student, SPDiff, Social-GRU, Ego-MoFlow und D2a haben je einen Seed.
- **Ego-MoFlow:** Jede Person wählt in jedem Schritt einen von 20 Vorschlägen, dann gehen alle gleichzeitig (Closed-Loop, 12 Schritte). Mit Vorausschau zählen unter den 15 zentralsten Vorschlägen nur die, die über 2 s mindestens die Kontaktgrenze Abstand zu allen anderen halten; bei einer Welt gilt der zentralste davon, bei 20 Welten wird zufällig unter ihnen gezogen. Hält keiner die Grenze ein, gilt der mit dem größten Abstand. Ohne Vorausschau gilt bei einer Welt der zentralste Vorschlag (Medoid), bei 20 Welten wird zufällig unter den 15 zentralsten gezogen. „Vor CAT-K“ ist der Student vor der Feinabstimmung, „CAT-K B“ die Feinabstimmung ohne Formanker.
- **Vergleichszeile D2a:** kein Endmodell (Entscheidung E2, `AUSWAHLREGEL_E2.md`); sie zeigt, was die Vorab-Regel gewählt hätte. Aus test wird nichts nachgewählt.

## Einzelne Seeds und Spanne

Spanne: kleinster bis größter Seed.

### Genauigkeit

| Modell | ADE, K = 1 [m] | FDE, K = 1 [m] | minADE, K = 20 [m] | minFDE, K = 20 [m] |
|---|---|---|---|---|
| teacher_d1_s42 | 0,350 | 0,656 | 0,223 | 0,370 |
| teacher_d1_s43 | 0,364 | 0,678 | 0,234 | 0,389 |
| Spanne MoFlow Teacher D1 (Seeds 42, 43) | 0,350–0,364 | 0,656–0,678 | 0,223–0,234 | 0,370–0,389 |
| agent_s42 | 0,278 | 0,545 | – | – |
| agent_s43 | 0,281 | 0,560 | – | – |
| agent_s44 | 0,282 | 0,556 | – | – |
| agent_s45 | 0,275 | 0,543 | – | – |
| agent_s46 | 0,274 | 0,537 | – | – |
| Spanne Agenten-Policy 6 m (Seeds 42–46) | 0,274–0,282 | 0,537–0,560 | – | – |

### Bandbreite

| Modell | Energy Score [m] | Streuung der Zukünfte [m] | Streuung/ADE |
|---|---|---|---|
| teacher_d1_s42 | 0,271 | 0,157 | 0,45 |
| teacher_d1_s43 | 0,283 | 0,162 | 0,44 |
| Spanne MoFlow Teacher D1 (Seeds 42, 43) | 0,271–0,283 | 0,157–0,162 | 0,44–0,45 |
| agent_s42 | 0,278 | – | – |
| agent_s43 | 0,281 | – | – |
| agent_s44 | 0,282 | – | – |
| agent_s45 | 0,275 | – | – |
| agent_s46 | 0,274 | – | – |
| Spanne Agenten-Policy 6 m (Seeds 42–46) | 0,274–0,282 | – | – |

### Verhalten

| Modell | Kontakt [%] | Gegenbegegnungen mit Kontakt [%] | hinter der Wand [%] | Tempo relativ zum beobachteten (Median) | Tempo relativ zum echten (Median) |
|---|---|---|---|---|---|
| teacher_d1_s42 | 44,6 | 17,5 | 0,52 | 1,00 | 0,96 |
| teacher_d1_s43 | 45,5 | 17,4 | 0,48 | 1,01 | 0,96 |
| Spanne MoFlow Teacher D1 (Seeds 42, 43) | 44,6–45,5 | 17,4–17,5 | 0,48–0,52 | 1,00–1,01 | 0,96–0,96 |
| agent_s42 | 22,6 | 8,0 | 0,04 | 1,02 | 0,97 |
| agent_s43 | 17,5 | 5,0 | 0,04 | 1,02 | 0,97 |
| agent_s44 | 23,7 | 8,3 | 0,06 | 1,02 | 0,97 |
| agent_s45 | 17,3 | 5,2 | 0,04 | 1,02 | 0,96 |
| agent_s46 | 20,7 | 7,7 | 0,06 | 1,02 | 0,97 |
| Spanne Agenten-Policy 6 m (Seeds 42–46) | 17,3–23,7 | 5,0–8,3 | 0,04–0,06 | 1,02–1,02 | 0,96–0,97 |

## Aufnahmen getrennt

### Genauigkeit

| Aufnahme | Quelle | ADE, K = 1 [m] | FDE, K = 1 [m] | minADE, K = 20 [m] | minFDE, K = 20 [m] |
|---|---|---|---|---|---|
| bot-300-075-075 | konstante Geschwindigkeit | 0,579 (0,549–0,602) | 1,219 (1,168–1,280) | – | – |
| bot-300-075-075 | MoFlow Student (aus D1) | 0,338 (0,302–0,371) | 0,648 (0,571–0,729) | 0,301 (0,267–0,333) | 0,559 (0,487–0,637) |
| bot-300-075-075 | MoFlow Teacher D1 (Seeds 42, 43) | 0,357 (0,321–0,394) | 0,673 (0,602–0,758) | 0,232 (0,204–0,263) | 0,401 (0,347–0,474) |
| bot-300-075-075 | SPDiff | 0,377 (0,338–0,406) | 0,719 (0,640–0,779) | 0,184 (0,164–0,200) | 0,270 (0,242–0,295) |
| bot-300-075-075 | Social-GRU | 0,298 (0,268–0,323) | 0,554 (0,487–0,604) | – | – |
| bot-300-075-075 | Agenten-Policy 6 m (Seeds 42–46) | 0,305 (0,276–0,329) | 0,620 (0,567–0,658) | – | – |
| bot-300-075-075 | Ego-MoFlow (20 Welten) | 0,450 (0,416–0,477) | 0,852 (0,782–0,913) | 0,195 (0,171–0,214) | 0,258 (0,222–0,291) |
| bot-300-075-075 | Ego-MoFlow (eine Welt) | 0,374 (0,333–0,411) | 0,715 (0,632–0,796) | – | – |
| bot-300-075-075 | CAT-K A ohne Vorausschau (20 Welten) | 0,464 (0,432–0,489) | 0,862 (0,796–0,927) | 0,192 (0,175–0,206) | 0,245 (0,215–0,279) |
| bot-300-075-075 | CAT-K A ohne Vorausschau (eine Welt) | 0,369 (0,331–0,404) | 0,696 (0,617–0,780) | – | – |
| bot-300-075-075 | vor CAT-K (20 Welten) | 0,504 (0,464–0,541) | 1,022 (0,934–1,123) | 0,238 (0,214–0,260) | 0,406 (0,342–0,479) |
| bot-300-075-075 | vor CAT-K (eine Welt) | 0,438 (0,390–0,476) | 0,931 (0,824–1,039) | – | – |
| bot-300-075-075 | CAT-K B (20 Welten) | 0,516 (0,465–0,549) | 0,969 (0,870–1,027) | 0,195 (0,174–0,209) | 0,237 (0,209–0,258) |
| bot-300-075-075 | CAT-K B (eine Welt) | 0,409 (0,359–0,447) | 0,789 (0,683–0,875) | – | – |
| bot-300-075-075 | Vergleich: MoFlow Teacher D2a (Seed 42) | 0,341 (0,308–0,375) | 0,624 (0,552–0,706) | 0,228 (0,205–0,251) | 0,377 (0,330–0,426) |
| bot-360-120-120v2 | konstante Geschwindigkeit | 0,648 (0,605–0,695) | 1,314 (1,213–1,415) | – | – |
| bot-360-120-120v2 | MoFlow Student (aus D1) | 0,381 (0,360–0,406) | 0,736 (0,700–0,774) | 0,338 (0,317–0,363) | 0,630 (0,590–0,670) |
| bot-360-120-120v2 | MoFlow Teacher D1 (Seeds 42, 43) | 0,403 (0,381–0,430) | 0,770 (0,741–0,806) | 0,261 (0,244–0,285) | 0,456 (0,426–0,494) |
| bot-360-120-120v2 | SPDiff | 0,404 (0,371–0,444) | 0,773 (0,708–0,845) | 0,207 (0,189–0,228) | 0,331 (0,295–0,366) |
| bot-360-120-120v2 | Social-GRU | 0,320 (0,300–0,346) | 0,615 (0,569–0,666) | – | – |
| bot-360-120-120v2 | Agenten-Policy 6 m (Seeds 42–46) | 0,323 (0,299–0,352) | 0,659 (0,602–0,722) | – | – |
| bot-360-120-120v2 | Ego-MoFlow (20 Welten) | 0,490 (0,465–0,516) | 0,941 (0,909–0,970) | 0,236 (0,221–0,251) | 0,363 (0,338–0,386) |
| bot-360-120-120v2 | Ego-MoFlow (eine Welt) | 0,435 (0,405–0,466) | 0,847 (0,808–0,886) | – | – |
| bot-360-120-120v2 | CAT-K A ohne Vorausschau (20 Welten) | 0,516 (0,493–0,543) | 0,957 (0,933–0,988) | 0,230 (0,218–0,243) | 0,333 (0,310–0,353) |
| bot-360-120-120v2 | CAT-K A ohne Vorausschau (eine Welt) | 0,422 (0,391–0,458) | 0,804 (0,762–0,854) | – | – |
| bot-360-120-120v2 | vor CAT-K (20 Welten) | 0,508 (0,493–0,523) | 0,959 (0,927–0,990) | 0,246 (0,234–0,255) | 0,392 (0,353–0,426) |
| bot-360-120-120v2 | vor CAT-K (eine Welt) | 0,437 (0,418–0,462) | 0,849 (0,811–0,889) | – | – |
| bot-360-120-120v2 | CAT-K B (20 Welten) | 0,582 (0,557–0,610) | 1,084 (1,046–1,126) | 0,228 (0,216–0,240) | 0,291 (0,274–0,309) |
| bot-360-120-120v2 | CAT-K B (eine Welt) | 0,466 (0,447–0,483) | 0,910 (0,862–0,946) | – | – |
| bot-360-120-120v2 | Vergleich: MoFlow Teacher D2a (Seed 42) | 0,403 (0,379–0,423) | 0,771 (0,735–0,808) | 0,269 (0,250–0,289) | 0,473 (0,443–0,507) |
| bot-360-160-160 | konstante Geschwindigkeit | 0,611 (0,584–0,649) | 1,206 (1,136–1,318) | – | – |
| bot-360-160-160 | MoFlow Student (aus D1) | 0,307 (0,284–0,342) | 0,565 (0,512–0,650) | 0,275 (0,255–0,304) | 0,485 (0,440–0,559) |
| bot-360-160-160 | MoFlow Teacher D1 (Seeds 42, 43) | 0,337 (0,313–0,368) | 0,621 (0,575–0,685) | 0,213 (0,196–0,234) | 0,342 (0,305–0,388) |
| bot-360-160-160 | SPDiff | 0,322 (0,299–0,354) | 0,580 (0,532–0,652) | 0,164 (0,154–0,178) | 0,225 (0,205–0,253) |
| bot-360-160-160 | Social-GRU | 0,252 (0,237–0,273) | 0,454 (0,422–0,498) | – | – |
| bot-360-160-160 | Agenten-Policy 6 m (Seeds 42–46) | 0,253 (0,238–0,276) | 0,486 (0,454–0,536) | – | – |
| bot-360-160-160 | Ego-MoFlow (20 Welten) | 0,411 (0,392–0,437) | 0,768 (0,730–0,821) | 0,195 (0,189–0,205) | 0,275 (0,266–0,286) |
| bot-360-160-160 | Ego-MoFlow (eine Welt) | 0,362 (0,344–0,388) | 0,678 (0,642–0,729) | – | – |
| bot-360-160-160 | CAT-K A ohne Vorausschau (20 Welten) | 0,445 (0,423–0,475) | 0,817 (0,776–0,875) | 0,188 (0,178–0,203) | 0,249 (0,235–0,272) |
| bot-360-160-160 | CAT-K A ohne Vorausschau (eine Welt) | 0,365 (0,341–0,400) | 0,682 (0,634–0,752) | – | – |
| bot-360-160-160 | vor CAT-K (20 Welten) | 0,426 (0,401–0,462) | 0,775 (0,725–0,847) | 0,194 (0,180–0,214) | 0,267 (0,240–0,307) |
| bot-360-160-160 | vor CAT-K (eine Welt) | 0,363 (0,331–0,408) | 0,672 (0,607–0,763) | – | – |
| bot-360-160-160 | CAT-K B (20 Welten) | 0,512 (0,487–0,544) | 0,954 (0,906–1,012) | 0,197 (0,187–0,210) | 0,243 (0,229–0,263) |
| bot-360-160-160 | CAT-K B (eine Welt) | 0,397 (0,367–0,432) | 0,763 (0,701–0,856) | – | – |
| bot-360-160-160 | Vergleich: MoFlow Teacher D2a (Seed 42) | 0,320 (0,296–0,353) | 0,585 (0,537–0,652) | 0,205 (0,190–0,226) | 0,332 (0,300–0,376) |

### Bandbreite

| Aufnahme | Quelle | Energy Score [m] | Streuung der Zukünfte [m] | Streuung/ADE |
|---|---|---|---|---|
| bot-300-075-075 | konstante Geschwindigkeit | 0,579 (0,549–0,602) | – | – |
| bot-300-075-075 | MoFlow Student (aus D1) | 0,319 (0,284–0,352) | 0,038 (0,036–0,039) | 0,11 (0,10–0,12) |
| bot-300-075-075 | MoFlow Teacher D1 (Seeds 42, 43) | 0,281 (0,247–0,318) | 0,153 (0,143–0,159) | 0,43 (0,39–0,46) |
| bot-300-075-075 | SPDiff | 0,241 (0,214–0,262) | 0,273 (0,242–0,292) | 0,72 (0,69–0,75) |
| bot-300-075-075 | Social-GRU | 0,298 (0,268–0,323) | – | – |
| bot-300-075-075 | Agenten-Policy 6 m (Seeds 42–46) | 0,305 (0,276–0,329) | – | – |
| bot-300-075-075 | Ego-MoFlow (20 Welten) | 0,256 (0,225–0,284) | 0,388 (0,371–0,400) | 0,86 (0,80–0,92) |
| bot-300-075-075 | Ego-MoFlow (eine Welt) | 0,374 (0,333–0,411) | – | – |
| bot-300-075-075 | CAT-K A ohne Vorausschau (20 Welten) | 0,254 (0,227–0,279) | 0,420 (0,400–0,433) | 0,91 (0,85–0,96) |
| bot-300-075-075 | CAT-K A ohne Vorausschau (eine Welt) | 0,369 (0,331–0,404) | – | – |
| bot-300-075-075 | vor CAT-K (20 Welten) | 0,314 (0,276–0,348) | 0,380 (0,368–0,390) | 0,75 (0,71–0,81) |
| bot-300-075-075 | vor CAT-K (eine Welt) | 0,438 (0,390–0,476) | – | – |
| bot-300-075-075 | CAT-K B (20 Welten) | 0,250 (0,221–0,271) | 0,532 (0,476–0,573) | 1,03 (0,97–1,08) |
| bot-300-075-075 | CAT-K B (eine Welt) | 0,409 (0,359–0,447) | – | – |
| bot-300-075-075 | Vergleich: MoFlow Teacher D2a (Seed 42) | 0,273 (0,244–0,302) | 0,136 (0,122–0,149) | 0,40 (0,37–0,43) |
| bot-360-120-120v2 | konstante Geschwindigkeit | 0,648 (0,605–0,695) | – | – |
| bot-360-120-120v2 | MoFlow Student (aus D1) | 0,361 (0,340–0,385) | 0,040 (0,040–0,042) | 0,11 (0,10–0,11) |
| bot-360-120-120v2 | MoFlow Teacher D1 (Seeds 42, 43) | 0,317 (0,298–0,343) | 0,171 (0,163–0,177) | 0,42 (0,40–0,44) |
| bot-360-120-120v2 | SPDiff | 0,268 (0,245–0,296) | 0,272 (0,251–0,298) | 0,67 (0,65–0,69) |
| bot-360-120-120v2 | Social-GRU | 0,320 (0,300–0,346) | – | – |
| bot-360-120-120v2 | Agenten-Policy 6 m (Seeds 42–46) | 0,323 (0,299–0,352) | – | – |
| bot-360-120-120v2 | Ego-MoFlow (20 Welten) | 0,312 (0,293–0,332) | 0,356 (0,345–0,370) | 0,73 (0,71–0,75) |
| bot-360-120-120v2 | Ego-MoFlow (eine Welt) | 0,435 (0,405–0,466) | – | – |
| bot-360-120-120v2 | CAT-K A ohne Vorausschau (20 Welten) | 0,307 (0,289–0,329) | 0,417 (0,405–0,429) | 0,81 (0,79–0,83) |
| bot-360-120-120v2 | CAT-K A ohne Vorausschau (eine Welt) | 0,422 (0,391–0,458) | – | – |
| bot-360-120-120v2 | vor CAT-K (20 Welten) | 0,325 (0,310–0,340) | 0,366 (0,358–0,374) | 0,72 (0,70–0,75) |
| bot-360-120-120v2 | vor CAT-K (eine Welt) | 0,437 (0,418–0,462) | – | – |
| bot-360-120-120v2 | CAT-K B (20 Welten) | 0,293 (0,279–0,312) | 0,578 (0,550–0,602) | 0,99 (0,97–1,01) |
| bot-360-120-120v2 | CAT-K B (eine Welt) | 0,466 (0,447–0,483) | – | – |
| bot-360-120-120v2 | Vergleich: MoFlow Teacher D2a (Seed 42) | 0,324 (0,301–0,346) | 0,158 (0,150–0,164) | 0,39 (0,36–0,41) |
| bot-360-160-160 | konstante Geschwindigkeit | 0,611 (0,584–0,649) | – | – |
| bot-360-160-160 | MoFlow Student (aus D1) | 0,291 (0,269–0,323) | 0,033 (0,029–0,037) | 0,11 (0,10–0,11) |
| bot-360-160-160 | MoFlow Teacher D1 (Seeds 42, 43) | 0,259 (0,238–0,285) | 0,156 (0,147–0,168) | 0,46 (0,44–0,49) |
| bot-360-160-160 | SPDiff | 0,207 (0,191–0,228) | 0,231 (0,216–0,253) | 0,72 (0,70–0,73) |
| bot-360-160-160 | Social-GRU | 0,252 (0,237–0,273) | – | – |
| bot-360-160-160 | Agenten-Policy 6 m (Seeds 42–46) | 0,253 (0,238–0,276) | – | – |
| bot-360-160-160 | Ego-MoFlow (20 Welten) | 0,258 (0,249–0,272) | 0,307 (0,286–0,335) | 0,75 (0,72–0,77) |
| bot-360-160-160 | Ego-MoFlow (eine Welt) | 0,362 (0,344–0,388) | – | – |
| bot-360-160-160 | CAT-K A ohne Vorausschau (20 Welten) | 0,254 (0,240–0,276) | 0,381 (0,365–0,402) | 0,86 (0,83–0,87) |
| bot-360-160-160 | CAT-K A ohne Vorausschau (eine Welt) | 0,365 (0,341–0,400) | – | – |
| bot-360-160-160 | vor CAT-K (20 Welten) | 0,259 (0,238–0,288) | 0,335 (0,324–0,350) | 0,79 (0,75–0,82) |
| bot-360-160-160 | vor CAT-K (eine Welt) | 0,363 (0,331–0,408) | – | – |
| bot-360-160-160 | CAT-K B (20 Welten) | 0,253 (0,241–0,270) | 0,517 (0,490–0,550) | 1,01 (0,99–1,03) |
| bot-360-160-160 | CAT-K B (eine Welt) | 0,397 (0,367–0,432) | – | – |
| bot-360-160-160 | Vergleich: MoFlow Teacher D2a (Seed 42) | 0,248 (0,228–0,275) | 0,143 (0,133–0,158) | 0,45 (0,42–0,47) |

### Verhalten

| Aufnahme | Quelle | Kontakt [%] | Gegenbegegnungen mit Kontakt [%] | hinter der Wand [%] | Tempo relativ zum beobachteten (Median) | Tempo relativ zum echten (Median) |
|---|---|---|---|---|---|---|
| bot-300-075-075 | echte Bahnen | 2,4 (0,7–4,4) | 0,5 (0,0–2,0) | 0,00 (0,00–0,00) | 0,99 (0,96–1,02) | – |
| bot-300-075-075 | konstante Geschwindigkeit | 51,0 (36,3–60,2) | 24,5 (21,5–28,3) | 24,75 (22,99–27,97) | 1,00 (0,99–1,01) | 1,01 (1,00–1,04) |
| bot-300-075-075 | MoFlow Student (aus D1) | 32,6 (19,6–41,8) | 19,9 (14,9–29,3) | 0,41 (0,13–0,90) | 0,97 (0,95–0,99) | 0,98 (0,97–0,99) |
| bot-300-075-075 | MoFlow Teacher D1 (Seeds 42, 43) | 35,0 (22,0–44,1) | 19,1 (15,4–25,9) | 1,53 (0,98–2,44) | 0,97 (0,95–1,00) | 0,98 (0,97–1,00) |
| bot-300-075-075 | SPDiff | 46,8 (30,3–58,2) | 26,9 (24,8–31,1) | 3,06 (2,20–4,20) | 0,99 (0,97–1,01) | 1,00 (0,99–1,02) |
| bot-300-075-075 | Social-GRU | 38,4 (23,3–50,8) | 27,7 (22,4–34,7) | 1,99 (0,04–4,49) | 0,98 (0,96–1,00) | 0,99 (0,98–1,00) |
| bot-300-075-075 | Agenten-Policy 6 m (Seeds 42–46) | 18,7 (11,1–25,3) | 10,6 (7,4–13,6) | 0,15 (0,04–0,32) | 0,96 (0,95–0,98) | 0,97 (0,96–0,99) |
| bot-300-075-075 | Ego-MoFlow (20 Welten) | 13,7 (8,4–17,3) † | 7,3 (5,8–11,4) † | 5,26 (3,25–7,24) | 0,98 (0,96–1,00) | 0,99 (0,98–1,02) |
| bot-300-075-075 | Ego-MoFlow (eine Welt) | 13,2 (8,1–16,9) † | 7,4 (5,1–13,1) † | 1,81 (0,92–3,03) | 0,98 (0,96–1,00) | 0,99 (0,97–1,02) |
| bot-300-075-075 | CAT-K A ohne Vorausschau (20 Welten) | 56,5 (41,6–65,8) | 29,9 (26,7–36,1) | 3,24 (2,26–4,20) | 0,98 (0,96–1,00) | 0,99 (0,97–1,02) |
| bot-300-075-075 | CAT-K A ohne Vorausschau (eine Welt) | 47,9 (32,1–58,8) | 33,1 (29,2–40,5) | 0,95 (0,30–2,12) | 0,97 (0,96–1,00) | 0,99 (0,97–1,02) |
| bot-300-075-075 | vor CAT-K (20 Welten) | 54,6 (39,6–64,1) | 32,3 (29,4–37,8) | 2,41 (1,87–3,04) | 0,92 (0,90–0,96) | 0,93 (0,90–0,99) |
| bot-300-075-075 | vor CAT-K (eine Welt) | 46,1 (31,0–56,6) | 35,8 (31,8–42,1) | 1,04 (0,33–2,51) | 0,92 (0,90–0,95) | 0,93 (0,89–1,00) |
| bot-300-075-075 | CAT-K B (20 Welten) | 59,0 (43,6–68,0) | 27,0 (24,0–33,6) | 7,18 (4,27–9,79) | 0,99 (0,97–1,01) | 1,00 (0,98–1,02) |
| bot-300-075-075 | CAT-K B (eine Welt) | 50,6 (33,6–61,7) | 32,4 (25,8–42,3) | 1,81 (0,52–3,41) | 1,00 (0,98–1,03) | 1,01 (0,98–1,04) |
| bot-300-075-075 | Vergleich: MoFlow Teacher D2a (Seed 42) | 37,9 (23,1–48,1) | 22,2 (15,8–34,1) | 1,73 (0,75–2,79) | 0,98 (0,95–1,00) | 0,99 (0,98–1,00) |
| bot-360-120-120v2 | echte Bahnen | 5,6 (3,8–7,5) | 1,0 (0,6–1,7) | 0,00 (0,00–0,00) | 1,04 (0,97–1,12) | – |
| bot-360-120-120v2 | konstante Geschwindigkeit | 73,6 (66,6–78,6) | 23,5 (22,4–25,6) | 21,83 (20,03–24,27) | 1,00 (0,99–1,02) | 0,97 (0,92–1,02) |
| bot-360-120-120v2 | MoFlow Student (aus D1) | 43,7 (36,5–49,5) | 16,9 (12,7–22,4) | 0,07 (0,00–0,18) | 0,99 (0,95–1,03) | 0,97 (0,94–1,00) |
| bot-360-120-120v2 | MoFlow Teacher D1 (Seeds 42, 43) | 46,6 (40,1–51,8) | 15,1 (11,9–19,4) | 0,18 (0,07–0,38) | 1,00 (0,96–1,05) | 0,97 (0,95–1,00) |
| bot-360-120-120v2 | SPDiff | 64,0 (56,3–71,1) | 25,1 (22,4–28,8) | 1,18 (0,76–1,68) | 1,01 (0,97–1,06) | 0,98 (0,96–1,01) |
| bot-360-120-120v2 | Social-GRU | 43,3 (35,6–51,3) | 17,0 (13,0–22,1) | 0,06 (0,02–0,11) | 0,99 (0,95–1,05) | 0,97 (0,95–0,99) |
| bot-360-120-120v2 | Agenten-Policy 6 m (Seeds 42–46) | 19,3 (14,6–23,5) | 5,7 (3,4–8,7) | 0,02 (0,00–0,04) | 0,99 (0,93–1,06) | 0,96 (0,94–0,98) |
| bot-360-120-120v2 | Ego-MoFlow (20 Welten) | 19,0 (15,1–22,5) † | 5,3 (3,8–7,3) † | 2,80 (1,51–4,44) | 0,97 (0,94–1,02) | 0,95 (0,91–1,00) |
| bot-360-120-120v2 | Ego-MoFlow (eine Welt) | 15,5 (11,3–19,3) † | 5,0 (3,4–7,1) † | 0,76 (0,25–1,41) | 0,96 (0,93–1,02) | 0,95 (0,92–0,99) |
| bot-360-120-120v2 | CAT-K A ohne Vorausschau (20 Welten) | 74,3 (68,4–78,7) | 27,5 (23,7–32,7) | 1,12 (0,63–1,74) | 1,00 (0,97–1,05) | 0,98 (0,94–1,02) |
| bot-360-120-120v2 | CAT-K A ohne Vorausschau (eine Welt) | 59,2 (50,2–67,0) | 29,5 (24,9–36,3) | 0,16 (0,05–0,31) | 0,99 (0,96–1,05) | 0,97 (0,95–1,00) |
| bot-360-120-120v2 | vor CAT-K (20 Welten) | 70,6 (64,1–76,0) | 29,1 (25,5–33,9) | 0,95 (0,60–1,39) | 0,94 (0,91–0,99) | 0,92 (0,89–0,96) |
| bot-360-120-120v2 | vor CAT-K (eine Welt) | 58,6 (49,8–66,6) | 31,3 (27,6–37,7) | 0,12 (0,04–0,21) | 0,94 (0,90–0,98) | 0,92 (0,90–0,95) |
| bot-360-120-120v2 | CAT-K B (20 Welten) | 79,1 (73,7–82,4) | 25,6 (23,6–28,5) | 4,65 (2,89–6,70) | 1,01 (0,96–1,07) | 0,99 (0,97–1,01) |
| bot-360-120-120v2 | CAT-K B (eine Welt) | 63,2 (56,4–69,0) | 24,0 (19,3–30,0) | 1,08 (0,08–2,33) | 0,92 (0,89–0,98) | 0,90 (0,87–0,96) |
| bot-360-120-120v2 | Vergleich: MoFlow Teacher D2a (Seed 42) | 53,0 (47,7–57,8) | 17,6 (13,2–22,8) | 0,59 (0,22–0,98) | 0,99 (0,94–1,05) | 0,97 (0,95–0,99) |
| bot-360-160-160 | echte Bahnen | 10,6 (7,3–13,3) | 2,0 (1,2–2,7) | 0,00 (0,00–0,00) | 1,11 (0,98–1,24) | – |
| bot-360-160-160 | konstante Geschwindigkeit | 76,2 (67,9–80,3) | 22,5 (21,3–23,8) | 18,30 (16,79–20,33) | 1,04 (1,00–1,09) | 0,96 (0,89–1,02) |
| bot-360-160-160 | MoFlow Student (aus D1) | 37,2 (29,8–44,0) | 19,2 (16,0–22,9) | 0,19 (0,06–0,34) | 1,02 (0,93–1,11) | 0,92 (0,89–0,95) |
| bot-360-160-160 | MoFlow Teacher D1 (Seeds 42, 43) | 46,4 (38,3–52,2) | 18,4 (15,5–21,6) | 0,44 (0,27–0,67) | 1,04 (0,95–1,13) | 0,94 (0,91–0,98) |
| bot-360-160-160 | SPDiff | 59,4 (52,5–64,3) | 24,5 (21,5–27,9) | 1,66 (1,15–2,23) | 1,10 (0,99–1,21) | 0,99 (0,98–1,01) |
| bot-360-160-160 | Social-GRU | 38,3 (30,3–45,4) | 19,5 (15,7–22,9) | 0,17 (0,06–0,28) | 1,07 (0,96–1,20) | 0,98 (0,97–0,99) |
| bot-360-160-160 | Agenten-Policy 6 m (Seeds 42–46) | 21,1 (16,5–25,3) | 7,0 (6,1–8,1) | 0,04 (0,01–0,09) | 1,08 (0,95–1,21) | 0,97 (0,96–0,99) |
| bot-360-160-160 | Ego-MoFlow (20 Welten) | 19,7 (16,0–22,5) † | 6,7 (6,1–7,3) † | 4,80 (3,70–5,65) | 1,03 (0,96–1,11) | 0,94 (0,90–0,98) |
| bot-360-160-160 | Ego-MoFlow (eine Welt) | 15,2 (11,9–17,7) † | 6,3 (5,9–6,7) † | 0,50 (0,29–0,76) | 1,03 (0,95–1,13) | 0,93 (0,90–0,98) |
| bot-360-160-160 | CAT-K A ohne Vorausschau (20 Welten) | 73,8 (67,9–77,4) | 28,0 (25,3–31,0) | 1,86 (1,47–2,16) | 1,10 (1,01–1,20) | 1,00 (0,97–1,03) |
| bot-360-160-160 | CAT-K A ohne Vorausschau (eine Welt) | 55,2 (47,9–61,2) | 28,1 (23,3–33,3) | 0,14 (0,06–0,29) | 1,11 (1,01–1,23) | 1,00 (0,97–1,03) |
| bot-360-160-160 | vor CAT-K (20 Welten) | 71,1 (65,0–74,7) | 30,4 (27,2–33,3) | 1,38 (1,12–1,54) | 1,09 (0,98–1,19) | 0,97 (0,94–1,00) |
| bot-360-160-160 | vor CAT-K (eine Welt) | 54,3 (45,5–60,7) | 30,7 (25,6–35,8) | 0,13 (0,05–0,26) | 1,11 (0,99–1,23) | 0,97 (0,95–1,00) |
| bot-360-160-160 | CAT-K B (20 Welten) | 80,3 (74,1–83,3) | 26,8 (25,1–28,5) | 4,91 (3,85–6,05) | 1,17 (1,05–1,29) | 1,05 (1,02–1,08) |
| bot-360-160-160 | CAT-K B (eine Welt) | 48,6 (41,5–54,6) | 27,8 (25,4–29,8) | 2,85 (1,94–3,47) | 0,98 (0,92–1,05) | 0,89 (0,83–0,95) |
| bot-360-160-160 | Vergleich: MoFlow Teacher D2a (Seed 42) | 49,2 (42,4–54,1) | 21,2 (18,3–23,7) | 0,28 (0,17–0,36) | 1,06 (0,98–1,16) | 0,97 (0,95–1,00) |

### Seitenwahl

| Aufnahme | Quelle | Kontakt [%] | ohne Kontakt, keine Passage [%] | ohne Kontakt, rechts vorbei [%] | ohne Kontakt, links vorbei [%] | kontaktfreie Passagen (Nenner) [%] | rechts unter den kontaktfreien Passagen [%] | gleiche Seite wie echt [%] |
|---|---|---|---|---|---|---|---|---|
| bot-300-075-075 | echte Bahnen | 0,5 (0,0–2,0) | 0,6 (0,1–1,2) | 44,2 (32,8–58,2) | 54,6 (40,2–66,3) | 98,8 (97,5–99,8) | 44,8 (33,3–59,2) | – |
| bot-300-075-075 | konstante Geschwindigkeit | 24,5 (21,5–28,3) | 0,2 (0,1–0,4) | 34,3 (29,2–42,4) | 41,0 (33,7–45,5) | 75,3 (71,5–78,2) | 45,6 (39,4–55,4) | 82,0 (80,5–86,5) |
| bot-300-075-075 | MoFlow Student (aus D1) | 19,9 (14,9–29,3) | 0,8 (0,1–1,3) | 38,0 (27,8–50,0) | 41,4 (33,3–47,7) | 79,3 (70,5–84,4) | 47,9 (37,0–60,1) | 90,1 (87,3–92,7) |
| bot-300-075-075 | MoFlow Teacher D1 (Seeds 42, 43) | 19,1 (15,4–25,9) | 0,9 (0,0–1,4) | 37,9 (28,5–49,2) | 42,1 (33,9–47,8) | 80,0 (74,0–83,7) | 47,4 (37,3–59,5) | 90,1 (87,5–92,6) |
| bot-300-075-075 | SPDiff | 26,9 (24,8–31,1) | 0,1 (0,0–0,2) | 34,4 (24,0–41,5) | 38,5 (30,1–48,0) | 72,9 (68,8–75,0) | 47,2 (33,5–57,7) | 88,5 (86,5–92,2) |
| bot-300-075-075 | Social-GRU | 27,7 (22,4–34,7) | 0,2 (0,0–0,3) | 30,4 (19,9–44,2) | 41,8 (30,4–50,1) | 72,1 (65,1–77,5) | 42,1 (28,7–58,6) | 95,6 (93,1–98,3) |
| bot-300-075-075 | Agenten-Policy 6 m (Seeds 42–46) | 10,6 (7,4–13,6) | 1,3 (0,4–1,9) | 36,2 (29,1–50,1) | 51,9 (38,9–59,2) | 88,1 (85,2–91,7) | 41,1 (33,1–56,4) | 92,2 (89,0–96,5) |
| bot-300-075-075 | Ego-MoFlow (20 Welten) | 7,3 (5,8–11,4) † | 1,7 (0,3–2,6) | 41,0 (29,8–53,5) | 50,0 (37,2–60,7) | 91,0 (87,9–92,3) | 45,0 (33,1–59,0) | 87,3 (85,2–91,3) |
| bot-300-075-075 | Ego-MoFlow (eine Welt) | 7,4 (5,1–13,1) † | 1,7 (0,3–2,5) | 41,9 (29,2–56,3) | 49,0 (35,1–60,6) | 90,8 (86,1–93,0) | 46,1 (32,8–61,6) | 88,8 (87,0–92,0) |
| bot-300-075-075 | CAT-K A ohne Vorausschau (20 Welten) | 29,9 (26,7–36,1) | 1,4 (0,2–2,1) | 31,5 (22,3–37,3) | 37,1 (29,6–44,6) | 68,6 (63,5–71,7) | 45,9 (33,7–55,4) | 87,1 (84,6–89,6) |
| bot-300-075-075 | CAT-K A ohne Vorausschau (eine Welt) | 33,1 (29,2–40,5) | 1,3 (0,1–2,0) | 37,7 (26,9–45,8) | 27,9 (18,3–36,0) | 65,6 (59,4–69,2) | 57,4 (42,9–71,0) | 90,2 (89,3–92,1) |
| bot-300-075-075 | vor CAT-K (20 Welten) | 32,3 (29,4–37,8) | 3,5 (0,7–5,2) | 28,7 (23,4–33,7) | 35,4 (28,7–41,1) | 64,2 (61,0–66,8) | 44,8 (36,4–53,9) | 88,9 (86,8–91,9) |
| bot-300-075-075 | vor CAT-K (eine Welt) | 35,8 (31,8–42,1) | 3,1 (0,5–4,6) | 34,0 (26,9–40,2) | 27,2 (18,1–34,1) | 61,1 (57,0–64,8) | 55,6 (44,4–68,4) | 91,9 (89,7–95,2) |
| bot-300-075-075 | CAT-K B (20 Welten) | 27,0 (24,0–33,6) | 1,8 (0,2–2,6) | 33,8 (25,9–38,9) | 37,5 (31,5–43,3) | 71,2 (66,1–73,8) | 47,4 (37,7–54,9) | 81,2 (79,7–84,7) |
| bot-300-075-075 | CAT-K B (eine Welt) | 32,4 (25,8–42,3) | 1,8 (0,1–2,8) | 28,5 (22,7–34,4) | 37,3 (26,6–45,8) | 65,8 (57,6–72,1) | 43,3 (35,0–55,6) | 88,4 (85,2–92,2) |
| bot-300-075-075 | Vergleich: MoFlow Teacher D2a (Seed 42) | 22,2 (15,8–34,1) | 0,5 (0,1–0,9) | 39,2 (28,6–51,0) | 38,1 (29,1–41,8) | 77,3 (65,7–83,7) | 50,7 (41,5–62,9) | 88,9 (82,1–93,4) |
| bot-360-120-120v2 | echte Bahnen | 1,0 (0,6–1,7) | 8,5 (7,0–9,7) | 41,3 (29,5–55,6) | 49,1 (33,9–61,4) | 90,4 (89,2–91,7) | 45,7 (32,5–62,2) | – |
| bot-360-120-120v2 | konstante Geschwindigkeit | 23,5 (22,4–25,6) | 6,5 (3,9–8,6) | 34,4 (28,6–42,9) | 35,6 (28,4–40,8) | 70,1 (68,2–71,6) | 49,1 (41,5–59,9) | 80,6 (78,8–82,8) |
| bot-360-120-120v2 | MoFlow Student (aus D1) | 16,9 (12,7–22,4) | 7,9 (5,5–9,4) | 33,4 (25,7–40,6) | 41,8 (34,3–52,2) | 75,2 (71,4–78,8) | 44,5 (33,2–53,9) | 88,9 (80,6–94,5) |
| bot-360-120-120v2 | MoFlow Teacher D1 (Seeds 42, 43) | 15,1 (11,9–19,4) | 7,7 (5,5–8,9) | 34,0 (25,8–39,6) | 43,2 (35,3–54,8) | 77,3 (73,4–80,5) | 44,0 (32,0–52,2) | 88,8 (81,1–93,7) |
| bot-360-120-120v2 | SPDiff | 25,1 (22,4–28,8) | 7,3 (4,8–8,9) | 32,2 (23,8–42,6) | 35,4 (25,1–44,6) | 67,6 (66,0–69,3) | 47,6 (34,8–62,9) | 90,8 (88,6–92,8) |
| bot-360-120-120v2 | Social-GRU | 17,0 (13,0–22,1) | 7,4 (5,4–8,5) | 32,4 (22,3–43,2) | 43,2 (29,8–55,7) | 75,6 (72,3–78,9) | 42,9 (28,7–59,1) | 96,0 (95,1–97,1) |
| bot-360-120-120v2 | Agenten-Policy 6 m (Seeds 42–46) | 5,7 (3,4–8,7) | 10,9 (8,2–12,8) | 38,3 (26,5–52,4) | 45,1 (30,1–58,4) | 83,4 (80,9–86,1) | 45,9 (31,5–63,5) | 93,9 (91,7–96,1) |
| bot-360-120-120v2 | Ego-MoFlow (20 Welten) | 5,3 (3,8–7,3) † | 13,7 (8,7–18,7) | 36,7 (27,8–45,0) | 44,3 (32,7–54,7) | 81,0 (75,8–84,8) | 45,3 (33,9–57,2) | 88,8 (84,9–91,8) |
| bot-360-120-120v2 | Ego-MoFlow (eine Welt) | 5,0 (3,4–7,1) † | 12,4 (7,8–17,6) | 37,3 (27,9–46,4) | 45,2 (32,8–57,2) | 82,6 (77,7–86,6) | 45,2 (32,9–58,2) | 89,8 (86,1–92,4) |
| bot-360-120-120v2 | CAT-K A ohne Vorausschau (20 Welten) | 27,5 (23,7–32,7) | 9,0 (6,1–11,5) | 28,0 (20,0–34,6) | 35,5 (27,5–46,8) | 63,5 (58,2–67,5) | 44,1 (30,3–54,4) | 88,4 (82,9–91,8) |
| bot-360-120-120v2 | CAT-K A ohne Vorausschau (eine Welt) | 29,5 (24,9–36,3) | 6,9 (4,7–8,7) | 33,6 (23,8–41,5) | 30,0 (20,8–44,1) | 63,6 (57,3–69,0) | 52,9 (35,3–65,2) | 91,8 (84,4–95,5) |
| bot-360-120-120v2 | vor CAT-K (20 Welten) | 29,1 (25,5–33,9) | 13,1 (9,2–16,7) | 26,1 (18,8–32,3) | 31,7 (24,2–41,5) | 57,8 (52,4–61,8) | 45,1 (31,2–55,4) | 90,0 (85,5–93,1) |
| bot-360-120-120v2 | vor CAT-K (eine Welt) | 31,3 (27,6–37,7) | 11,4 (8,0–14,5) | 30,2 (21,8–37,5) | 27,1 (19,0–38,7) | 57,3 (51,3–62,1) | 52,8 (36,5–64,8) | 93,0 (87,6–96,1) |
| bot-360-120-120v2 | CAT-K B (20 Welten) | 25,6 (23,6–28,5) | 9,3 (7,0–11,0) | 29,1 (23,3–33,4) | 36,1 (30,4–43,6) | 65,2 (62,3–67,5) | 44,6 (34,9–51,7) | 82,4 (77,9–85,9) |
| bot-360-120-120v2 | CAT-K B (eine Welt) | 24,0 (19,3–30,0) | 14,3 (10,5–18,1) | 14,7 (11,5–19,2) | 47,0 (37,4–55,9) | 61,7 (53,8–68,4) | 23,8 (17,4–33,3) | 85,7 (76,2–91,6) |
| bot-360-120-120v2 | Vergleich: MoFlow Teacher D2a (Seed 42) | 17,6 (13,2–22,8) | 8,5 (6,1–9,8) | 28,6 (19,1–38,0) | 45,3 (34,7–57,9) | 73,9 (69,7–78,0) | 38,7 (24,7–52,4) | 84,5 (74,1–90,6) |
| bot-360-160-160 | echte Bahnen | 2,0 (1,2–2,7) | 13,6 (9,0–17,5) | 38,2 (33,8–43,9) | 46,2 (42,7–49,6) | 84,4 (80,7–89,0) | 45,2 (41,1–50,3) | – |
| bot-360-160-160 | konstante Geschwindigkeit | 22,5 (21,3–23,8) | 11,1 (9,3–12,3) | 31,0 (28,5–33,4) | 35,4 (33,1–38,3) | 66,4 (65,0–68,1) | 46,7 (42,9–50,1) | 78,6 (77,2–80,8) |
| bot-360-160-160 | MoFlow Student (aus D1) | 19,2 (16,0–22,9) | 12,1 (8,8–14,9) | 36,8 (30,8–43,3) | 31,8 (26,1–37,3) | 68,7 (62,9–73,9) | 53,7 (46,2–61,8) | 90,3 (86,3–94,0) |
| bot-360-160-160 | MoFlow Teacher D1 (Seeds 42, 43) | 18,4 (15,5–21,6) | 11,7 (8,5–14,8) | 36,5 (29,6–43,2) | 33,3 (27,3–38,8) | 69,8 (64,5–74,8) | 52,2 (44,3–60,7) | 88,6 (84,9–92,4) |
| bot-360-160-160 | SPDiff | 24,5 (21,5–27,9) | 9,6 (6,5–12,0) | 31,7 (26,8–38,2) | 34,2 (29,7–38,2) | 66,0 (61,4–70,6) | 48,1 (42,0–55,6) | 91,3 (88,2–93,7) |
| bot-360-160-160 | Social-GRU | 19,5 (15,7–22,9) | 8,1 (5,6–10,7) | 37,3 (31,4–43,2) | 35,1 (31,2–39,3) | 72,4 (66,7–78,3) | 51,5 (45,7–57,0) | 94,3 (92,1–96,3) |
| bot-360-160-160 | Agenten-Policy 6 m (Seeds 42–46) | 7,0 (6,1–8,1) | 14,0 (9,1–18,6) | 40,4 (33,6–46,8) | 38,7 (34,9–43,5) | 79,0 (73,8–84,5) | 51,1 (44,3–56,5) | 91,3 (89,2–93,6) |
| bot-360-160-160 | Ego-MoFlow (20 Welten) | 6,7 (6,1–7,3) † | 18,8 (15,8–21,7) | 38,2 (35,0–41,9) | 36,4 (32,0–41,4) | 74,5 (71,7–77,6) | 51,2 (46,1–56,4) | 88,1 (84,9–91,4) |
| bot-360-160-160 | Ego-MoFlow (eine Welt) | 6,3 (5,9–6,7) † | 16,6 (13,6–18,9) | 39,9 (35,6–44,3) | 37,2 (33,2–41,8) | 77,1 (74,6–80,3) | 51,7 (46,5–56,8) | 88,7 (85,4–92,0) |
| bot-360-160-160 | CAT-K A ohne Vorausschau (20 Welten) | 28,0 (25,3–31,0) | 10,4 (9,2–11,8) | 32,1 (28,0–36,6) | 29,4 (25,4–32,9) | 61,6 (57,7–65,0) | 52,2 (46,9–58,4) | 89,2 (85,2–92,2) |
| bot-360-160-160 | CAT-K A ohne Vorausschau (eine Welt) | 28,1 (23,3–33,3) | 6,7 (5,1–8,2) | 41,1 (34,7–47,1) | 24,1 (20,3–27,7) | 65,2 (58,6–71,3) | 63,0 (57,7–69,0) | 89,4 (85,3–92,9) |
| bot-360-160-160 | vor CAT-K (20 Welten) | 30,4 (27,2–33,3) | 10,8 (8,8–13,5) | 30,5 (25,7–34,9) | 28,3 (24,4–31,8) | 58,8 (53,7–63,3) | 51,9 (46,5–58,0) | 90,3 (86,7–92,9) |
| bot-360-160-160 | vor CAT-K (eine Welt) | 30,7 (25,6–35,8) | 7,1 (4,5–10,5) | 38,9 (31,9–45,4) | 23,3 (19,5–27,4) | 62,2 (53,9–69,8) | 62,5 (57,1–68,5) | 90,2 (86,1–93,2) |
| bot-360-160-160 | CAT-K B (20 Welten) | 26,8 (25,1–28,5) | 9,7 (8,3–11,3) | 33,4 (29,7–37,0) | 30,1 (26,5–33,5) | 63,5 (60,6–66,2) | 52,6 (47,7–57,9) | 85,0 (80,7–88,5) |
| bot-360-160-160 | CAT-K B (eine Welt) | 27,8 (25,4–29,8) | 15,2 (13,4–17,1) | 22,7 (17,5–27,6) | 34,3 (29,4–39,5) | 57,1 (54,4–59,6) | 39,8 (30,9–48,2) | 92,5 (88,2–95,4) |
| bot-360-160-160 | Vergleich: MoFlow Teacher D2a (Seed 42) | 21,2 (18,3–23,7) | 9,9 (7,6–12,8) | 35,3 (28,5–42,8) | 33,5 (27,2–38,8) | 68,9 (63,9–73,5) | 51,3 (42,7–60,4) | 87,9 (83,4–91,9) |

| Aufnahme | Szenen | Personeneinträge | davon streng | Gegenbegegnungen |
|---|---|---|---|---|
| bot-300-075-075 | 143 | 2206 | 1324 | 1693 |
| bot-360-120-120v2 | 131 | 4898 | 3573 | 7399 |
| bot-360-160-160 | 191 | 11245 | 9409 | 14285 |

## Kontrollen

### K = 1: Mittel über die Zukünfte gegen eine feste Zukunft

Feste Zukunft k je Szene nach der Regel aus H6 (Zufall aus [20261116, Szenenindex]). Beide schätzen denselben Fehler einer gezogenen Zukunft; die feste Zukunft trägt das Würfelglück einer einzelnen Ziehung.

| Modell | ADE, K = 1 [m] | ADE, feste Zukunft k [m] | FDE, K = 1 [m] | FDE, feste Zukunft k [m] |
|---|---|---|---|---|
| MoFlow Student (aus D1) | 0,331 (0,311–0,356) | 0,330 (0,311–0,355) | 0,621 (0,577–0,679) | 0,620 (0,576–0,678) |
| MoFlow Teacher D1 (Seeds 42, 43) | 0,357 (0,338–0,380) | 0,358 (0,339–0,381) | 0,667 (0,627–0,714) | 0,669 (0,628–0,717) |
| SPDiff | 0,351 (0,331–0,378) | 0,352 (0,332–0,380) | 0,648 (0,604–0,707) | 0,652 (0,606–0,713) |
| Ego-MoFlow (20 Welten) | 0,437 (0,419–0,459) | 0,436 (0,417–0,459) | 0,824 (0,788–0,869) | 0,822 (0,784–0,869) |
| CAT-K A ohne Vorausschau (20 Welten) | 0,466 (0,448–0,489) | 0,462 (0,443–0,487) | 0,860 (0,825–0,903) | 0,851 (0,814–0,898) |
| vor CAT-K (20 Welten) | 0,457 (0,435–0,483) | 0,453 (0,431–0,480) | 0,854 (0,807–0,911) | 0,846 (0,798–0,904) |
| CAT-K B (20 Welten) | 0,531 (0,511–0,555) | 0,530 (0,509–0,554) | 0,990 (0,952–1,033) | 0,988 (0,948–1,032) |
| Vergleich: MoFlow Teacher D2a (Seed 42) | 0,344 (0,325–0,369) | 0,344 (0,323–0,369) | 0,639 (0,597–0,691) | 0,638 (0,596–0,690) |

### Direkter Tempovergleich

Personeneinträge, die sich in Wirklichkeit gar nicht bewegen und deshalb herausfallen: 0. Quotienten über 10, die gekappt werden: 0. Bei 0 und 0 stehen beide Tempowerte auf denselben Personen, und die Kappung bleibt ohne Wirkung.

### Strenge Kohorte gegen frühere Auswertungen

Strenge Kohorte `target_mask` (volle Vergangenheit und Zukunft, 14306 Personeneinträge), wie in der Auswertung beim Training. Die früheren Dateien liegen neben den Checkpoints; ihr Zufall kann anders gezogen sein, deterministische Modelle müssen gleich herauskommen.

| Modell | Auswertung | ADE, K = 1 [m] | FDE, K = 1 [m] | minADE, K = 20 [m] | minFDE, K = 20 [m] |
|---|---|---|---|---|---|
| egomf_w6b_a | Endtabelle, streng | 0,379 | 0,719 | – | – |
| egomf_w6b_b | Endtabelle, streng | 0,410 | 0,800 | – | – |
| egomf_student | Endtabelle, streng | 0,379 | 0,723 | – | – |
| egomf_w6b_a_o2s_top15 | Endtabelle, streng | 0,381 | 0,731 | – | – |
| egomf_w6b_a_o2z_top15 | Endtabelle, streng | 0,435 | 0,831 | 0,205 | 0,296 |
| egomf_w6b_a_top15 | Endtabelle, streng | 0,466 | 0,872 | 0,197 | 0,268 |
| egomf_student_top15 | Endtabelle, streng | 0,447 | 0,836 | 0,203 | 0,292 |
| egomf_w6b_b_top15 | Endtabelle, streng | 0,533 | 1,010 | 0,203 | 0,254 |
| cvm | Endtabelle, streng | 0,626 | 1,266 | – | – |
| cvm | früher (`eval_val`, 7337 Personen) | 0,613 | 1,264 | – | – |
| student | Endtabelle, streng | 0,334 | 0,633 | 0,298 | 0,543 |
| student | früher (`student_D1_IMLE_gen_set_M_8_load_enc_GT_0.00_Chamfer_1.00_REG_M_bi2009_min_max_LR0.0001_WD0.01_BS2_EP50`, 7337 Personen) | 0,374 | 0,742 | 0,333 | 0,639 |
| teacher_d1_s42 | Endtabelle, streng | 0,350 | 0,663 | 0,225 | 0,377 |
| teacher_d1_s42 | früher (`D1_FM_S10_log_m1.6465_s1.5_dire_drop_None_m0.5_k20.0_IS_NN_S_REG_M_bi2009_min_max_LR0.0001_WD0.01_CLS_1.0_BS2_EP50`, 7337 Personen) | 0,399 | 0,787 | 0,268 | 0,494 |
| teacher_d1_s43 | Endtabelle, streng | 0,370 | 0,698 | 0,240 | 0,407 |
| teacher_d1_s43 | früher (`D1_FM_S10_log_m1.6465_s1.5_dire_drop_None_m0.5_k20.0_IS_NN_S_REG_M_bi2009_min_max_LR0.0001_WD0.01_CLS_1.0_BS2_EP50`, 7337 Personen) | 0,400 | 0,786 | 0,267 | 0,483 |
| gru | Endtabelle, streng | 0,275 | 0,515 | – | – |
| gru | früher (`eval_val`, 7337 Personen) | 0,294 | 0,566 | – | – |
| agent_s42 | Endtabelle, streng | 0,275 | 0,550 | – | – |
| agent_s43 | Endtabelle, streng | 0,281 | 0,570 | – | – |
| agent_s44 | Endtabelle, streng | 0,281 | 0,566 | – | – |
| agent_s45 | Endtabelle, streng | 0,273 | 0,548 | – | – |
| agent_s46 | Endtabelle, streng | 0,271 | 0,542 | – | – |
| spdiff | Endtabelle, streng | 0,346 | 0,652 | 0,176 | 0,256 |
| spdiff | früher (`comparison_val_9533380_20261027T082350`, 7337 Personen) | 0,363 | 0,705 | 0,188 | 0,295 |
| teacher_d2a | Endtabelle, streng | 0,348 | 0,655 | 0,229 | 0,390 |
| teacher_d2a | früher (`D2a_FM_S10_log_m1.6465_s1.5_dire_drop_None_m0.5_k20.0_IS_NN_S_REG_M_bi2009_min_max_LR0.0002_WD0.01_CLS_1.0_BS2_EP80`, 7337 Personen) | 0,383 | 0,753 | 0,287 | 0,542 |

### Abgleich mit der Ausdünnung bei 0 %

Entfällt auf test: Die Ausdünnung lief auf val. Die Gleichheit der Rechenwege ist dort geprüft.

## Rechenzeit

Nicht gemessen: Die Zeitmessung ist seit dem 22.12.2026 gestrichen (`docs/Endauswertung_Plan_2026-12-22.md`).

## Herkunft

- Gruppe `ego_medoid`: Lauf `6eb41486510da6a7`, geprüft gegen `outputs/ego_moflow/ego_moflow_w6b_20261205/vergleich_ausduennung/lauf_ego_moflow_w6b.json` (`62d1ebb7ddd06b3e`).
  - egomf_w6b_a: `outputs/ego_moflow/ego_moflow_w6b_20261205/w6b_a_seed42/checkpoints/last.pt` (SHA-256 aff9b9f3f931…)
  - egomf_w6b_b: `outputs/ego_moflow/ego_moflow_w6b_20261205/w6b_b_seed42/checkpoints/last.pt` (SHA-256 2c2169207226…)
  - Code der Schrittwahl: SHA-256 wie in `docs/Ego_MoFlow_Festlegung_2026-12-21.md`
- Gruppe `ego_medoid_alt`: Lauf `315b1d90649f9dda`, geprüft gegen `outputs/ego_moflow/ego_moflow_w6b_20261205/vergleich_ausduennung/lauf_ego_moflow.json` (`a33a08e430bc68d3`).
  - egomf_student: `outputs/ego_moflow/ego_moflow_20261205/student_seed42/checkpoints/last.pt` (SHA-256 2a802036ba00…)
  - Code der Schrittwahl: SHA-256 wie in `docs/Ego_MoFlow_Festlegung_2026-12-21.md`
- Gruppe `ego_voraus`: Lauf `67806011c5da1f22`, geprüft gegen `outputs/ego_moflow/ego_moflow_orakel_20261211/volle_szene/lauf_orakel.json` (`5c830ecc79f86f39`).
  - egomf_w6b_a_o2s_top15: `outputs/ego_moflow/ego_moflow_w6b_20261205/w6b_a_seed42/checkpoints/last.pt` (SHA-256 aff9b9f3f931…)
  - Code der Schrittwahl: SHA-256 wie in `docs/Ego_MoFlow_Festlegung_2026-12-21.md`
- Gruppe `ego_voraus_welten`: Lauf `410b729944333c79`, geprüft gegen `outputs/ego_moflow/ego_moflow_orakel_20261211/welten/lauf_welten.json` (`65c538b7ba7266d7`).
  - egomf_w6b_a_o2z_top15: `outputs/ego_moflow/ego_moflow_w6b_20261205/w6b_a_seed42/checkpoints/last.pt` (SHA-256 aff9b9f3f931…)
  - Code der Schrittwahl: SHA-256 wie in `docs/Ego_MoFlow_Festlegung_2026-12-21.md`
- Gruppe `ego_welten`: Lauf `7e3852e9b0871b24`, geprüft gegen `outputs/ego_moflow/ego_moflow_w6b_20261205/bandbreite_katze/lauf_katze_welten.json` (`91cd59c5260474f3`).
  - egomf_w6b_a_top15: `outputs/ego_moflow/ego_moflow_w6b_20261205/w6b_a_seed42/checkpoints/last.pt` (SHA-256 aff9b9f3f931…)
  - egomf_student_top15: `outputs/ego_moflow/ego_moflow_20261205/student_seed42/checkpoints/last.pt` (SHA-256 2a802036ba00…)
  - egomf_w6b_b_top15: `outputs/ego_moflow/ego_moflow_w6b_20261205/w6b_b_seed42/checkpoints/last.pt` (SHA-256 2c2169207226…)
  - Code der Schrittwahl: SHA-256 wie in `docs/Ego_MoFlow_Festlegung_2026-12-21.md`
- Gruppe `schnell`: Lauf `74fbf42591f24d90`, geprüft gegen `outputs/abschluss_20261115/ausduennung_10/lauf_schnell.json` (`2c6be97fc2442fbe`).
  - student: `outputs/moflow_objectives/student_d1_20261115/student_D1/student_D1_IMLE_gen_set_M_8_load_enc_GT_0.00_Chamfer_1.00_REG_M_bi2009_min_max_LR0.0001_WD0.01_BS2_EP50/models/checkpoint_last.pt` (SHA-256 f439f7e03256…)
  - teacher_d1_s42: `outputs/moflow_objectives/bi2009_d1_20261113/teacher_D1/D1_FM_S10_log_m1.6465_s1.5_dire_drop_None_m0.5_k20.0_IS_NN_S_REG_M_bi2009_min_max_LR0.0001_WD0.01_CLS_1.0_BS2_EP50/models/checkpoint_last.pt` (SHA-256 6b116b4a00c4…)
  - teacher_d1_s43: `outputs/moflow_objectives/bi2009_v0d1_seed43_20261113/teacher_D1/D1_FM_S10_log_m1.6465_s1.5_dire_drop_None_m0.5_k20.0_IS_NN_S_REG_M_bi2009_min_max_LR0.0001_WD0.01_CLS_1.0_BS2_EP50/models/checkpoint_last.pt` (SHA-256 a9293eec8a7f…)
  - gru: `downloads/simple_social_step/full_pairgate_seed42/checkpoint_best.pt` (SHA-256 ab850978086b…)
  - agent_s42: `outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed42/checkpoints/last.pt` (SHA-256 6430bfd98272…)
  - agent_s43: `outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed43/checkpoints/last.pt` (SHA-256 01730efcd760…)
  - agent_s44: `outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed44/checkpoints/last.pt` (SHA-256 dca4b801a9d2…)
  - agent_s45: `outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed45/checkpoints/last.pt` (SHA-256 f320f1646de0…)
  - agent_s46: `outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed46/checkpoints/last.pt` (SHA-256 ac86815444ab…)
- Gruppe `spdiff`: Lauf `7ce177e29ba4145e`, geprüft gegen `outputs/abschluss_20261115/ausduennung_10/lauf_spdiff.json` (`920d2cdbc4dde97a`).
  - spdiff: `outputs/spdiff_baseline/full_seed42_server_20261027/checkpoint_best.pt` (SHA-256 13b4a3ddf599…)
  - SPDiff: 20 Zukünfte, ddim mit 50 Schritten
- Gruppe `vergleich`: Lauf `8f34d2d0e3fb86f6`, geprüft gegen `outputs/moflow_d3_bau/pruefmasse_e2/lauf_e2.json` (`f17c8fc0fc60190b`).
  - teacher_d2a: `outputs/moflow_objectives/bi2009_d2_20261126/teacher_D2a/D2a_FM_S10_log_m1.6465_s1.5_dire_drop_None_m0.5_k20.0_IS_NN_S_REG_M_bi2009_min_max_LR0.0002_WD0.01_CLS_1.0_BS2_EP80/models/checkpoint_best_avg.pt` (SHA-256 8fd520a4c7b0…)
- Daten: test SHA-256 ed3ab407dcad…, train f5284dd50009…; Kontaktgrenze 0.2750649154186249 m (aus train)
- Endstand-Liste: `docs/Endstand_Liste_Testlauf_2026-12-23.json` (SHA-256 520af006746a…)
