# Kurzer Test: Bleibt ein Modell bei sich, wenn ein anderes die Entgegenkommenden bewegt?

25 val-Szenen (jede 12., in der beide Ströme ausgewertet werden), 805 Personen. Jede Person zählt je Gegner einmal. Regeln und Schwellen standen vor dem Lauf fest ([FESTLEGUNG.md](FESTLEGUNG.md), Nachtrag). Erzeugt von `kurztest.py`.

## Kurz gesagt

- **Bahnen:** Policy und Social-GRU bleiben fast bei ihrer Bahn: im Mittel 3,5 und 2,2 cm Unterschied zum Eigenlauf, weniger als das Trackingrauschen. Ego-MoFlow geht 13,9 cm anders, in 25 von 25 Szenen am stärksten. In jedem zehnten Fall sind es bei ihm mehr als 35 cm (nachträglich angesehen).
- **Ursache:** die Vorausschau, nicht das gelernte Netz. Dasselbe Netz ohne Vorausschau geht nur 3,9 cm anders.
- **ADE:** Hier sieht man davon nichts. Er ändert sich bei jedem Modell im Mittel um weniger als 1 cm.
- **Stabil heißt nicht besser:** Gegen die Social-GRU haben 26,2 % statt 15,9 % der Policy-Personen Kontakt mit dem Gegenstrom. Ego-MoFlow hat gegen jeden Gegner den wenigsten Kontakt (10,3 % und 13,2 %).

![Abstand zum Eigenlauf je Modell](bild_mittel.png)

## Bleibt die Bahn gleich?

| Modell | Entgegenkommende von | Δ_Gegner | ADE im Eigenlauf | ADE hier | Änderung ADE | Änderung FDE |
|---|---|---|---|---|---|---|
| Agenten-Policy | Social-GRU | 3,4 cm | 0,297 m | 0,298 m | +0,1 cm [−0,3; +0,5] | +0,4 cm [−0,9; +1,7] |
| Agenten-Policy | Ego-MoFlow | 3,6 cm | 0,297 m | 0,294 m | −0,3 cm [−0,7; +0,2] | −1,2 cm [−2,6; +0,2] |
| Social-GRU | Agenten-Policy | 1,8 cm | 0,284 m | 0,286 m | +0,2 cm [+0,1; +0,4] | +0,7 cm [+0,2; +1,2] |
| Social-GRU | Ego-MoFlow | 2,6 cm | 0,284 m | 0,288 m | +0,4 cm [+0,2; +0,6] | +1,1 cm [+0,4; +1,7] |
| Ego-MoFlow | Agenten-Policy | 14,3 cm | 0,388 m | 0,395 m | +0,7 cm [−0,4; +1,9] | +1,6 cm [−1,6; +4,7] |
| Ego-MoFlow | Social-GRU | 13,4 cm | 0,388 m | 0,387 m | −0,1 cm [−1,2; +1,0] | −0,0 cm [−2,7; +2,6] |
| Ego-MoFlow ohne Vorausschau | Agenten-Policy | 3,9 cm | 0,389 m | 0,395 m | +0,6 cm [−0,0; +1,1] | +2,0 cm [+0,2; +3,6] |
| Ego-MoFlow ohne Vorausschau | Social-GRU | 3,8 cm | 0,389 m | 0,395 m | +0,6 cm [−0,1; +1,2] | +1,8 cm [−0,1; +3,5] |

Δ_Gegner: mittlerer Abstand derselben Person zu ihrer Bahn im Eigenlauf, über 12 Schritte. ADE und FDE: Abstand zur Originalbahn, **im gemischten Lauf kein Gütemaß**. In Klammern der 95-%-Bereich über die Szenen.

## Was passiert dabei mit Kontakt und Wand?

| Modell | Entgegenkommende von | Kontakt mit Gegenstrom | Änderung in Punkten | Kontakt im eigenen Strom | Wand | Gegenstrom geht anders um |
|---|---|---|---|---|---|---|
| Agenten-Policy | Social-GRU | 15,9 % → 26,2 % | +10,3 [+6,6; +14,5] | 2,5 % → 3,2 % | 0,0 % → 0,0 % | 18,9 cm |
| Agenten-Policy | Ego-MoFlow | 15,9 % → 14,5 % | −1,4 [−6,2; +3,0] | 2,5 % → 3,0 % | 0,0 % → 0,0 % | 31,1 cm |
| Social-GRU | Agenten-Policy | 28,0 % → 21,7 % | −6,2 [−9,1; −3,1] | 3,5 % → 3,2 % | 0,7 % → 0,6 % | 18,9 cm |
| Social-GRU | Ego-MoFlow | 28,0 % → 14,8 % | −13,2 [−17,7; −9,3] | 3,5 % → 3,0 % | 0,7 % → 0,7 % | 30,4 cm |
| Ego-MoFlow | Agenten-Policy | 8,8 % → 10,3 % | +1,5 [−1,1; +3,7] | 0,9 % → 0,7 % | 1,2 % → 1,2 % | 30,2 cm |
| Ego-MoFlow | Social-GRU | 8,8 % → 13,2 % | +4,3 [+2,2; +6,6] | 0,9 % → 0,9 % | 1,2 % → 1,2 % | 29,7 cm |
| Ego-MoFlow ohne Vorausschau | Agenten-Policy | 40,0 % → 24,3 % | −15,7 [−21,3; −9,5] | 7,2 % → 6,8 % | 0,6 % → 0,4 % | 31,8 cm |
| Ego-MoFlow ohne Vorausschau | Social-GRU | 40,0 % → 32,8 % | −7,2 [−10,5; −3,2] | 7,2 % → 7,1 % | 0,6 % → 0,5 % | 29,6 cm |

Jeweils Eigenlauf → gemischter Lauf, Anteil der Personen. Letzte Spalte: wie weit die Entgegenkommenden selbst anders gehen als im Eigenlauf. Nur darauf kann ein Modell reagieren.

## Festgelegte Prüfung

1. Stabil (Δ_Gegner unter 5 cm und ADE ändert sich um weniger als 1 cm):
   - Agenten-Policy: gegen Social-GRU ja und gegen Ego-MoFlow ja
   - Social-GRU: gegen Agenten-Policy ja und gegen Ego-MoFlow ja
   - Ego-MoFlow: gegen Agenten-Policy nein und gegen Social-GRU nein
   - Ego-MoFlow ohne Vorausschau: gegen Agenten-Policy ja und gegen Social-GRU ja
2. Ego-MoFlow verändert sich in 25 von 25 Szenen stärker als Policy und Social-GRU (festgelegt: mindestens 20).
3. Ohne Vorausschau wäre das in 14 von 25 Szenen so.

## Nachtrag: MoFlow

**Kurz:** MoFlow geht im Mittel 5,0 cm (gegen die Policy) und 5,2 cm (gegen die Social-GRU) anders als im Eigenlauf, der ADE ändert sich um höchstens 0,1 cm. Nach der Regel von 5 cm ist es damit knapp nicht stabil. Ego-MoFlow weicht in 25 von 25 Szenen stärker ab.

MoFlow-Student mit `k = 1` (sagt 12 Schritte vorher, geht den ersten, sagt neu vorher), Welt 0, dieselben Szenen, Personen und Schwellen. Bezug ist der eigene Eigenlauf mit `k = 1`, nicht die normale Vorhersage aus der Endtabelle.

| Modell | Entgegenkommende von | Δ_Gegner | ADE im Eigenlauf | ADE hier | Änderung ADE | Änderung FDE |
|---|---|---|---|---|---|---|
| MoFlow (k = 1) | Agenten-Policy | 5,0 cm | 0,432 m | 0,433 m | +0,1 cm [−0,4; +0,5] | +0,8 cm [−0,8; +2,3] |
| MoFlow (k = 1) | Social-GRU | 5,2 cm | 0,432 m | 0,433 m | +0,1 cm [−0,3; +0,5] | +0,6 cm [−1,1; +2,2] |
| Agenten-Policy | MoFlow (k = 1) | 5,0 cm | 0,297 m | 0,304 m | +0,7 cm [+0,2; +1,2] | +2,3 cm [+0,8; +3,9] |
| Social-GRU | MoFlow (k = 1) | 2,8 cm | 0,284 m | 0,287 m | +0,3 cm [+0,1; +0,6] | +1,1 cm [+0,4; +1,8] |

| Modell | Entgegenkommende von | Kontakt mit Gegenstrom | Änderung in Punkten | Kontakt im eigenen Strom | Wand | Gegenstrom geht anders um |
|---|---|---|---|---|---|---|
| MoFlow (k = 1) | Agenten-Policy | 43,0 % → 25,5 % | −17,5 [−24,0; −10,9] | 2,2 % → 1,7 % | 2,7 % → 3,4 % | 35,2 cm |
| MoFlow (k = 1) | Social-GRU | 43,0 % → 34,8 % | −8,2 [−12,9; −3,5] | 2,2 % → 1,7 % | 2,7 % → 3,5 % | 32,3 cm |
| Agenten-Policy | MoFlow (k = 1) | 15,9 % → 31,4 % | +15,5 [+9,7; +21,2] | 2,5 % → 3,5 % | 0,0 % → 0,0 % | 35,5 cm |
| Social-GRU | MoFlow (k = 1) | 28,0 % → 38,8 % | +10,8 [+5,5; +15,6] | 3,5 % → 3,0 % | 0,7 % → 0,7 % | 32,2 cm |

Stabil nach derselben Regel:

- MoFlow (k = 1): gegen Agenten-Policy nein und gegen Social-GRU nein
- Agenten-Policy: gegen MoFlow (k = 1) ja
- Social-GRU: gegen MoFlow (k = 1) ja

## Nachtrag: SPDiff

**Kurz:** SPDiff geht im Mittel 4,7 cm (gegen die Policy) und 5,5 cm (gegen die Social-GRU) anders als im Eigenlauf, der ADE ändert sich um höchstens 0,5 cm. Nach der Regel von 5 cm ist es damit knapp nicht stabil. Ego-MoFlow weicht in 25 von 25 Szenen stärker ab.

SPDiff mit den Einstellungen der Endtabelle, davon die erste der 20 Zukünfte mit demselben Startrauschen in allen Läufen. Dieselben Szenen, Personen und Schwellen. Der Eigenlauf ist hier die normale Vorhersage, denn SPDiff sagt ohnehin Schritt für Schritt vorher.

| Modell | Entgegenkommende von | Δ_Gegner | ADE im Eigenlauf | ADE hier | Änderung ADE | Änderung FDE |
|---|---|---|---|---|---|---|
| SPDiff | Agenten-Policy | 4,7 cm | 0,349 m | 0,345 m | −0,3 cm [−0,6; −0,0] | −0,4 cm [−1,2; +0,5] |
| SPDiff | Social-GRU | 5,5 cm | 0,349 m | 0,353 m | +0,5 cm [+0,0; +0,9] | +1,5 cm [−0,1; +3,1] |
| Agenten-Policy | SPDiff | 4,0 cm | 0,297 m | 0,300 m | +0,3 cm [−0,2; +0,8] | +0,6 cm [−0,8; +2,0] |
| Social-GRU | SPDiff | 2,5 cm | 0,284 m | 0,285 m | +0,2 cm [+0,0; +0,3] | +0,6 cm [+0,0; +1,2] |

| Modell | Entgegenkommende von | Kontakt mit Gegenstrom | Änderung in Punkten | Kontakt im eigenen Strom | Wand | Gegenstrom geht anders um |
|---|---|---|---|---|---|---|
| SPDiff | Agenten-Policy | 42,2 % → 24,2 % | −18,0 [−22,1; −14,0] | 17,8 % → 16,3 % | 2,1 % → 1,7 % | 29,9 cm |
| SPDiff | Social-GRU | 42,2 % → 31,7 % | −10,6 [−13,7; −7,8] | 17,8 % → 17,8 % | 2,1 % → 2,0 % | 26,5 cm |
| Agenten-Policy | SPDiff | 15,9 % → 34,3 % | +18,4 [+12,2; +24,7] | 2,5 % → 3,5 % | 0,0 % → 0,0 % | 28,4 cm |
| Social-GRU | SPDiff | 28,0 % → 40,5 % | +12,5 [+7,6; +17,7] | 3,5 % → 3,6 % | 0,7 % → 0,7 % | 26,7 cm |

Stabil nach derselben Regel:

- SPDiff: gegen Agenten-Policy ja und gegen Social-GRU nein
- Agenten-Policy: gegen SPDiff ja
- Social-GRU: gegen SPDiff ja

## Gegenproben (alle bestanden)

- Agenten-Policy: Eigenlauf wie in der Endtabelle: 25-mal geprüft, größte Abweichung 0,0001 mm
- Social-GRU: Eigenlauf wie in der Endtabelle: 25-mal geprüft, größte Abweichung 0,0001 mm
- Ego-MoFlow: Eigenlauf wie in der Endtabelle: 25-mal geprüft, größte Abweichung 0,0001 mm
- Ego-MoFlow ohne Vorausschau: Eigenlauf wie in der Endtabelle: 25-mal geprüft, größte Abweichung 0,0001 mm
- Agenten-Policy: gegen sich wie der normale Rollout: 25-mal geprüft, bitgleich
- Social-GRU: gegen sich wie der normale Rollout: 25-mal geprüft, größte Abweichung 0,0019 mm
- Ego-MoFlow: gemischte Läufe Schritt für Schritt nachgerechnet: 12-mal geprüft, bitgleich
- Social-GRU: gemischte Läufe Schritt für Schritt nachgerechnet: 150-mal geprüft, größte Abweichung 0,0077 mm
- Agenten-Policy: gemischte Läufe Schritt für Schritt nachgerechnet: 150-mal geprüft, bitgleich
- Ego-MoFlow ohne Vorausschau: gemischte Läufe Schritt für Schritt nachgerechnet: 12-mal geprüft, bitgleich
- MoFlow (k = 1): Eigenlauf wie im Closed-Loop-Lauf vom 17.11.: 25-mal geprüft, größte Abweichung 0,0248 mm (Nachtrag MoFlow)
- Agenten-Policy: Eigenlauf wie in der Endtabelle: 25-mal geprüft, größte Abweichung 0,0001 mm (Nachtrag MoFlow)
- Social-GRU: Eigenlauf wie in der Endtabelle: 25-mal geprüft, größte Abweichung 0,0001 mm (Nachtrag MoFlow)
- Agenten-Policy: gegen sich wie der normale Rollout: 25-mal geprüft, bitgleich (Nachtrag MoFlow)
- Social-GRU: gegen sich wie der normale Rollout: 25-mal geprüft, größte Abweichung 0,0019 mm (Nachtrag MoFlow)
- MoFlow (k = 1): gegen sich wie der normale Rollout: 3-mal geprüft, bitgleich (Nachtrag MoFlow)
- Social-GRU: gemischte Läufe Schritt für Schritt nachgerechnet: 50-mal geprüft, größte Abweichung 0,0067 mm (Nachtrag MoFlow)
- MoFlow (k = 1): gemischte Läufe Schritt für Schritt nachgerechnet: 12-mal geprüft, bitgleich (Nachtrag MoFlow)
- Agenten-Policy: gemischte Läufe Schritt für Schritt nachgerechnet: 50-mal geprüft, bitgleich (Nachtrag MoFlow)
- SPDiff: Eigenlauf wie in der Endtabelle: 25-mal geprüft, größte Abweichung 0,0011 mm (Nachtrag SPDiff)
- Agenten-Policy: Eigenlauf wie in der Endtabelle: 25-mal geprüft, größte Abweichung 0,0001 mm (Nachtrag SPDiff)
- Social-GRU: Eigenlauf wie in der Endtabelle: 25-mal geprüft, größte Abweichung 0,0001 mm (Nachtrag SPDiff)
- Agenten-Policy: gegen sich wie der normale Rollout: 25-mal geprüft, bitgleich (Nachtrag SPDiff)
- Social-GRU: gegen sich wie der normale Rollout: 25-mal geprüft, größte Abweichung 0,0019 mm (Nachtrag SPDiff)
- SPDiff: gegen sich wie der normale Rollout: 3-mal geprüft, größte Abweichung 0,0026 mm (Nachtrag SPDiff)
- Social-GRU: gemischte Läufe Schritt für Schritt nachgerechnet: 50-mal geprüft, größte Abweichung 0,0062 mm (Nachtrag SPDiff)
- SPDiff: gemischte Läufe Schritt für Schritt nachgerechnet: 12-mal geprüft, größte Abweichung 0,0011 mm (Nachtrag SPDiff)
- Agenten-Policy: gemischte Läufe Schritt für Schritt nachgerechnet: 50-mal geprüft, bitgleich (Nachtrag SPDiff)
