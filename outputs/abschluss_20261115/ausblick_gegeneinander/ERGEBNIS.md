# Modelle gegeneinander: Ergebnis für eine val-Szene

val-Szene 257, 78 Personen bewegt, gezählt die Kohorte der Endtabelle (29 nach rechts, 26 nach links). Auswahl, Regeln und Maße stehen in [FESTLEGUNG.md](FESTLEGUNG.md). Erzeugt von `kopplung.py`.

**Eine Szene ist ein Beispiel, kein Vergleich.** Welches Modell besser ist, sagt sie nicht. Mittelwerte über 25 Szenen stehen in [KURZTEST.md](KURZTEST.md).

## Paarung 1: Agenten-Policy und Ego-MoFlow

![Paarung 1](bild_policy_ego.png)

| Lauf | Strom | bewegt von | ADE_L bzw. ADE_R ¹ | Kontakt mit Gegenstrom | Kontakt im eigenen Strom | Wand | Δ_Gegner ² |
|---|---|---|---|---|---|---|---|
| Agenten-Policy gegen sich | L → R | Agenten-Policy | 0,35 m | 5 von 29 | 0 von 29 | 0 von 29 | – |
|  | R → L | Agenten-Policy | 0,23 m | 4 von 26 | 2 von 26 | 0 von 26 | – |
| Ego-MoFlow gegen sich | L → R | Ego-MoFlow | 0,40 m | 3 von 29 | 0 von 29 | 0 von 29 | – |
|  | R → L | Ego-MoFlow | 0,35 m | 4 von 26 | 2 von 26 | 0 von 26 | – |
| gemischt (a) | L → R | Agenten-Policy | 0,36 m | 6 von 29 | 0 von 29 | 0 von 29 | 0,05 m (größter Wert 0,16 m) |
|  | R → L | Ego-MoFlow | 0,39 m | 3 von 26 | 0 von 26 | 2 von 26 | 0,08 m (größter Wert 0,48 m) |
| gemischt (b) | L → R | Ego-MoFlow | 0,45 m | 6 von 29 | 0 von 29 | 0 von 29 | 0,16 m (größter Wert 0,86 m) |
|  | R → L | Agenten-Policy | 0,23 m | 8 von 26 | 2 von 26 | 0 von 26 | 0,01 m (größter Wert 0,08 m) |
| echte Bahnen | L → R | – | – | 0 von 29 | 2 von 29 | 0 von 29 | – |
|  | R → L | – | – | 0 von 26 | 0 von 26 | 0 von 26 | – |

Engster Abstand der hervorgehobenen Paare:

- 139 und 192: echt 0,45 m, Agenten-Policy gegen sich 0,28 m, Ego-MoFlow gegen sich 0,31 m, gemischt (a) 0,49 m, gemischt (b) 0,04 m
- 143 und 180: echt 0,59 m, Agenten-Policy gegen sich 0,40 m, Ego-MoFlow gegen sich 0,54 m, gemischt (a) 0,58 m, gemischt (b) 0,48 m

Schritte, in denen Ego-MoFlow keinen sicheren Kandidaten fand (alle 15 kämen jemandem in den nächsten 2 s zu nahe):

- nach rechts: Eigenlauf 5 %, gegen Agenten-Policy 13 %
- nach links: Eigenlauf 6 %, gegen Agenten-Policy 11 %
- Person 139 (nach rechts): Eigenlauf 2 von 12, gegen Agenten-Policy 9 von 12

## Paarung 2: Agenten-Policy und Social-GRU

![Paarung 2](bild_policy_gru.png)

| Lauf | Strom | bewegt von | ADE_L bzw. ADE_R ¹ | Kontakt mit Gegenstrom | Kontakt im eigenen Strom | Wand | Δ_Gegner ² |
|---|---|---|---|---|---|---|---|
| Agenten-Policy gegen sich | L → R | Agenten-Policy | 0,35 m | 5 von 29 | 0 von 29 | 0 von 29 | – |
|  | R → L | Agenten-Policy | 0,23 m | 4 von 26 | 2 von 26 | 0 von 26 | – |
| Social-GRU gegen sich | L → R | Social-GRU | 0,31 m | 8 von 29 | 0 von 29 | 0 von 29 | – |
|  | R → L | Social-GRU | 0,22 m | 4 von 26 | 2 von 26 | 0 von 26 | – |
| gemischt (a) | L → R | Agenten-Policy | 0,38 m | 6 von 29 | 0 von 29 | 0 von 29 | 0,06 m (größter Wert 0,43 m) |
|  | R → L | Social-GRU | 0,22 m | 6 von 26 | 2 von 26 | 0 von 26 | 0,01 m (größter Wert 0,02 m) |
| gemischt (b) | L → R | Social-GRU | 0,31 m | 9 von 29 | 0 von 29 | 0 von 29 | 0,02 m (größter Wert 0,07 m) |
|  | R → L | Agenten-Policy | 0,23 m | 4 von 26 | 2 von 26 | 0 von 26 | 0,01 m (größter Wert 0,03 m) |
| echte Bahnen | L → R | – | – | 0 von 29 | 2 von 29 | 0 von 29 | – |
|  | R → L | – | – | 0 von 26 | 0 von 26 | 0 von 26 | – |

Engster Abstand der hervorgehobenen Paare:

- 139 und 192: echt 0,45 m, Agenten-Policy gegen sich 0,28 m, Social-GRU gegen sich 0,49 m, gemischt (a) 0,39 m, gemischt (b) 0,32 m
- 143 und 180: echt 0,59 m, Agenten-Policy gegen sich 0,40 m, Social-GRU gegen sich 0,61 m, gemischt (a) 0,45 m, gemischt (b) 0,50 m

## Erklärung

¹ Abstand zur Originalbahn, Mittel über 12 Schritte (**im gemischten Lauf kein Gütemaß**). L: links → rechts, R: rechts → links.

² Mittlerer Abstand derselben Person zwischen gemischtem Lauf und Eigenlauf ihres Modells.

Kontakt: Abstand unter 0,2751 m. Wand: ein Punkt hinter der Wandlinie bei |x| ≤ 4,00 m.

## Gegenproben (alle bestanden)

- Agenten-Policy gegen sich und normaler Rollout: bitgleich
- Agenten-Policy, Eigenlauf und val-Werte der Endtabelle: ADE je Person höchstens 0,0000 mm anders, Kontakt und Wand bei 0 Personen anders; früher gespeicherte Bahnen aller 78 Personen: bitgleich
- Ego-MoFlow gegen sich und normaler Rollout: bitgleich
- Ego-MoFlow, Eigenlauf und val-Werte der Endtabelle: ADE je Person höchstens 0,0001 mm anders, Kontakt und Wand bei 0 Personen anders; früher gespeicherte Bahnen aller 78 Personen: bitgleich
- Social-GRU gegen sich und normaler Rollout: größte Abweichung 0,0011 mm
- Social-GRU, Eigenlauf und val-Werte der Endtabelle: ADE je Person höchstens 0,0005 mm anders, Kontakt und Wand bei 0 Personen anders
- nach rechts Agenten-Policy, nach links Ego-MoFlow, Schritt für Schritt nachgerechnet: bitgleich
- nach rechts Ego-MoFlow, nach links Agenten-Policy, Schritt für Schritt nachgerechnet: bitgleich
- nach rechts Agenten-Policy, nach links Social-GRU, Schritt für Schritt nachgerechnet: größte Abweichung 0,0039 mm
- nach rechts Social-GRU, nach links Agenten-Policy, Schritt für Schritt nachgerechnet: größte Abweichung 0,0044 mm

**Paarung 3 (MoFlow Student, `k = 1`) entfällt.** Ein Eigenlauf dauerte im ersten Durchgang 7,1 s, die drei Läufe hätten also etwa 21 s gebraucht. Festgelegt waren höchstens 10 s.
