from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    past_frames: int = 8
    dt: float = 0.4
    hidden_dim: int = 64
    pair_dim: int = 64
    message_dim: int = 32
    bandwidth_m: float = 1.5
    position_scale_m: float = 1.0
    velocity_scale_mps: float = 1.0
    use_social: bool = True
    use_walls: bool = True
    # Womit der Kern Nachbarn gewichtet (13.11., nach dem Pilot):
    #   "distance"  aktueller Abstand (Pilot). Ein Gegenüber, das in 2 s da ist, steht noch etwa 4 m weg
    #               und bekommt bei 1,5 m Bandbreite praktisch kein Gewicht.
    #   "approach"  engster Abstand, den die beiden bei gleichbleibender Bewegung innerhalb von
    #               ``lookahead_s`` erreichen. Wer sich entfernt, zählt weiter mit dem aktuellen Abstand.
    kernel: str = "distance"
    lookahead_s: float = 4.8  # von Hand gesetzt: der Vorhersagehorizont (12 Schritte zu 0,4 s)
    # Sieht die Zielperson von den anderen nur den jetzigen Stand oder auch deren Bahn? (13.11.)
    #   False  relative Position und Geschwindigkeit jetzt (aus den letzten zwei Punkten), wie im Pilot
    #   True   zusätzlich eine Zusammenfassung der beobachteten acht Punkte jedes Nachbarn. Sie stammt aus
    #          dessen sichtbaren Schritten (eigener kleiner Encoder), nicht aus dessen Entscheidungszustand.
    neighbor_history: bool = False
    observer_dim: int = 32  # von Hand gesetzt: Größe dieser Zusammenfassung, wie message_dim
    # Oder direkt die Bahn (14.11.): je Nachbar seine acht beobachteten Punkte relativ zur jetzigen Position der
    # Zielperson, samt Gültigkeit, also 8 × 3 Zahlen je Paar. Keine Zusammenfassung dazwischen; vergleichbar damit,
    # dass der MoFlow-Encoder von jeder Person alle acht Punkte bekommt.
    neighbor_track: bool = False
    # Vorverarbeitung der Bahnen (14.11.):
    #   False  nicht beobachtete Punkte werden übersprungen (Pilot)
    #   True   sie werden mit der ersten beobachteten Position gefüllt (``data.fill_history``), mit Geschwindigkeit
    #          null. Jeder der acht Punkte hat dann Position, Geschwindigkeit und die Angabe „beobachtet“; mit
    #          ``neighbor_track`` gilt das auch für die acht Punkte jedes Nachbarn (8 × 5 Zahlen je Paar).
    fill_history: bool = False
    # Wie die eigene Bahn in den Encoder geht (14.11.):
    #   "absolute"  Positionen im Koordinatensystem der Aufnahme (bisher). Die Policy kennt so ihren Ort im Gang
    #               auch ohne Wände und kann ortsgebundene Gewohnheiten lernen.
    #   "relative"  Positionen relativ zum eigenen jetzigen Punkt (der Anker ist 0). Den Ort kennt die Policy dann
    #               nur über die Wandmerkmale; ohne Wände gar nicht. Geschwindigkeiten und Nachbarn unverändert.
    own_position: str = "absolute"

    def __post_init__(self):
        if min(self.past_frames, self.hidden_dim, self.pair_dim, self.message_dim, self.observer_dim) < 1:
            raise ValueError("Dimensions must be positive")
        if min(self.dt, self.bandwidth_m, self.position_scale_m, self.velocity_scale_mps, self.lookahead_s) <= 0:
            raise ValueError("Time and scales must be positive")
        if self.neighbor_history and self.neighbor_track:
            raise ValueError("Use neighbor_history or neighbor_track, not both")
        if self.own_position not in ("absolute", "relative"):
            raise ValueError("own_position must be 'absolute' or 'relative'")
        if self.kernel not in ("distance", "approach"):
            raise ValueError("kernel must be 'distance' or 'approach'")
