"""Ego-Agent mit Flow Matching: jede Person für sich, ein gezogener Schritt, dann geschlossen weiter.

Bauplan: ``docs/Gemini_Rueckfrage_Ego_Agent_2026-12-03.md``. Eingabe wie MoFlow (``features.py``), Kern ein
leichter Transformer, in dem nur die Zielperson fragt (``model.py``), Kopf Flow Matching wie D1 (``flow.py``).
Szenen, Startkohorte, Ein-Schritt-Fenster und das gleichzeitige Vorrücken kommen unverändert aus
``agent_based_pedestrians`` (nur importiert, nicht geändert).
"""
