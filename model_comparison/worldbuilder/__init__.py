"""Weltbaukasten: künstliche Begegnungen von Hand bauen und von den Modellen vorhersagen lassen.

``scene``    Personen, Vorlagen (frontal, stehende Person, Überholen, Doppelspalt) und das
             Schema-v2-Format, das auch die echten Szenen-Pickles verwenden.
``metrics``  Begegnungsgrößen je Zukunft: Vorbeigangsseite, kleinster Abstand, Ausweichen,
             Schirmposition; Zusammenfassung über Wiederholungen.
``suite``    Lädt die trainierten Modelle einmal und sagt Szenen vorher.
``reference`` Echte Begegnungen mit ähnlichem Versatz als Vergleichszeile der Ergebnistabelle.
``server``   Lokale Weboberfläche (nur 127.0.0.1) mit JSON-Schnittstelle.

Start: ``python -m model_comparison.worldbuilder --help``. Hintergrund und Versuchsplan:
``model_comparison/DOPPELSPALT_TEST.md``.
"""
