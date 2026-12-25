"""Befund-Katalog: dieselbe Logik wie die Oberfläche, als Tabelle je Vorlage."""
import json

import pytest

from model_comparison.tests.test_findings import BASELINE
from model_comparison.tests.test_worldbuilder import FakeSuite
from model_comparison.worldbuilder.findings_run import (
    cell, collect, collect_symmetry, mirrored, real_cell, real_side_by_location, write_markdown,
)
from model_comparison.tests.test_decision import logistic_encounters
from model_comparison.worldbuilder.server import WorldbuilderApp


def test_collect_and_markdown_cover_every_preset(tmp_path):
    suite = FakeSuite()
    suite.baseline = BASELINE
    data = collect(WorldbuilderApp(suite), ["fake"], ["frontal", "stehend", "einzeln"], repetitions=3, seed=1)
    json.dumps(data, allow_nan=False)
    assert list(data["szenen"]) == ["frontal", "stehend", "einzeln"]
    assert data["einstellungen"]["wiederholungen"] == 3 and tuple(data["echte_bahnen"]["wall_span"]) == (-4.0, 4.0)
    write_markdown(data, tmp_path / "BEFUNDE.md")
    text = (tmp_path / "BEFUNDE.md").read_text(encoding="utf-8")
    assert "## frontal  (`frontal`)" in text and "| Durch die Wand | 0,00 % |" in text
    assert "Stehende läuft los" in text  # nur in der Vorlage mit stehender Person
    assert text.count("| Fehlerbild | echt | Fake |") == 3


def test_cells_show_the_status_and_units():
    row = {"id": "wand", "anteil": 0.123, "irgendwer": None, "echt": 0.0, "status": "fail"}
    assert cell(row) == "12,3 % (!)" and real_cell(row) == "0,00 %"
    assert cell({"anteil": None, "irgendwer": 0.5, "status": "warn"}) == "50,0 % (~)"
    assert cell({"anteil": 0.52, "irgendwer": None, "einheit": "m", "echt": 0.5, "status": "ok"}) == "0,52 m"
    assert cell({"anteil": None, "irgendwer": None, "status": "info"}) == "–" and cell(None) == ""
    assert real_cell({"echt": None}) == "–"


def test_mirrored_scene_swaps_places_and_walking_directions():
    app = WorldbuilderApp(FakeSuite())
    base = app.preset({"name": "frontal"})["scene"]
    flipped = mirrored(base, 0.1)
    assert [person["vx"] for person in flipped["persons"]] == [-person["vx"] for person in base["persons"]]
    assert flipped["persons"][0]["x"] == pytest.approx(base["persons"][1]["x"])  # A steht jetzt, wo B stand
    assert flipped["target"] == base["target"] and flipped["name"].endswith("(gespiegelt)")
    assert base["persons"][0]["vx"] > 0  # die Vorlage bleibt unverändert


def test_symmetry_block_runs_and_is_written(tmp_path):
    suite = FakeSuite()
    suite.baseline = BASELINE
    app = WorldbuilderApp(suite)
    data = collect(app, ["fake"], ["frontal"], repetitions=3, seed=1)
    data["symmetrie"] = collect_symmetry(app, ["fake"], 3, 1)
    data["symmetrie"]["echt_ort"] = [{"von_m": -1.5, "bis_m": 0.0, "n": 126, "rechts": 0.55, "halbbreite": 0.09}]
    json.dumps(data, allow_nan=False)
    assert len(data["symmetrie"]["ort"]) == 5 and set(data["symmetrie"]["richtung"]) == {"A läuft in +x", "A läuft in −x"}
    write_markdown(data, tmp_path / "BEFUNDE.md")
    text = (tmp_path / "BEFUNDE.md").read_text(encoding="utf-8")
    assert "## Ort im Korridor" in text and "## Laufrichtung" in text and "| A läuft in −x |" in text
    assert "55 % (± 9)" in text and "Fake" in text


def test_real_side_by_location_on_the_training_split():
    from model_comparison.worldbuilder.suite import DataSettings

    settings = DataSettings(directory="data/interim/moflow_bi2009", subset="bi2009")
    try:
        classes = real_side_by_location(settings)
    except (FileNotFoundError, OSError):
        pytest.skip("bi2009-Daten fehlen")
    assert classes and all(0.0 <= item["rechts"] <= 1.0 and item["n"] >= 10 for item in classes)
    assert [item["von_m"] for item in classes] == sorted(item["von_m"] for item in classes)


def test_decision_block_is_written_with_the_real_row(tmp_path):
    suite = FakeSuite()
    suite.baseline, suite.reference = BASELINE, logistic_encounters()
    app = WorldbuilderApp(suite)
    data = collect(app, ["fake"], [], repetitions=3, seed=1)
    data["entscheidung"] = app.decision({"models": ["fake"], "repetitions": 3, "seed": 1})
    write_markdown(data, tmp_path / "BEFUNDE.md")
    text = (tmp_path / "BEFUNDE.md").read_text(encoding="utf-8")
    assert "## Entscheidungskurve" in text and "| echte Begegnungen |" in text and "| Fake |" in text
    assert "flach: die Seitenwahl hängt kaum von b ab" in text  # das künstliche Modell ignoriert b
