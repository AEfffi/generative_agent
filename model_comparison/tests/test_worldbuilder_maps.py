"""Kartenwechsel mit dem echten Kreuzungsprofil in einer Installation ohne seine Gewichte."""
from pathlib import Path

import numpy as np
import pytest

from model_comparison.tests.test_worldbuilder import FakeSuite
from model_comparison.worldbuilder import crossing_models
from model_comparison.worldbuilder.server import MapCatalog, WorldbuilderApp


@pytest.mark.skipif(
    not Path(crossing_models.__file__).with_name("crossing_reference.npz").is_file(),
    reason="crossing_reference.npz (aus Rohdaten abgeleitet) wird nicht veröffentlicht")
def test_switch_without_crossing_weights_keeps_maps_and_models_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(crossing_models, "ROOT", tmp_path)
    corridor = WorldbuilderApp(FakeSuite())
    catalog = MapCatalog(corridor, lambda: crossing_models.CrossingSuite("cpu"))
    initial = catalog.config("corridor")
    assert catalog.crossing is None
    assert [model["key"] for model in initial["models"]] == ["fake"]

    config = catalog.config("crossing90")
    assert config["context"]["subset"] == "cross90"
    assert config["geometry"]["recording"] == "crossing_90_f_2"
    assert config["models"] == []
    crossing = catalog.resolve("crossing90")
    scene = crossing.preset({"name": config["default_preset"]})["scene"]
    a, b = scene["persons"]
    assert a["vx"] * b["vx"] + a["vy"] * b["vy"] == 0
    assert np.hypot(a["vx"], a["vy"]) > 0 and np.hypot(b["vx"], b["vy"]) > 0
    with pytest.raises(ValueError, match="Unbekannte"):
        crossing.predict({"scene": scene, "models": ["fake"]})

    assert catalog.config("corridor") == initial
    assert catalog.resolve("crossing90") is crossing
    with pytest.raises(ValueError, match="Unbekannte Karte"):
        catalog.resolve("unknown")


def test_preload_crossing_loads_in_background_and_survives_errors(capsys):
    from model_comparison.worldbuilder.server import preload_crossing

    class Catalog:
        def __init__(self, loader, fail=False):
            self.crossing_loader, self.fail, self.calls = loader, fail, []

        def resolve(self, map_id):
            self.calls.append(map_id)
            if self.fail:
                raise RuntimeError("Gewichte fehlen")

    assert preload_crossing(Catalog(None)) is None
    good = Catalog(object())
    preload_crossing(good).join(5)
    assert good.calls == ["crossing90"] and "Kreuzungs-Karte bereit" in capsys.readouterr().out
    bad = Catalog(object(), fail=True)
    preload_crossing(bad).join(5)
    assert "nicht vorgeladen werden: Gewichte fehlen" in capsys.readouterr().out
