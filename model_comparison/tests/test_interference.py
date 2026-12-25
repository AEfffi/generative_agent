"""Doppelspalt-Test: Wanddurchgang, Lückenzuordnung, Permutationstest und Urteil an künstlichen Modellen."""
import numpy as np
import pytest

from model_comparison.tests.test_worldbuilder import CONTEXT
from model_comparison.worldbuilder import interference as ifr
from model_comparison.worldbuilder.scene import PRESETS, slit_gap_centers

DT = CONTEXT.dt


def test_wall_crossing_interpolates_and_marks_unreached():
    tracks = np.array([[[0.0, 1.0], [1.0, 1.0], [2.0, 2.0]],     # kreuzt x = 1,5 zwischen Punkt 1 und 2, y = 1,5
                       [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]]])    # erreicht die Wand nicht
    crossing = ifr.wall_crossing(tracks, 1.5)
    assert crossing[0] == pytest.approx(1.5) and np.isnan(crossing[1])


def test_gate_codes_name_the_gap_a_person_passes():
    crossing = np.array([2.7, 0.9, 1.8, np.nan, 3.1])
    codes = ifr.gate_codes(crossing, left=2.7, right=0.9, half_width=0.5)
    assert codes.tolist() == [ifr.GATE_LEFT, ifr.GATE_RIGHT, ifr.GATE_OTHER, ifr.GATE_NONE, ifr.GATE_LEFT]


def test_total_variation_of_known_patterns():
    assert ifr.total_variation(np.array([2.0, 2.0]), np.array([1.0, 1.0])) == pytest.approx(0.0)
    assert ifr.total_variation(np.array([1.0, 0.0]), np.array([0.0, 3.0])) == pytest.approx(1.0)
    assert ifr.total_variation(np.zeros(2), np.array([1.0, 1.0])) is None


def counts_from(values, rows=20, rng=None):
    """Zählungen [Wiederholungen, Klassen] aus ``values`` (zufällig auf Wiederholungen verteilt)."""
    grid = ifr.edges()
    parts = np.array_split(rng.permutation(values), rows)
    return np.stack([np.histogram(np.clip(part, grid[0], grid[-1] - 1e-9), grid)[0] for part in parts])


def test_permutation_test_separates_same_from_shifted_patterns():
    rng = np.random.default_rng(1)
    first = counts_from(rng.normal(0.0, 0.4, 600), rng=rng)
    same = counts_from(rng.normal(0.0, 0.4, 600), rng=rng)
    shifted = counts_from(rng.normal(0.5, 0.4, 600), rng=rng)
    assert ifr.permutation_test(first, same, np.random.default_rng(0))["p"] > 0.05
    result = ifr.permutation_test(first, shifted, np.random.default_rng(0))
    assert result["p"] < 0.01 and result["D"] > 2 * result["rauschen"]
    assert result["einheiten"] == [20, 20] and result["zukuenfte"] == [600, 600]
    assert ifr.permutation_test(first, np.zeros((3, first.shape[1])), np.random.default_rng(0))["p"] is None


class WallModel:
    """Künstliches Modell: A geht durch eine der offenen Lücken (abwechselnd), danach geradeaus.

    ``shift`` verschiebt das Muster hinter der linken Lücke nur dann, wenn beide Lücken offen sind
    (so sähe Kontextabhängigkeit aus). ``ignore`` lässt A ungeachtet der Wand geradeaus gehen.
    """

    def __init__(self, shift=0.0, ignore=False, spread=0.15):
        self.shift, self.ignore, self.spread = shift, ignore, spread
        self.values = PRESETS["wand"].resolve(CONTEXT)
        self.context = CONTEXT
        self.models = {"m": type("M", (), {"label": "Künstlich"})()}

    def run(self, scene, keys, *, seed, repetitions, noise_sigma=0.0):
        name = scene.name.split("(")[1].rstrip(")")
        centers = slit_gap_centers(self.values)[name]
        y_c, x_c, speed = self.values["y_c"], self.values["x_c"], self.values["v"]
        people = len(scene.persons)
        rng = np.random.default_rng(seed)
        steps = np.arange(1, CONTEXT.future_frames + 1) * DT
        futures = np.zeros((repetitions, 20, people, CONTEXT.future_frames, 2))
        anchors = np.array([[[p.x, p.y] for p in scene.persons]] * repetitions, dtype=float)
        for person, (px, py) in enumerate((p.x, p.y) for p in scene.persons):
            futures[:, :, person] = np.array([px, py])  # Pfosten bleiben stehen
        for r in range(repetitions):
            for k in range(20):
                target = y_c if self.ignore else centers[k % len(centers)]
                if not self.ignore and target > y_c and name == "beide":
                    target += self.shift
                target += rng.normal(0.0, self.spread)
                x = scene.persons[0].x + speed * steps
                reach = (x_c - scene.persons[0].x) / speed  # Zeit bis zur Wand
                y = y_c + (target - y_c) * np.clip(steps / reach, 0.0, 1.0)
                futures[r, k, 0, :, 0], futures[r, k, 0, :, 1] = x, y
        return {key: futures for key in keys}, anchors, {key: 0.0 for key in keys}


def run_wall(model, repetitions=30):
    return ifr.run_interference(model, ["m"], repetitions=repetitions, seed=3, noise_sigma=0.0, permutations=200)


def test_classical_mixture_is_not_called_interference():
    result = run_wall(WallModel())["modelle"][0]
    assert result["urteil"]["status"] == "klassisch" and result["durchgang"] > 0.9
    assert result["wege"]["links"] == pytest.approx(0.5, abs=0.05)
    assert result["test"]["gesamt"]["p"] > ifr.ALPHA
    assert sum(result["muster"]["beide"]) == pytest.approx(1.0) and sum(result["muster"]["mischung"]) == pytest.approx(1.0)
    # die Mischung der Einzelmuster beschreibt das Doppelspaltmuster fast so gut wie es geht
    gap = 0.5 * np.abs(np.array(result["muster"]["beide"]) - np.array(result["muster"]["mischung"])).sum()
    assert gap < 0.2


def test_context_dependent_pattern_is_flagged():
    result = run_wall(WallModel(shift=0.5))["modelle"][0]
    assert result["urteil"]["status"] == "kontext"
    assert result["test"]["links"]["p"] < ifr.ALPHA and result["test"]["rechts"]["p"] > ifr.ALPHA


def test_model_that_ignores_the_wall_has_no_double_slit():
    result = run_wall(WallModel(ignore=True))["modelle"][0]
    assert result["urteil"]["status"] == "wand_ignoriert" and result["durchgang"] < ifr.MIN_GAP_SHARE
    assert result["wege"]["pfosten"] > 0.9


def test_too_few_repetitions_are_reported_instead_of_tested():
    result = run_wall(WallModel(), repetitions=2)["modelle"][0]
    assert result["urteil"]["status"] == "zu_wenig"


def test_result_describes_the_scene_and_is_json_ready():
    import json

    data = run_wall(WallModel(), repetitions=10)
    json.dumps(data, allow_nan=False)
    assert len(data["bins"]) == len(data["modelle"][0]["muster"]["beide"])
    left, right = data["szene"]["luecken_m"]
    assert left == pytest.approx(-right) and left > 0 and data["bedingungen"] == ["beide", "links", "rechts"]


def test_report_and_figure_are_written(tmp_path):
    from model_comparison.worldbuilder.interference_run import write_figure, write_report

    data = run_wall(WallModel(), repetitions=10)
    write_report(data, tmp_path / "BERICHT.md")
    write_figure(data, tmp_path / "bild.png")
    text = (tmp_path / "BERICHT.md").read_text(encoding="utf-8")
    assert "Künstlich" in text and "durch eine Lücke" in text and "Urteile" in text
    assert (tmp_path / "bild.png").stat().st_size > 5000


def test_app_endpoint_validates_and_returns_the_analysis():
    from model_comparison.tests.test_worldbuilder import FakeSuite
    from model_comparison.worldbuilder.server import WorldbuilderApp

    app = WorldbuilderApp(FakeSuite())
    result = app.interference({"models": ["fake"], "repetitions": 6, "seed": 1})
    assert result["modelle"][0]["key"] == "fake" and result["einstellungen"]["wiederholungen"] == 6
    assert result["modelle"][0]["urteil"]["status"] in ifr.VERDICTS
    for bad in ({"models": []}, {"models": ["unbekannt"]}, {"models": ["fake"], "repetitions": 2},
                {"models": ["fake"], "repetitions": 500}, {"models": ["fake"], "gap_width": 99.0}):
        with pytest.raises(ValueError):
            app.interference(bad)
