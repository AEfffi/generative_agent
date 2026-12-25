"""Verträge des fairen Vergleichs SPDiff v1 / v2a / v2b (``spdiff_baseline.werkzeuge``).

Nicht Teil von ``spdiff_baseline/cluster.job`` (der ruft nur ``spdiff_baseline/tests``). Lokal:

    .venv/bin/python -m pytest spdiff_baseline/werkzeuge/tests -q
"""
from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from model_comparison import thinning_run
from model_comparison.thinning_report import Blocks
from spdiff_baseline.common import write_json
from spdiff_baseline.evaluate import SampleMetrics
from spdiff_baseline.werkzeuge import vergleich, vergleich_bericht
from spdiff_baseline.werkzeuge.vergleich import FERTIG, K, SCHRITTE, SEED, SUMMEN, VAL_FINGERABDRUCK

AUFNAHMEN = ("aufnahme_a", "aufnahme_b")
V1_CHECKPOINT = Path(__file__).resolve().parents[3] / vergleich.MODELLE["v1"]


# Synthetische Ergebnisse von ``genauigkeit`` -------------------------------------------------------


def szenen(n: int = 40, seed: int = 0) -> dict[str, np.ndarray]:
    """Werte je Szene wie ``genauigkeit``: zwei Aufnahmen, Starts alle 10 Bilder, zwei Szenen ohne Zielpersonen."""
    rng = np.random.default_rng(seed)
    ziele = rng.integers(1, 6, size=n)
    ziele[[0, n // 2]] = 0
    arrays = {"index": np.arange(n), "aufnahme": np.array([AUFNAHMEN[2 * i // n] for i in range(n)]),
              "start": np.array([(i % (n // 2)) * 10 for i in range(n)]), "ziele": ziele}
    for key in SUMMEN:  # JADE/JFDE: ein Wert je Szene; ADE/FDE: Summe über die Zielpersonen
        weight = (ziele > 0) if key.startswith("J") else ziele
        arrays[key] = rng.uniform(0.2, 0.6, size=(n, 4)) * weight[:, None]
    return arrays


def verschoben(arrays: dict[str, np.ndarray], offset: float, seed: int = 1, noise: float = 0.002) -> dict[str, np.ndarray]:
    """Kopie, deren JADE_avg in Szenen mit Zielpersonen um ``offset`` (plus etwas Rauschen) verschoben ist."""
    rng = np.random.default_rng(seed)
    result = {key: value.copy() for key, value in arrays.items()}
    rows = arrays["ziele"] > 0
    result["JADE_avg"][rows] += offset + rng.normal(0.0, noise, size=(int(rows.sum()), 4))
    return result


def schreibe_genauigkeit(root: Path, modell: str, arrays: dict[str, np.ndarray], *, stop: str = FERTIG,
                         subset: bool = False) -> Path:
    run = root / "laeufe" / modell
    run.mkdir(parents=True)
    (run / "checkpoint_best.pt").write_bytes(modell.encode())
    write_json(run / "run_manifest.json", {"stop_reason": stop, "best_update": 7, "planned_updates": 9})
    ziele = arrays["ziele"]
    summary = {key: (arrays[key].sum(0) / ((ziele > 0).sum() if key.startswith("J") else ziele.sum())).tolist()
               for key in SUMMEN}
    summary.update(num_target_scenes=int((ziele > 0).sum()), num_target_slots=int(ziele.sum()),
                   sample_spread_per_step_m=[0.1, 0.2, 0.3, 0.4])
    report = {"subset_evaluation": subset, "cohort_and_data_sha256": VAL_FINGERABDRUCK,
              "sampling": {"num_samples": K, "sampling_steps": SCHRITTE, "seed": SEED, "sampler": "ddim",
                           "denoiser_calls_per_scene": 12 * SCHRITTE},
              "protocols": {"all_samples": summary}, "checkpoint": str(run / "checkpoint_best.pt"),
              "checkpoint_sha256": modell * 8, "update": 7, "num_scenes": len(ziele), "num_parameters": 1000,
              "acceleration_scale_info": None, "timing": {"seconds_per_scene": 0.1}}
    folder = root / "genauigkeit" / f"{modell}_s{SCHRITTE}"
    folder.mkdir(parents=True)
    write_json(folder / "metrics.json", report)
    np.savez_compressed(folder / "szenen.npz", **arrays)
    return folder


def cluster_vergleich(root: Path, modell: str, jade: float) -> None:
    folder = root / "laeufe" / modell / "comparison_val_1"
    folder.mkdir()
    write_json(folder / "metrics.json", {
        "cohort_and_data_sha256": VAL_FINGERABDRUCK, "device": "cuda",
        "models": {"spdiff": {"sampling": {"num_samples": K, "sampling_steps": SCHRITTE, "seed": SEED, "sampler": "ddim"},
                              "protocols": {"all_samples": {"JADE_avg": [0.0, 0.0, 0.0, jade]}}}}})


# Regel und Entscheidung ----------------------------------------------------------------------------


@pytest.mark.parametrize("difference, interval, winner, reason", [
    (-0.008, [-0.012, -0.004], "v2a", "unter 1,0 cm"),  # unter 1 cm, auch wenn der Bereich die Null nicht enthält
    (-0.015, [-0.030, 0.001], "v2a", "schließt die Null ein"),
    (-0.015, [-0.020, -0.010], "v2b", "kleinere"),
    (0.015, [0.010, 0.020], "v2a", "kleinere"),
])
def test_regel_waehlt_nur_bei_klarem_unterschied_und_sonst_v2a(difference, interval, winner, reason):
    chosen, text = vergleich.regel(difference, interval)
    assert chosen == winner and reason in text


def test_schwelle_ist_die_am_28_11_festgelegte():
    assert vergleich.SCHWELLE_M == 0.01  # nach ENTSCHEIDUNG.md nicht mehr ändern


def test_werte_je_szene_ergeben_die_offiziellen_mittel():
    torch.manual_seed(0)
    metrics = SampleMetrics(12, 0.4, 0)
    sums = metrics.values["all_samples"].sums
    rows: dict[str, list] = {key: [] for key in SUMMEN}
    ziele = []
    for agents, targets in ((3, 0), (4, 2), (5, 5), (2, 1)):
        mask = torch.zeros(1, agents, dtype=torch.bool)
        mask[0, :targets] = True
        batch = SimpleNamespace(future_position=torch.randn(1, agents, 12, 2), target_mask=mask,
                                future_valid=torch.ones(1, agents, 12, dtype=torch.bool),
                                prediction_mask=torch.ones(1, agents, dtype=torch.bool))
        before = {key: list(sums[key]) for key in SUMMEN}
        metrics.add(torch.randn(1, 3, agents, 12, 2), batch)
        for key in SUMMEN:
            rows[key].append([after - old for after, old in zip(sums[key], before[key])])
        ziele.append(targets)
    arrays = {"ziele": np.array(ziele), **{key: np.array(rows[key]) for key in SUMMEN}}
    summary = metrics.summary("probe")["all_samples"]
    vergleich.selbstpruefung(summary, arrays)
    shifted = {**arrays, "JADE_avg": arrays["JADE_avg"] + 1e-6 * (arrays["ziele"] > 0)[:, None]}
    with pytest.raises(RuntimeError, match="offizielle Mittel"):
        vergleich.selbstpruefung(summary, shifted)
    leaking = {**arrays, "ADE_avg": arrays["ADE_avg"] + 1e-6 * (arrays["ziele"] == 0)[:, None]}
    with pytest.raises(RuntimeError, match="ohne Zielperson"):
        vergleich.selbstpruefung(summary, leaking)


def test_gepaart_rechnet_den_unterschied_je_szene_und_je_aufnahme():
    first = szenen()
    second = verschoben(first, -0.02)
    result = vergleich.gepaart(first, second)
    rows = first["ziele"] > 0
    expected = (second["JADE_avg"][rows, -1] - first["JADE_avg"][rows, -1]).mean()
    assert result["unterschied"] == pytest.approx(expected, abs=1e-12)
    assert result["bereich"][0] < expected < result["bereich"][1] < 0.0
    assert result["szenen"] == int(rows.sum()) and set(result["aufnahmen"]) == set(AUFNAHMEN)
    assert result["bloecke"] == 20  # 19 Szenen mit Zielen je Aufnahme, zwei Szenen je Block von 20 Bildern
    moved = {**second, "start": second["start"] + 1}
    with pytest.raises(SystemExit, match="verschiedene Szenen"):
        vergleich.gepaart(first, moved)


def test_entscheidung_folgt_der_regel_und_wird_nicht_ueberschrieben(tmp_path):
    first = szenen()
    schreibe_genauigkeit(tmp_path, "v2a", first)
    schreibe_genauigkeit(tmp_path, "v2b", verschoben(first, -0.02))
    args = Namespace(ausgabe=str(tmp_path))
    vergleich.entscheidung(args)
    payload = json.loads((tmp_path / "entscheidung.json").read_text(encoding="utf-8"))
    assert payload["gewinner"] == "v2b" and payload["jade_avg"]["unterschied"] == pytest.approx(-0.02, abs=2e-3)
    assert payload["cluster_gegenprobe"]["v2a"]["stand"] == "keine Cluster-Auswertung"
    text = (tmp_path / "ENTSCHEIDUNG.md").read_text(encoding="utf-8")
    assert "**Gewinner: v2b.**" in text
    with pytest.raises(SystemExit, match="gibt es schon"):
        vergleich.entscheidung(args)
    assert (tmp_path / "ENTSCHEIDUNG.md").read_text(encoding="utf-8") == text


def test_entscheidung_bei_kleinem_unterschied_ist_v2a(tmp_path):
    first = szenen()
    schreibe_genauigkeit(tmp_path, "v2a", first)
    schreibe_genauigkeit(tmp_path, "v2b", verschoben(first, -0.007))  # mit 0,5 cm hätte v2b gewonnen
    vergleich.entscheidung(Namespace(ausgabe=str(tmp_path)))
    payload = json.loads((tmp_path / "entscheidung.json").read_text(encoding="utf-8"))
    assert payload["gewinner"] == "v2a" and "unter 1,0 cm" in payload["grund"]
    text = (tmp_path / "ENTSCHEIDUNG.md").read_text(encoding="utf-8")
    assert "festgelegt am 28.11.2026" in text and "Am 27.11. waren 0,5 cm vorgesehen" in text


def test_entscheidung_verweigert_unfertiges_training_und_abweichung_vom_cluster(tmp_path):
    first = szenen()
    schreibe_genauigkeit(tmp_path / "a", "v2a", first)
    schreibe_genauigkeit(tmp_path / "a", "v2b", verschoben(first, -0.02), stop="time limit reached")
    with pytest.raises(SystemExit, match="nicht vollständig"):
        vergleich.entscheidung(Namespace(ausgabe=str(tmp_path / "a")))
    assert not (tmp_path / "a" / "ENTSCHEIDUNG.md").exists()
    schreibe_genauigkeit(tmp_path / "b", "v2a", first)
    schreibe_genauigkeit(tmp_path / "b", "v2b", verschoben(first, -0.02))
    local = json.loads((tmp_path / "b" / "genauigkeit" / "v2a_s20" / "metrics.json").read_text())
    cluster_vergleich(tmp_path / "b", "v2a", local["protocols"]["all_samples"]["JADE_avg"][-1] + 0.01)
    with pytest.raises(SystemExit, match="Cluster-Vergleich"):
        vergleich.entscheidung(Namespace(ausgabe=str(tmp_path / "b")))
    assert not (tmp_path / "b" / "ENTSCHEIDUNG.md").exists()


def test_cluster_gegenprobe_bestaetigt_gleiche_werte(tmp_path):
    folder = schreibe_genauigkeit(tmp_path, "v2a", szenen())
    report = json.loads((folder / "metrics.json").read_text())
    cluster_vergleich(tmp_path, "v2a", report["protocols"]["all_samples"]["JADE_avg"][-1] + 5e-5)
    assert vergleich.cluster_gegenprobe(report)["stand"] == "bestätigt"


def test_teilmengen_nur_im_probelauf(tmp_path):
    folder = schreibe_genauigkeit(tmp_path, "v1", szenen(), subset=True)
    with pytest.raises(SystemExit, match="nicht der ganze val-Split"):
        vergleich.lade_genauigkeit(folder)
    report, _ = vergleich.lade_genauigkeit(folder, probelauf=True)
    assert report["subset_evaluation"]
    with pytest.raises(SystemExit, match="nicht der ganze val-Split"):
        vergleich.lade_genauigkeit(folder, schritte=50, probelauf=True)  # andere Schrittzahl nie


# Prüfmaße: Aufruf von thinning_run ------------------------------------------------------------------


def test_pruefrunner_stellt_die_checkpoints_auch_nach_einem_fehler_wieder_her(monkeypatch, tmp_path):
    original, snapshot, seen = thinning_run.CHECKPOINTS, dict(thinning_run.CHECKPOINTS), {}

    def broken(self, args):
        seen["spdiff"] = thinning_run.CHECKPOINTS["spdiff"]
        raise RuntimeError("Absicht")

    monkeypatch.setattr(thinning_run.Runner, "__init__", broken)
    checkpoint = tmp_path / "checkpoint_best.pt"
    with pytest.raises(RuntimeError, match="Absicht"):
        vergleich.PruefRunner(Namespace(), checkpoint, 20)
    assert thinning_run.CHECKPOINTS is original and thinning_run.CHECKPOINTS == snapshot
    assert seen["spdiff"] == vergleich.rel(checkpoint)


def test_pruefrunner_rechnet_mit_k20_ddim_und_fester_schrittzahl():
    runner = vergleich.PruefRunner.__new__(vergleich.PruefRunner)
    runner.schritte = 20
    assert runner.spdiff_options(45) == {"num_samples": 20, "sampling_steps": 20, "sampler": "ddim", "seed": 45}


def test_pruefmasse_v2_erst_nach_der_entscheidung(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(thinning_run, "main", calls.append)
    args = Namespace(ausgabe=str(tmp_path), modell="v2a", checkpoint=None, schritte=20, teil="0/1", pruefen=1,
                     num_threads=1, max_szenen=None)
    with pytest.raises(SystemExit, match="Erst `entscheidung`"):
        vergleich.pruefmasse(args)
    assert not calls


def test_pruefmasse_nur_stufe_0_und_runner_danach_wieder_original(monkeypatch, tmp_path):
    checkpoint = tmp_path / "v1.pt"
    checkpoint.write_bytes(b"x")
    original, seen = thinning_run.Runner, {}

    def fake_main(argv):
        seen.update(argv=argv, runner=thinning_run.Runner)
        raise RuntimeError("Absicht")

    monkeypatch.setattr(thinning_run, "main", fake_main)
    args = Namespace(ausgabe=str(tmp_path), modell="v1", checkpoint=str(checkpoint), schritte=20, teil="0/1",
                     pruefen=1, num_threads=1, max_szenen=None)
    with pytest.raises(RuntimeError, match="Absicht"):
        vergleich.pruefmasse(args)
    assert thinning_run.Runner is original and seen["runner"] is not original
    options = dict(zip(seen["argv"][::2], seen["argv"][1::2]))
    assert (options["--gruppe"], options["--stufen"], options["--ziehungen"], options["--stride"], options["--device"]) \
        == ("spdiff", "0", "1", "3", "cpu")
    assert options["--output-dir"] == str(tmp_path / "pruefmasse" / "v1_s20")


# Reproduktion -----------------------------------------------------------------------------------------


def szene(personen: int = 200, paare: int = 10, seed: int = 0) -> dict[str, np.ndarray]:
    """Eine Szene wie ``stufe0`` sie liefert; Zählmaße als Anteile über K = 20 Zukünfte."""
    rng = np.random.default_rng(seed)
    scene = {"r_stufe": np.zeros(personen, int), "r_ziehung": np.zeros(personen, int), "r_person": np.arange(personen),
             "r_zeile": np.arange(personen), "r_entfernt": np.zeros(personen, int), "r_bleiben": np.full(personen, personen),
             "r_naechster_entfernter_m": np.full(personen, np.inf), "p_stufe": np.zeros(paare, int),
             "p_ziehung": np.zeros(paare, int), "p_a": np.arange(paare), "p_b": np.arange(paare) + 1,
             "p_art": np.array([thinning_run.OPPOSING, 0] * (paare // 2), dtype=np.int8)}
    for key in vergleich.STETIGE:
        scene[key] = rng.uniform(0.0, 1.0, size=(K, personen) if key.startswith("k_") else personen).astype(np.float32)
    for key in vergleich.ZAEHLMASSE:
        scene[key] = (rng.integers(0, K + 1, size=personen) / K).astype(np.float32)
    scene["ausgang"] = (rng.integers(0, K + 1, size=(3, paare)) / K).astype(np.float32)
    return scene


def ergebnis(new: dict[str, np.ndarray], old: dict[str, np.ndarray]) -> dict:
    result = vergleich.vergleiche_szene(new, old)
    result["index"] = 3
    return vergleich.zusammenfassen([result])


def test_reproduktion_gleiche_szene_besteht():
    assert ergebnis(szene(), szene())["bestanden"]


def test_reproduktion_duldet_einzelnes_kippen_an_einer_schwelle():
    old, new = szene(), szene()
    new["kontakt"][5] += 1.0 / K  # eine von 20 Zukünften kippt: 0,05 / 200 Personen = 2,5·10⁻⁴
    result = ergebnis(new, old)
    assert result["bestanden"] and result["zaehlmasse"]["kontakt"]["geaendert"] == 1
    for person in range(10):
        new["kontakt"][person] += 1.0 / K
    assert not ergebnis(new, old)["bestanden"]


def test_reproduktion_verwirft_stetige_abweichung_und_andere_kennungen():
    old = szene()
    small = {**szene(), "ade_m": old["ade_m"] + np.float32(5e-5)}
    assert ergebnis(small, old)["bestanden"]
    large = {**szene(), "ade_m": old["ade_m"] + np.float32(2e-4)}
    assert not ergebnis(large, old)["bestanden"]
    holes = szene()
    holes["k_tempo_rel"][0, 0] = np.nan
    assert ergebnis(holes, old)["stetig_max"]["k_tempo_rel"] == np.inf
    other = {**szene(), "r_person": old["r_person"][::-1].copy()}
    result = ergebnis(other, old)
    assert not result["bestanden"] and result["szenen_mit_anderen_kennungen"] == [3]


def test_stufe0_nimmt_nur_die_volle_szene_und_entfernt_den_modellpraefix(tmp_path):
    stages, pair_stages = np.array([0, 0, 1, 0]), np.array([0, 1, 0])
    path = tmp_path / "szene.npz"
    np.savez(path, meta=json.dumps({"leer": False}), r_stufe=stages, p_stufe=pair_stages, r_person=np.arange(4),
             **{"spdiff|kontakt": np.arange(4.0), "spdiff|k_naechster_m": np.arange(8.0).reshape(2, 4),
                "spdiff|ausgang": np.arange(9.0).reshape(3, 3), "spdiff|sekunden": np.ones(2)})
    with np.load(path) as data:
        result = vergleich.stufe0(data)
    assert set(result) == {"r_stufe", "p_stufe", "r_person", "kontakt", "k_naechster_m", "ausgang"}
    np.testing.assert_array_equal(result["kontakt"], [0.0, 1.0, 3.0])
    np.testing.assert_array_equal(result["k_naechster_m"], [[0.0, 1.0, 3.0], [4.0, 5.0, 7.0]])
    np.testing.assert_array_equal(result["ausgang"], [[0.0, 2.0], [3.0, 5.0], [6.0, 8.0]])


# Bericht -----------------------------------------------------------------------------------------------


def test_median_unterschied_ist_der_unterschied_der_mediane():
    recording, start = np.zeros(3, dtype=np.int64), np.array([0, 20, 40])
    blocks = Blocks({"record": {"aufnahme": recording, "start": start}}, 20, 50, 0)
    block = blocks.of(recording, start)
    values, reference = {"k_naechster_m": np.array([[1.0, 2.0, 9.0]])}, {"k_naechster_m": np.array([[0.0, 5.0, 6.0]])}
    point, draws = vergleich_bericht.unterschied(blocks, values, reference, "naechster_m", block, np.zeros(0, bool),
                                                 np.zeros(0, np.int64))
    assert point == pytest.approx(-3.0)  # Median 2 minus Median 5, nicht Median der Unterschiede (= 1)
    np.testing.assert_allclose(draws, blocks.median(values["k_naechster_m"], block)[1]
                               - blocks.median(reference["k_naechster_m"], block)[1])


def test_paar_unterschied_mit_bool_ausgaengen():
    recording, start = np.zeros(4, dtype=np.int64), np.array([0, 0, 20, 20])
    blocks = Blocks({"record": {"aufnahme": recording, "start": start}}, 20, 50, 0)
    block = blocks.of(recording, start)
    values = {"ausgang": np.array([[True, False, True, True], [False, True, False, False], [False] * 4])}
    reference = {"ausgang": np.array([[False, False, True, False], [True, True, False, True], [False] * 4])}
    opposing = np.array([True, True, True, False])
    point, _ = vergleich_bericht.unterschied(blocks, values, reference, "paar_kontakt", block, opposing, block)
    assert point == pytest.approx(100.0 / 3.0)  # drei Gegenbegegnungen, eine mehr mit Kontakt


def test_kleine_zahlen_deutsch():
    assert vergleich_bericht.klein(5.42e-6) == "5,4·10⁻⁶" and vergleich_bericht.klein(0.0) == "0"


def test_bericht_mit_genauigkeit_allein_ist_vorlaeufig(tmp_path):
    first = szenen()
    schreibe_genauigkeit(tmp_path, "v1", first)
    schreibe_genauigkeit(tmp_path, "v2a", verschoben(first, -0.01))
    summary = vergleich_bericht.bericht(tmp_path)
    assert summary["vorlaeufig"].startswith("es fehlt") and "Entscheidung" in summary["vorlaeufig"]
    difference = summary["genauigkeit"]["unterschiede"]["v2a_s20"]["JADE_avg"]["unterschied"]
    assert difference == pytest.approx(-0.01, abs=2e-3)
    text = (tmp_path / "ERGEBNIS.md").read_text(encoding="utf-8")
    assert "**VORLÄUFIG:**" in text and "Gepaarte Unterschiede zu SPDiff v1, 20 Schritte" in text
    assert "Fingerabdruck `21f00a1cd3341617…` in allen Läufen" in text


# Echte Daten (nur lokal) -------------------------------------------------------------------------------


@pytest.mark.skipif(not V1_CHECKPOINT.is_file(), reason="v1-Checkpoint und Daten gibt es nur lokal")
def test_inhalt_von_val_gleich_dem_v1_vergleich():
    _, payload = vergleich.load_checkpoint(V1_CHECKPOINT, "cpu")
    _, _, dataset = vergleich.val_daten(payload)
    assert vergleich.fingerabdruck(dataset, list(range(len(dataset)))) == VAL_FINGERABDRUCK
