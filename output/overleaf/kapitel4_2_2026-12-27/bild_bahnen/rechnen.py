"""Bahnen für das Bild in 4.2.1: val-Szene 252 mit Zielperson 130, alle Modelle aus tab:endtabelle (ohne D2a), eingefrorene Checkpoints.

Wie ../../kapitel4_grafiken/vorhersagen.py (dort Szene 257), nur mit anderer Szene. Kein Training, kein Testsatz.
Gegenprobe: ADE je Welt für alle ausgewerteten Personen gegen die gespeicherten Werte der Endtabelle (Validierungssatz).

    .venv/bin/python -W ignore output/overleaf/kapitel4_2_2026-12-27/bild_bahnen/rechnen.py schnell|orakel|welten|spdiff
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from model_comparison import ego_moflow_orakel as ego, thinning_run as run  # noqa: E402
from model_comparison import ego_moflow_orakel_welten as safe  # noqa: E402
from model_comparison.endtabelle_run import h6_future  # noqa: E402

OUT, IDX, PERSON = Path(__file__).resolve().parent / "Daten", 252, 130
TABLE = ROOT / "outputs/abschluss_20261115/endtabelle/teile"
JOBS = {"schnell": ("schnell", ["echt", "cvm", "gru", "agent_s42", "teacher_d1_s42", "student"], "schnell"),
        "orakel": ("orakel", ["egomf_w6b_a_o2s_top15"], "ego_voraus"),
        "welten": ("welten", ["egomf_w6b_a_o2z_top15"], "ego_voraus_welten"),
        "spdiff": ("spdiff", ["spdiff"], "spdiff")}
torch.set_num_threads(1)
ego.register()
safe.register()


@torch.no_grad()
def main(job):
    group, names, stored = JOBS[job]
    args = SimpleNamespace(gruppe=group, modelle=names, stride=1, max_szenen=IDX + 1, stufen=[0.0], ziehungen=[1], nur_stempel=False, device="cpu", split="val")
    runner = {"orakel": ego.OracleRunner, "welten": safe.SafeWorldsRunner}.get(group, run.Runner)(args)
    layout, item = runner.layout, runner.wrapped[IDX]
    assert layout.scenes[IDX]["index"] == IDX
    ids, rows, anchor = item["agent_ids"].numpy(), layout.rows[IDX], layout.anchors[IDX]
    rose = np.load(ROOT / f"outputs/abschluss_20261115/nachbarrose_t1_punkt/teile/student/szene_{IDX:04d}.npz")
    me = int(np.flatnonzero(ids[rows] == PERSON).item())
    line = int(rose["ziel"][rose["ziel_id"].tolist().index(PERSON)])
    assert np.allclose(anchor[me], rose["beobachtet"][line, -1], atol=1e-5)
    known, seed = np.load(TABLE / stored / f"szene_{IDX:04d}.npz", allow_pickle=True), runner.stamp["model_seed"] + IDX
    assert (known["r_person"] == ids[rows]).all()
    batches = runner.batches(IDX, ids)
    for name in runner.names:
        future = layout.truth[IDX][None] if name == "echt" else runner.predict(name, batches, seed, None, {})[:, rows]
        ade = np.linalg.norm(future - layout.truth[IDX][None], axis=-1).mean(-1)
        gap = float(np.abs(ade - known[f"{name}|ade_m"]).max())
        assert gap < 2e-4, (name, gap)
        np.savez_compressed(OUT / f"{name}.npz", bahnen=future[:, me].astype(np.float32), anker=anchor[me], bisher=rose["beobachtet"][line], gesehen=rose["gueltig"][line],
                            welt=h6_future(IDX) if len(future) == 20 else 0,
                            meta=json.dumps({"modell": name, "szene": IDX, "person": PERSON, "seed": int(seed), "aufnahme": str(item["recording_name"]), "abweichung_ade_m": gap,
                                             "checkpoint": runner.stamp["checkpoints"].get(name)}, ensure_ascii=False, default=str))
        print(f"{name:26s} {len(future):2d} Welten, ADE Person {PERSON}: Mittel {ade[:, me].mean():.3f} m, größte Abweichung aller Personen zur Endtabelle {gap:.1e} m", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
