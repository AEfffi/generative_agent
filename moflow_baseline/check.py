"""Prüft die Baselines auf echten Szenen. Jede Prüfung ist eine Zeile; der erste Fehler bricht ab.

  python -m moflow_baseline.check          # Dateien, Einstellungen, Daten, Netz gegen den Autorencode (etwa 10 s)
  python -m moflow_baseline.check scene    # winziger Durchlauf von Teacher, Ziehen und Student (etwa 30 s auf CPU)
  python -m moflow_baseline.check solo     # dasselbe für Solo-MoFlow; die drei Teile dürfen gleichzeitig laufen

Der Kern: Bei gleichen Gewichten und gleichem Zufall müssen Verlust und gezogene Zukünfte mit denen des unveränderten
Autorencodes übereinstimmen, einmal für einzelne Personen (``solo``) und einmal für eine ganze Szene (``scene``).
"""
from __future__ import annotations

import argparse
import copy
import logging
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

from . import run
from .data import JuelichDataset, collate, read_scenes
from .network import (FOLDER, ORIGINAL, NoOrder, ViewFlowMatcher, ViewIMLE, ViewStudent, ViewTeacher)

import fm_eth  # noqa: E402
import imle_eth  # noqa: E402
from data.dataloader_eth_ucy import ETHDataset, seq_collate_eth  # noqa: E402
from models.backbone_eth_ucy import ETHIMLETransformer, ETHMotionTransformer  # noqa: E402
from models.flow_matching import FlowMatcher  # noqa: E402
from models.imle import IMLE  # noqa: E402

LIMIT = 2e-5  # Rundung einfacher Genauigkeit über alle Schichten
# Gewichte, die im Autorencode nur vom Listenplatz einer Person abhängen (``torch.arange(AGENTS)``)
ORDER = ("model.agent_order_embedding.", *(f"model.context_encoder.{part}." for part in
                                            ("agent_query_embedding", "pos_encoding", "mlp_pe")))
QUIET = logging.getLogger("moflow_baseline.check")
QUIET.addHandler(logging.NullHandler())
QUIET.propagate = False


def say(text: str) -> None:
    print("  ok  " + text, flush=True)


def require(condition: bool, text: str) -> None:
    if not condition:
        raise SystemExit("  FEHLER  " + text)


def flat(tree: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in tree.items():
        out.update(flat(value, f"{prefix}{key}.") if isinstance(value, dict) else {prefix + key: value})
    return out


def check_files() -> None:
    say(f"{run.verify_original()} Autorendateien unverändert (Prüfsummen)")
    ours = FOLDER.parent / "moflow_official" / "models" / "context_encoder" / "juelich_encoder.py"
    if ours.exists():
        require(ours.read_bytes() == (FOLDER / "juelich_encoder.py").read_bytes(), "Jülich-Encoder weicht von moflow_official ab")
        say("Jülich-Encoder ist derselbe wie in moflow_official")


def check_settings(folder: Path) -> None:
    allowed = {"results_root_dir", "agents", "view", "MODEL.CONTEXT_ENCODER.NAME", "MODEL.CONTEXT_ENCODER.AGENTS",
               "MODEL.CONTEXT_ENCODER.USE_AGENT_ORDER_EMBEDDING"}
    for phase, name in (("teacher", "cor_fm.yml"), ("student", "imle.yml")):
        theirs = flat(yaml.safe_load((ORIGINAL / "cfg" / "eth_ucy" / name).read_text(encoding="utf-8")))
        for view in run.VIEWS:
            ours = flat(yaml.safe_load(run.config_file(phase, view, folder).read_text(encoding="utf-8")))
            changed = {key for key in set(ours) | set(theirs) if ours.get(key) != theirs.get(key)}
            require(changed <= allowed, f"{phase}/{view}: weitere Einstellungen geändert: {sorted(changed - allowed)}")
    say("Einstellungsdateien: nur Ausgabeordner, Encoder, Personenzahl und Sicht geändert")


def settings(phase: str, view: str, folder: Path, original: bool = False, agents: int = 1):
    """``cfg`` wie im Lauf (über ``parse_config`` und ``init_basics`` der Autoren); ``original`` nimmt ihren Encoder."""
    folder = folder / f"{phase}_{view}_{'autoren' if original else 'wir'}_{agents}"
    folder.mkdir(parents=True, exist_ok=True)
    file = run.config_file(phase, view, folder)
    if original:
        content = yaml.safe_load(file.read_text(encoding="utf-8"))
        content["MODEL"]["CONTEXT_ENCODER"].update(NAME="ETHEncoder", AGENTS=agents)
        content["agents"] = agents
        file.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    module, extra = (fm_eth, run.TEACHER) if phase == "teacher" else (imle_eth, run.STUDENT.replace("--load_pretrained", ""))
    module.back_up_code_git = lambda cfg, logger: None
    rotate = run.ROTATE if view == "solo" else ""
    args = run.call(module, f"--cfg {file} --exp pruefung {extra} --batch_size 2 {rotate} --fix_random_seed --seed 1")
    cfg, logger, _ = module.init_basics(args)
    logger.handlers.clear()
    cfg.device = "cpu"
    return cfg


def reference_file(path: Path, folder: Path) -> Path:
    """Dieselben Personen im Dateiformat der Autoren (nur ``traj``: 20 bekannte Punkte je Person)."""
    with open(path, "rb") as handle:
        scenes = pickle.load(handle)["scenes"]
    chosen = []
    for scene in scenes[:40]:
        full = np.asarray(scene["past_valid_mask"], bool).all(1) & np.asarray(scene["future_valid_mask"], bool).all(1)
        chosen.append(np.concatenate([np.asarray(scene["obs_traj"]), np.asarray(scene["fut_traj"])], 1)[full])
    target = folder / "original" / "bi2009"
    target.mkdir(parents=True, exist_ok=True)
    for name in ("train", "test"):
        with open(target / f"bi2009_{name}.pkl", "wb") as handle:
            pickle.dump({"traj": np.concatenate(chosen)}, handle)
    return folder


def check_data(path: Path, folder: Path) -> tuple[dict, dict]:
    cfg = settings("teacher", "solo", folder)
    theirs = ETHDataset(cfg=cfg, training=True, data_dir=str(reference_file(path, folder)), subset="bi2009",
                        rotate_time_frame=6)
    limits = {key: getattr(cfg, key) for key in ("fut_traj_min", "fut_traj_max", "past_traj_min", "past_traj_max")}
    ours = JuelichDataset(cfg, path, training=False, view="solo", rotate_time_frame=6, max_scenes=60)
    for key, value in limits.items():
        setattr(cfg, key, value)
    full = [i for i, item in enumerate(ours.items) if bool(item["context_valid"].all())][:len(theirs)]
    count = min(len(full), len(theirs), 400)
    a = seq_collate_eth([theirs[i] for i in range(count)])
    b = collate([ours[i] for i in full[:count]])
    worst = max(float((a[key] - b[key]).abs().max()) for key in a if key not in ("indexes", "batch_size"))
    require(worst < 1e-5, f"Merkmale weichen vom Lader der Autoren ab: {worst:.1e}")
    say(f"Solo: Merkmale von {count} Personen wie im Lader der Autoren (größte Abweichung {worst:.0e})")
    return {k: v[:6] if v.ndim else torch.tensor(6) for k, v in a.items()}, {k: v[:6] if v.ndim else torch.tensor(6) for k, v in b.items()}


def compare(kind: str, theirs, ours, batch_a: dict, batch_b: dict, draw) -> None:
    """Verlust, Gradient jedes einzelnen Gewichts und Ziehen beider Netze mit demselben Zufall."""
    results = []
    for network, batch in ((theirs, batch_a), (ours, batch_b)):
        network.train()
        network.zero_grad()
        torch.manual_seed(7)
        loss = network(batch, {"cur_epoch": 0})[0] if isinstance(network, FlowMatcher) else network(batch)[0]
        loss.backward()
        gradients = {name: value.grad.clone() for name, value in network.named_parameters() if value.grad is not None}
        network.eval()
        torch.manual_seed(8)
        with torch.no_grad():
            results.append((float(loss), gradients, draw(network, batch)))
    (loss_a, grad_a, a), (loss_b, grad_b, b) = results
    # In einer Szene stehen die Listenplätze der Autoren auf null; ihre Gewichte benutzt unser Netz dort nicht.
    only = set(grad_a) ^ set(grad_b)
    require(all(name.startswith(ORDER) for name in only), f"{kind}: Gradient nur in einem der Netze: {sorted(only)}")
    shared = sorted(set(grad_a) & set(grad_b))
    size = max(float(grad_a[name].abs().max()) for name in shared)
    slope = max(float((grad_a[name] - grad_b[name]).abs().max()) for name in shared) / size
    worst = float((a - b).abs().max())
    require(size > 0 and abs(loss_a - loss_b) <= LIMIT * abs(loss_a), f"{kind}: Verlust {loss_a} gegen {loss_b}")
    require(slope <= 1e-4, f"{kind}: Gradient weicht um {slope:.1e} des größten Eintrags ab")
    require(worst <= 1e-4, f"{kind}: gezogene Zukünfte weichen um {worst:.1e} ab")
    say(f"{kind}: Verlust {loss_a:.5f} = {loss_b:.5f}, Gradient aller {len(shared)} Gewichtsblöcke gleich "
        f"(größte Abweichung {slope:.0e}), gezogene Zukünfte gleich ({worst:.0e})")


def copy_weights(source, target, agents: int, scene: bool) -> None:
    """Gewichte des Autorennetzes in unseres; bei einer Szene stehen dort die Listenplätze auf null."""
    if scene:
        with torch.no_grad():
            for name, value in source.named_parameters():
                if "agent_order_embedding" in name or "mlp_pe.2" in name:
                    value.zero_()
    state = {key: value for key, value in source.state_dict().items()
             if not (scene and ("agent_order_embedding" in key or "agent_query_embedding" in key))}
    missing = target.load_state_dict(state, strict=not scene)
    require(all("agent_query_embedding" in key for key in missing.missing_keys) and not missing.unexpected_keys,
            f"Gewichte passen nicht: {missing}")


def draw_teacher(network, batch):
    return network.sample(batch, num_trajs=20)[0]


def draw_student(network, batch):
    return network(batch, num_to_gen=1)


def check_networks(kind: str, view: str, batch_a: dict, batch_b: dict, folder: Path, limits: dict) -> tuple:
    agents = int(batch_a["fut_traj"].shape[1])
    target = {"y_t": torch.randn(len(batch_a["fut_traj"]), 20, agents, 12, 2) * 0.1}
    pairs = {}
    for phase, (network_a, wrap_a), (network_b, wrap_b), draw in (
            ("teacher", (ETHMotionTransformer, FlowMatcher), (ViewTeacher, ViewFlowMatcher), draw_teacher),
            ("student", (ETHIMLETransformer, IMLE), (ViewStudent, ViewIMLE), draw_student)):
        cfg_a = settings(phase, view, folder, original=True, agents=agents)
        cfg_b = settings(phase, view, folder)
        for cfg in (cfg_a, cfg_b):
            for key, value in limits.items():
                setattr(cfg, key, value)
        if phase == "student":
            cfg_a.num_to_gen = cfg_b.num_to_gen = 3
        torch.manual_seed(3)
        theirs = wrap_a(cfg_a, network_a(cfg_a.MODEL, QUIET, cfg_a), QUIET)
        ours = wrap_b(cfg_b, network_b(cfg_b.MODEL, QUIET, cfg_b), QUIET)
        copy_weights(theirs, ours, agents, view == "scene")
        extra = target if phase == "student" else {}
        compare(f"{kind}, {phase.capitalize()}", theirs, ours, {**batch_a, **extra}, {**batch_b, **extra}, draw)
        pairs[phase] = ours
    return pairs["teacher"], pairs["student"]


def check_scene(path: Path, folder: Path) -> None:
    cfg = settings("teacher", "scene", folder)
    data = JuelichDataset(cfg, path, training=True, view="scene", max_scenes=200)
    limits = {key: getattr(cfg, key) for key in ("fut_traj_min", "fut_traj_max", "past_traj_min", "past_traj_max")}
    # Szene mit mehreren vollständigen Personen; für den Vergleich stehen nur sie auf der Fläche
    number = next(i for i, item in enumerate(data.items)
                  if 10 <= int(item["context_valid"][item["rows"]].all(1).sum()) <= 30 and len(item["context"]) > len(item["rows"]))
    batch = collate([data[number]])
    full = batch["context_valid"][0][batch["rows"][0]].all(1)
    keys = ("past_traj", "fut_traj", "past_traj_original_scale", "fut_traj_original_scale", "fut_traj_vel")
    theirs = {"batch_size": torch.tensor(1), **{key: batch[key][:, full] for key in keys}}
    persons = int(full.sum())
    ours = {**theirs, "context": theirs["past_traj_original_scale"], "context_valid": torch.ones(1, persons, 8, dtype=torch.bool),
            "rows": torch.arange(persons)[None]}
    teacher, _ = check_networks(f"Szene mit {persons} Personen", "scene", theirs, ours, folder, limits)

    # die ganze Szene: Nachbarn wirken, auch wenn sie selbst nicht vorhergesagt werden; Werte fehlender Schritte nicht
    teacher.eval()

    def sample(content):
        torch.manual_seed(5)
        with torch.no_grad():
            return teacher.sample(content, num_trajs=20)[0]

    base = sample(batch)
    require(base.shape[2] == batch["rows"].shape[1], "Zahl der vorhergesagten Personen stimmt nicht")
    others = sorted(set(range(batch["context"].shape[1])) - set(batch["rows"][0].tolist()))
    moved = copy.deepcopy(batch)
    moved["context"][0, others[0], :, :2] += 1.0
    shift = float((sample(moved) - base).abs().max())
    require(shift > 1e-6, "Eine Person, die nur Umgebung ist, hat keinen Einfluss")
    dirty = copy.deepcopy(batch)
    dirty["context"][~dirty["context_valid"]] = float("nan")
    missing = int((~batch["context_valid"]).sum())
    require(torch.equal(sample(dirty), base), "Werte an fehlenden Schritten wirken auf das Ergebnis")
    say(f"Szene {data.scenes[number]['index']}: {batch['context'].shape[1]} Personen im Encoder, {base.shape[2]} vorhergesagt; "
        f"Umgebung wirkt, {missing} fehlende Schritte wirken nicht über ihre Werte")
    order = torch.randperm(batch["context"].shape[1], generator=torch.Generator().manual_seed(0))
    place = torch.argsort(order)
    shuffled = {**batch, "context": batch["context"][:, order], "context_valid": batch["context_valid"][:, order],
                "rows": place[batch["rows"]]}
    worst = float((sample(shuffled) - base).abs().max())
    require(worst < 1e-4, f"Reihenfolge der Personen ändert das Ergebnis um {worst:.1e}")
    require(isinstance(teacher.model.agent_order_embedding, NoOrder), "Einbettung der Listenplätze ist noch da")
    say(f"Szene: Reihenfolge der Personen ohne Wirkung (größte Abweichung {worst:.0e})")


def check_counts(folder: Path) -> None:
    """Personen je Datei gegen die Zahlen der Festlegung."""
    expected = {"train": (1293, 45519), "val": (349, 10072)}
    for name, (scenes, persons) in expected.items():
        found = read_scenes(folder / f"bi2009_{name}.pkl")
        total = sum(len(scene["rows"]) for scene in found)
        require((len(found), total) == (scenes, persons), f"{name}: {len(found)} Szenen, {total} Personen")
        say(f"{name}: {scenes} Szenen mit {persons} vorherzusagenden Personen (Messung A)")


def check_run(view: str, data_dir: Path, folder: Path) -> None:
    """Alle drei Schritte mit wenigen Szenen und zwei Epochen, genau über den Aufruf des Serverjobs."""
    scenes = {"solo": 2, "scene": 4}[view]
    for phase in ("teacher", "samples", "student"):
        command = [sys.executable, "-m", "moflow_baseline.run", phase, "--view", view, "--run-dir", str(folder / view),
                   "--data-dir", str(data_dir), "--max-scenes", str(scenes), "--workers", "0", "--epochs", "2"]
        done = subprocess.run(command, capture_output=True, text=True, cwd=FOLDER.parent)
        require(done.returncode == 0, f"{view}/{phase}:\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}")
    say(f"{view}: Teacher, Ziehen und Student laufen durch (2 Epochen, {scenes} Szenen, {run.device_name()})")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Baselines gegen den Autorencode prüfen.")
    parser.add_argument("part", nargs="?", choices=("core", "scene", "solo"), default="core")
    parser.add_argument("--data-dir", default=run.DATA_DIR)
    own = parser.parse_args(argv)
    logging.disable(logging.INFO)  # die Autoren schreiben je Aufruf die ganze Einstellungsdatei ins Protokoll
    run.prepare_process()
    torch.set_num_threads(2)
    data_dir = Path(own.data_dir).resolve()
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        if own.part != "core":
            check_run(own.part, data_dir, folder)
            return
        check_files()
        check_settings(folder)
        check_counts(data_dir)
        path = data_dir / "bi2009_val.pkl"
        batch_a, batch_b = check_data(path, folder)
        cfg = settings("teacher", "solo", folder)
        JuelichDataset(cfg, path, training=True, view="solo", rotate_time_frame=6, max_scenes=60)
        limits = {key: getattr(cfg, key) for key in ("fut_traj_min", "fut_traj_max", "past_traj_min", "past_traj_max")}
        check_networks("Solo", "solo", batch_a, batch_b, folder, limits)
        check_scene(path, folder)
    print("Alle Prüfungen bestanden.")


if __name__ == "__main__":
    main()
