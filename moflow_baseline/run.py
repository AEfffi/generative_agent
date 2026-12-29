"""Startet die unveränderten Skripte der Autoren (``fm_eth.py``, ``eval_eth.py``, ``imle_eth.py``) auf bi2009.

  python -m moflow_baseline.run teacher --view scene --run-dir outputs/moflow_baseline/<Reihe>/scene_seed42
  python -m moflow_baseline.run samples --view scene --run-dir ...   # Teacher zieht die Ziele für den Student
  python -m moflow_baseline.run student --view scene --run-dir ...

``--view scene`` ist die Original-Baseline (ganze Szene gemeinsam, wie die Autoren bei ihren Basketballdaten),
``--view solo`` Solo-MoFlow (jede Person einzeln, wie die Autoren bei ihren Fußgängerdaten).

Die Schalter sind die aus der README der Autoren für ETH/UCY. Abweichend steht in der Sicht ``scene`` eine Szene je
Schritt (im Mittel 35 vorhergesagte Personen; die Autoren nehmen 32 bis 48 Personen) und die Drehung in Laufrichtung
entfällt. An der Stelle, an der die Autoren während des Trainings auf ihrem Testsatz auswerten, steht hier val: Der
Trainer behält als ``checkpoint_best`` den Stand mit dem kleinsten minADE auf val. Der Testsatz kommt nicht vor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from .network import FOLDER, ORIGINAL, ViewFlowMatcher, ViewIMLE, ViewStudent, ViewTeacher
from .data import VIEWS, JuelichDataset, collate, read_samples

DATA_DIR = "data/interim/moflow_bi2009/original/bi2009"
ROTATE = "--rotate --rotate_time_frame 6"
TEACHER = "--tied_noise --fm_in_scaling --checkpt_freq 1 --init_lr 1e-4"
SAMPLES = ("--sampling_steps 100 --solver lin_poly --lin_poly_p 5 --lin_poly_long_step 1000 --save_samples "
           "--eval_on_train")
STUDENT = "--checkpt_freq 1 --epochs 50 --init_lr 1e-4 --num_to_gen 20 --load_pretrained"
BATCH = {"teacher": {"scene": 1, "solo": 32}, "samples": {"scene": 1, "solo": 1000}, "student": {"scene": 1, "solo": 24}}


def config_file(phase: str, view: str, run_dir: Path) -> Path:
    """Einstellungsdatei der Autoren mit den nötigen Änderungen: Ausgabeordner, Encoder, Personenzahl, Sicht."""
    source = ORIGINAL / "cfg" / "eth_ucy" / {"teacher": "cor_fm.yml", "student": "imle.yml"}[phase]
    settings = yaml.safe_load(source.read_text(encoding="utf-8"))
    settings.update(results_root_dir=str(run_dir), agents=1, view=view)
    # Listenplätze zählen nicht; bei einer einzelnen Person ist die Einbettung eine Konstante und bleibt wie im Original
    settings["MODEL"]["CONTEXT_ENCODER"].update(NAME="JuelichEncoder", AGENTS=1, USE_AGENT_ORDER_EMBEDDING=view == "solo")
    target = run_dir / f"{phase}.yml"
    target.write_text(yaml.safe_dump(settings, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target


def checkpoint(run_dir: Path, phase: str, which: str = "best") -> Path:
    found = sorted(run_dir.glob(f"{phase}/*/models/checkpoint_{which}.pt"))
    if len(found) != 1:
        raise FileNotFoundError(f"{run_dir}/{phase}: genau ein checkpoint_{which}.pt erwartet, gefunden {len(found)}")
    return found[0]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_original() -> int:
    """Prüfsummen von ``original/`` gegen die Liste; jede Abweichung ist ein Fehler."""
    lines = (FOLDER / "original.sha256").read_text(encoding="utf-8").split("\n")
    expected = dict(reversed(line.split(None, 1)) for line in lines if line.strip())
    present = {str(path.relative_to(ORIGINAL)) for path in ORIGINAL.rglob("*")
               if path.is_file() and "__pycache__" not in path.parts and not path.name.startswith(".")}
    if present != set(expected):
        raise RuntimeError(f"original/ hat andere Dateien als die Liste: {sorted(present ^ set(expected))}")
    changed = [name for name, value in expected.items() if sha256(ORIGINAL / name) != value]
    if changed:
        raise RuntimeError(f"original/ ist nicht mehr unverändert: {changed}")
    return len(expected)


class _Clock:
    """Ersatz für ``torch.cuda.Event`` ohne CUDA (nur für Prüfungen auf dem Mac; der Autorencode misst damit die Zeit)."""

    def __init__(self, enable_timing=True):
        self.time = 0.0

    def record(self):
        self.time = time.perf_counter()

    def elapsed_time(self, other):
        return 1000.0 * (other.time - self.time)


def prepare_process() -> None:
    if not torch.cuda.is_available():
        os.environ["ACCELERATE_USE_CPU"] = "true"
        torch.cuda.Event = _Clock
        torch.cuda.synchronize = lambda *args, **kwargs: None


def device_name() -> str:
    return torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"


def call(module, line: str):
    """``parse_config`` des Autorenskripts mit dieser Befehlszeile; der Datensatzname wird danach eingesetzt, weil die
    Autoren nur ihre fünf Namen zulassen."""
    before = sys.argv
    sys.argv = [module.__name__ + ".py", *line.split(), "--subset", "eth"]
    try:
        args = module.parse_config()
    finally:
        sys.argv = before
    args.subset = "bi2009"
    return args


def note(run_dir: Path, phase: str, content: dict) -> None:
    file = run_dir / "protokoll.json"
    record = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    record.setdefault(phase, {}).update(content)
    file.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")


def datasets(cfg, own, samples=None):
    parts = [JuelichDataset(cfg, Path(own.data_dir) / f"bi2009_{name}.pkl", training=name == "train", view=own.view,
                            rotate_time_frame=6, samples=samples if name == "train" else None,
                            max_scenes=own.max_scenes) for name in ("train", "val")]
    return parts


def loader(dataset, batch_size: int, shuffle: bool, workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers, collate_fn=collate,
                      pin_memory=torch.cuda.is_available())


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Original-Baseline und Solo-MoFlow auf bi2009 trainieren.")
    parser.add_argument("phase", choices=("teacher", "samples", "student"))
    parser.add_argument("--view", choices=VIEWS, required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4, help="wie bei den Autoren 4")
    parser.add_argument("--epochs", type=int, help="nur für Probeläufe; sonst 150 (Teacher) und 50 (Student)")
    parser.add_argument("--max-scenes", type=int, help="nur für Probeläufe: die ersten Szenen je Datei")
    own = parser.parse_args(argv)
    prepare_process()
    files = verify_original()
    run_dir = Path(own.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if own.phase != "samples" and list(run_dir.glob(f"{own.phase}/*/models/checkpoint_last.pt")):
        print(f"{own.phase} ist in {run_dir} schon fertig.")
        return
    batch = BATCH[own.phase][own.view]
    rotate = ROTATE if own.view == "solo" else ""
    seed = f"--fix_random_seed --seed {own.seed}"
    began = time.time()

    import eval_eth
    import fm_eth
    import imle_eth

    for module in (fm_eth, eval_eth):
        module.ETHMotionTransformer, module.FlowMatcher = ViewTeacher, ViewFlowMatcher
    imle_eth.ETHIMLETransformer, imle_eth.IMLE = ViewStudent, ViewIMLE
    for module in (fm_eth, imle_eth):  # die Autoren sichern hier den Git-Stand; bei uns stehen die Prüfsummen im Protokoll
        module.back_up_code_git = lambda cfg, logger: None

    if own.phase == "teacher":
        module, kind = fm_eth, "teacher"
        line = f"--cfg {config_file('teacher', own.view, run_dir)} --exp seed{own.seed} {TEACHER} --batch_size {batch} {rotate} {seed}"
        if own.epochs:
            line += f" --epochs {own.epochs}"
    elif own.phase == "samples":
        module, kind = eval_eth, "teacher"
        line = f"--ckpt_path {checkpoint(run_dir, 'teacher')} {SAMPLES} --batch_size {batch} {rotate}"
    else:
        module, kind = imle_eth, "student"
        extra = STUDENT if not own.epochs else STUDENT.replace("--epochs 50", f"--epochs {own.epochs}")
        line = (f"--cfg {config_file('student', own.view, run_dir)} --exp seed{own.seed} {extra} --batch_size {batch} "
                f"{rotate} {seed} --ckpt_path {checkpoint(run_dir, 'teacher')}")
    args = call(module, line)
    cfg, logger, tb_log = module.init_basics(args)

    samples = None
    if own.phase == "student":
        samples = read_samples(checkpoint(run_dir, "teacher").parent.parent / "samples")
    train, val = datasets(cfg, own, samples)
    shuffle = own.phase != "samples"
    train_loader = loader(train, batch, shuffle, own.workers)
    val_loader = loader(val, 1 if own.view == "scene" else int(cfg.test_batch_size), False, own.workers)
    limits = {key: float(getattr(cfg, key)) for key in ("fut_traj_min", "fut_traj_max", "past_traj_min", "past_traj_max")}
    note(run_dir, own.phase, {
        "befehl": f"{module.__name__}.py {line} --subset bi2009", "sicht": own.view, "original_dateien": files,
        "code_sha256": {path.name: sha256(path) for path in sorted(FOLDER.glob("*.py"))},
        "daten_sha256": {part.path.name: sha256(part.path) for part in (train, val)},
        "eintraege": {"train": len(train), "val": len(val)}, "normierung": limits,
        "python": platform.python_version(), "torch": torch.__version__,
        "geraet": device_name()})
    network = module.build_network(cfg, args, logger)
    if own.phase == "student":
        trainer_class = imle_eth.IMLETrainer
    else:
        trainer_class = module.Trainer
    trainer = trainer_class(cfg, network, train_loader, val_loader, tb_log=tb_log, logger=logger,
                            gradient_accumulate_every=1, ema_decay=0.995, ema_update_every=1,
                            save_samples=own.phase == "samples")
    if own.phase == "samples":
        trainer.test(mode="best", eval_on_train=True)
    else:
        trainer.train()
    note(run_dir, own.phase, {"minuten": round((time.time() - began) / 60, 1),
                              "checkpoints": {path.name: sha256(path) for path in
                                              sorted(run_dir.glob(f"{kind}/*/models/checkpoint_[bl]*.pt"))}})


if __name__ == "__main__":
    main()
