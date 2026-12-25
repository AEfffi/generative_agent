"""Stand eines Laufs für die Server-Skripte: ``leer``, ``teilweise`` oder ``fertig`` (eine Zeile).

    python -m ego_moflow.status --run-dir outputs/ego_moflow/<Reihe>/teacher_seed42 --kind teacher --epochs 50
    python -m ego_moflow.status --run-dir … /student_seed42 --kind student --epochs 50 --score-epochs 20

Teacher fertig: ``checkpoints/last.pt`` steht auf der letzten Epoche. Student fertig: zusätzlich ``z_probe.json`` und,
wenn ein Kopf trainiert wird, ``checkpoints/score_last.pt`` auf dessen letzter Epoche.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def epoch_of(path: Path) -> int:
    """Zahl der fertigen Epochen in einem Checkpoint (0, wenn es ihn nicht gibt)."""
    if not path.is_file():
        return 0
    return int(torch.load(path, map_location="cpu", weights_only=False)["epoch"]) + 1


def state(run_dir: Path, kind: str, epochs: int, score_epochs: int = 0) -> str:
    run_dir = Path(run_dir)
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return "leer"
    if epoch_of(run_dir / "checkpoints" / "last.pt") < epochs:
        return "teilweise"
    if kind == "student":
        if not (run_dir / "z_probe.json").is_file():
            return "teilweise"
        if score_epochs and epoch_of(run_dir / "checkpoints" / "score_last.pt") < score_epochs:
            return "teilweise"
    return "fertig"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--kind", choices=("teacher", "student"), required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--score-epochs", type=int, default=0)
    args = parser.parse_args(argv)
    print(state(Path(args.run_dir), args.kind, args.epochs, args.score_epochs))


if __name__ == "__main__":
    main()
