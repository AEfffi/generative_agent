"""Das ``src``-Layout waehrend der Tests importierbar machen, ohne Installation."""

import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _synthetic_recording(name: str, speed: float):
    """Zwei Personen gehen mit konstanter Geschwindigkeit in entgegengesetzte Richtungen."""
    from pedestrian_fm.data.parser import AgentTrack, Recording

    frames = np.arange(40, dtype=np.int64)
    tracks = {}
    for agent_id, sign in ((1, 1.0), (2, -1.0)):
        x = sign * speed * 0.4 * frames
        y = np.full(frames.shape, 1.0 + 0.5 * agent_id)
        tracks[agent_id] = AgentTrack(agent_id=agent_id, frames=frames, xy=np.stack([x, y], axis=1))
    return Recording(name=name, tracks=tracks, frame_min=0, frame_max=39)


@pytest.fixture
def synthetic_recording():
    """Fabrik ``(name, speed) -> Recording`` fuer kleine, vollstaendig bekannte Aufnahmen."""
    return _synthetic_recording


@pytest.fixture
def synthetic_interim(tmp_path):
    """``data/interim``-aehnlicher Ordner mit dem Datensatz ``moflow_tiny`` (Subset ``tiny``).

    Je Split eine eigene Aufnahme mit zwei entgegenkommenden Personen. Rueckgabe ist
    der Ordner, der ``moflow_tiny`` enthaelt (wie ``data/interim``).
    """
    from pedestrian_fm.data.unify import build_socialgan_pickle, save_socialgan_pickle

    root = tmp_path / "interim"
    pickle_dir = root / "moflow_tiny" / "original" / "tiny"
    for split, speed in (("train", 1.0), ("val", 0.9), ("test", 1.1)):
        recording = _synthetic_recording(f"rec_{split}", speed)
        data = build_socialgan_pickle({recording.name: recording}, obs_len=8, pred_len=12)
        data.update(scene_stride=1, max_train_context_slots=None, max_eval_context_slots=None,
                    source_dataset="synthetic", target_dt=0.4, mask_contract="causal_tri_mask_completion_v2")
        save_socialgan_pickle(data, pickle_dir / f"tiny_{split}.pkl")
    return root
