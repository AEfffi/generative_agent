"""Nur lokale Validierungsartefakte lesen. Kein Modellimport und keine Datensatz- oder Netzabfrage."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
VAL = ROOT / "outputs/abschluss_20261115"
EGO = ROOT / "outputs/ego_moflow/ego_moflow_orakel_20261211"
TABLE = VAL / "endtabelle"
PROBE = VAL / "endtabelle_probe_20261218_0036"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_table(folder, group, expected):
    path = folder / f"lauf_{group}.json"
    manifest = read(path) if path.exists() else None
    if manifest and (manifest["split"] != "val" or manifest["indizes"] != expected):
        raise ValueError(f"{path.name} weicht vom geplanten Val-Lauf ab")
    indices, empty, models = [], [], set()
    for scene in sorted((folder / "teile" / group).glob("szene_*.npz")):
        with ZipFile(scene) as z:
            if z.testzip() is not None:
                raise ValueError(f"{scene.name} hat einen CRC-Fehler")
        with np.load(scene, allow_pickle=False) as data:
            info = json.loads(str(data["meta"]))
            i = info["index"]
            if not manifest or info["stamp"] != manifest["stamp_id"] or i not in expected:
                raise ValueError(f"{scene} hat eine falsche Kennung")
            if scene.name != f"szene_{i:04d}.npz" or i in indices or info["modelle"] != manifest["modelle"]:
                raise ValueError(f"{scene} passt nicht zum Manifest")
            indices.append(i)
            if info["leer"]:
                empty.append(i)
                continue
            for name in info["modelle"]:
                models.add(name)
                for key in ["ade_m", "fde_m", "kontakt", "endstillstand", "wand", "tempo_rel", "seite", "streuung_m"]:
                    if name + "|" + key not in data.files:
                        raise ValueError(f"{scene.name}, {name}, {key} fehlt")
    missing = sorted(set(expected) - set(indices))
    return dict(stamp=manifest["stamp_id"] if manifest else None, soll=len(expected), vorhanden=len(indices),
                leer=len(empty), auswertbar=len(indices)-len(empty), fehlend=len(missing),
                erste_luecken=missing[:6], letzte_luecken=missing[-3:],
                fehlend_modulo_3={str(j): sum(i % 3 == j for i in missing) for j in range(3)},
                modellschluessel=sorted(models))


def checkpoint_check():
    # Nur die für die Validierungsprobe dokumentierten lokalen Gewichtsdateien prüfen.
    files = [PROBE / f"lauf_{g}.json" for g in ("schnell", "spdiff", "vergleich")]
    files += [EGO / "welten/lauf_welten.json", EGO / "volle_szene/lauf_orakel.json"]
    cache, result = {}, {}
    for path in files:
        for name, spec in read(path)["checkpoints"].items():
            if name.startswith("egomf") and name not in ("egomf_w6b_a_o2s_top15", "egomf_w6b_a_o2z_top15"):
                continue
            fp = (ROOT / spec["pfad"]).resolve()
            if not fp.is_relative_to(ROOT) or fp.suffix not in (".pt", ".pth"):
                raise ValueError(f"Unbekannter Gewichtsdateityp für {name}")
            if fp not in cache:
                if fp.is_file():
                    with fp.open("rb") as handle:
                        cache[fp] = hashlib.file_digest(handle, "sha256").hexdigest()
                else:
                    cache[fp] = None
            result[name] = dict(pfad=spec["pfad"], vorhanden=bool(cache[fp]), soll=spec["sha256"],
                                passt=cache[fp] == spec["sha256"])
    return result


def rose_counts():
    result = {}
    for folder in (VAL / "nachbarrose_t1_punkt", VAL / "nachbarrose_t1_punkt_spdiff_referenz", EGO / "nachbarrose_t1_punkt"):
        recorded = read(folder / "lauf.json")
        result[str(folder.relative_to(ROOT))] = dict(
            stamp=recorded["stamp_id"], abstaende=recorded["verschiebungen_m"],
            dateien={p.name: len(list(p.glob("szene_*.npz"))) for p in sorted((folder / "teile").iterdir()) if p.is_dir()})
    return result


def main():
    groups = ("schnell", "vergleich", "spdiff")
    result = {
        "umfang": "Vorhandene val-Artefakte, keine Berechnung von Vorhersagen. Dateizahlen sind keine Ergebnisfreigabe.",
        "endtabelle": {g: audit_table(TABLE, g, list(range(373))) for g in groups},
        "probe": {g: audit_table(PROBE, g, [0, 93, 186]) for g in groups},
        "nachbarrosen": rose_counts(), "gewichtsdateien": checkpoint_check(),
        "code_sha256": {s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in (
            "model_comparison/endtabelle_run.py", "model_comparison/endtabelle_report.py",
            "model_comparison/endtabelle_nacht.sh", "model_comparison/explain_t1_run.py",
            "ego_moflow/decide.py", "ego_moflow/finetune.py", "model_comparison/ego_moflow_orakel.py",
            "model_comparison/ego_moflow_orakel_welten.py", "model_comparison/ego_moflow_welten.py")},
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
