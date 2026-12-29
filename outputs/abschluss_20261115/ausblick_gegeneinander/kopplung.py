"""Modelle gegeneinander: kleine Probe für den Ausblick (26.12.2026), eine val-Szene, kein test.

Festlegung vor dem ersten Lauf: FESTLEGUNG.md. Ein Modell bewegt alle, die nach rechts gehen, das andere alle, die nach
links gehen. In jedem Schritt sagen beide aus derselben Lage vorher, dann rücken alle gleichzeitig vor.

    nice -n 19 .venv/bin/python outputs/abschluss_20261115/ausblick_gegeneinander/kopplung.py

Eingefrorener Code wird nur importiert. Ausgabe: bahnen_257.npz und ERGEBNIS.md, das Bild macht bild.py daraus.
Den Test über mehrere Szenen macht kurztest.py mit den Funktionen von hier.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

from agent_based_pedestrians.data import Observation, Targets  # noqa: E402
from agent_based_pedestrians.rollout import advance  # noqa: E402
from agent_based_pedestrians.rollout import rollout as policy_rollout  # noqa: E402
from agent_based_pedestrians.scenes import ego_anchor_view, to_observation, wall_boxes  # noqa: E402
from ego_moflow.decide import rollout as ego_rollout  # noqa: E402
from model_comparison import closed_loop  # noqa: E402
from model_comparison import ego_moflow_orakel as orakel  # noqa: E402
from model_comparison import endtabelle_run as table  # noqa: E402
from model_comparison import thinning_run  # noqa: E402
from model_comparison.real_distances import closest_approach, person_hits  # noqa: E402
from model_comparison.run import checkpoint_path  # noqa: E402
from moflow_objectives.behavior import fitted_velocity, frames  # noqa: E402
from moflow_objectives.losses import wall_crossing  # noqa: E402
from simple_social_step.model import SceneState  # noqa: E402

SCENE, STEPS, DT = 257, 12, 0.4
SHOWN = (139, 143, 192, 180)  # FESTLEGUNG.md: zwei nach rechts, zwei nach links
PAIRS = ((139, 192), (143, 180))  # die zwei Gegenbegegnungen dazu
PAIRINGS = (("policy", "ego"), ("policy", "gru"))
EGO = "egomf_w6b_a_o2s_top15"
STUDENT = ("**Paarung 3 (MoFlow Student, `k = 1`) entfällt.** Ein Eigenlauf dauerte im ersten Durchgang 7,1 s, die drei Läufe hätten "
           "also etwa 21 s gebraucht. Festgelegt waren höchstens 10 s.")
LABEL = {"policy": "Agenten-Policy", "ego": "Ego-MoFlow", "gru": "Social-GRU", "ego_ohne": "Ego-MoFlow ohne Vorausschau",
         "moflow": "MoFlow (k = 1)", "spdiff": "SPDiff"}
STORED = {"policy": ("schnell", "agent_s42"), "ego": ("ego_voraus", EGO), "gru": ("schnell", "gru"),
          "ego_ohne": ("ego_medoid", "egomf_w6b_a"), "spdiff": ("spdiff", "spdiff")}  # Endtabelle, val
ENDTABELLE = ROOT / "outputs/abschluss_20261115/endtabelle/teile"
OTHER_STORES = {"policy": ("outputs/abschluss_20261115/rosen_szene_257_punkt/teile/agent_s42/bild_0257.npz", "vorhersage"),
                "ego": ("output/overleaf/kapitel4_grafiken/Claude_Ego/k4_ego_schritt_szene.npz", "vorausschau")}


# Ströme ------------------------------------------------------------------------------------------------------------

def goes_right(past: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Strom je Person [A] nur aus der Vergangenheit: True = von links nach rechts."""
    run = np.zeros(len(past), dtype=int)  # Länge des lückenlosen Stücks bis zum Anker
    for column in range(valid.shape[1] - 1, -1, -1):
        run += valid[:, column] & (run == valid.shape[1] - 1 - column)
    forward, _, _ = frames(fitted_velocity(np.where(valid[..., None], past, 0.0), valid, DT))
    along = np.where(run >= 4, forward[:, 0],
                     np.where(run >= 2, past[:, -1, 0] - past[:, -2, 0], -past[:, -1, 0]))  # ein Punkt: vom Gangende weg
    if not np.isfinite(along).all() or (along == 0).any():
        raise ValueError("Mindestens eine Person ohne klare Richtung")
    return along > 0


# Modelle: propose() sagt den nächsten Ort aller Personen vorher, accept() übernimmt die gemeinsame neue Lage ----------

class Window:
    """Policy und Ego-MoFlow: kein eigener Zustand, nur die letzten acht Punkte aller Personen."""

    def __init__(self, displacement, obs: Observation):
        self.displacement, self.obs = displacement, obs

    def propose(self) -> torch.Tensor:
        return advance(self.obs, self.displacement(self.obs)).history[0, :, -1].double()

    def accept(self, position: torch.Tensor, own: torch.Tensor) -> None:
        obs = self.obs
        point = position.to(obs.history.dtype)[None, :, None]
        self.obs = Observation(torch.cat((obs.history[:, :, 1:], point), 2),
                               torch.cat((obs.valid[:, :, 1:], obs.agents[..., None]), 2), obs.agents, obs.walls)


class Gru:
    """Social-GRU: führt je Person einen Zustand mit; fremde Personen werden wie bei ``teacher_position`` eingesetzt."""

    def __init__(self, model, inputs):
        self.model, self.mask = model, inputs.agent_mask
        self.state = model.encode_history(inputs.past_position, inputs.past_valid, inputs.agent_mask)

    def propose(self) -> torch.Tensor:
        self.next = self.model.step(self.state, self.mask).state
        return self.next.position[0].double()

    def accept(self, position: torch.Tensor, own: torch.Tensor) -> None:
        new, keep = self.next, own[None, :, None]
        place = torch.where(keep, new.position, position.to(new.position.dtype)[None])
        velocity = torch.where(keep, new.velocity, (place - self.state.position) / DT)
        self.state = SceneState(position=place, velocity=velocity, velocity_known=new.velocity_known, hidden=new.hidden,
                                step=new.step)


class MoFlow:
    """MoFlow-Student mit k = 1: sagt 12 Schritte vorher, geht den ersten der Welt 0 und sagt neu vorher (wie ``closed_loop.rollout``)."""

    def __init__(self, predict, raw: dict, seed: int):
        self.predict, self.raw, self.seed = predict, raw, seed

    def propose(self) -> torch.Tensor:
        return torch.as_tensor(self.predict(self.raw, self.seed)[0, :, 0]).double()

    def accept(self, position: torch.Tensor, own: torch.Tensor) -> None:
        self.raw = closed_loop.advance_raw(self.raw, position[:, None].numpy())


class SPDiff:
    """SPDiff: eine Zukunft (die erste der 20 aus der Endtabelle, festes Rauschen). Fremde Personen kommen wie im Training
    über ``acceleration_target`` an ihren Ort."""

    def __init__(self, model, inputs, noise: torch.Tensor, options: dict):
        self.model, self.noise, self.options, self.step = model, noise, options, 0
        self.state = model.encode_history(inputs.past_position, inputs.past_valid, inputs.agent_mask)

    def propose(self) -> torch.Tensor:
        self.push = self.model._sample_step(self.state, generator=None, initial_noise=self.noise[:, 0, self.step], **self.options)
        return self.model.advance(self.state, self.push).position[0].double()

    def accept(self, position: torch.Tensor, own: torch.Tensor) -> None:
        given = self.model.acceleration_target(self.state, position.to(self.push.dtype)[None])
        self.state = self.model.advance(self.state, torch.where(own[None, :, None], self.push, given))
        self.step += 1


@torch.no_grad()
def play(rightward, leftward, right: torch.Tensor) -> np.ndarray:
    """Bahnen [A,12,2]: ``rightward`` bewegt die Personen mit ``right``, ``leftward`` alle anderen."""
    path = []
    for _ in range(STEPS):
        position = torch.where(right[:, None], rightward.propose(), leftward.propose())
        rightward.accept(position, right)
        leftward.accept(position, ~right)
        path.append(position)
    return torch.stack(path, 1).numpy()


# Laden -------------------------------------------------------------------------------------------------------------

def load_models(stride: int = SCENE, extra: str | None = None) -> SimpleNamespace:
    """Modelle genau wie in der Endtabelle, dazu jede ``stride``-te val-Szene (257 ist eine Primzahl: nur 0 und 257).
    ``extra``: zusätzlich "moflow" oder "spdiff"."""
    table.verify_ego_code()
    thinning_run.GROUPS["gegeneinander"] = ("gru", "agent_s42", "student", "spdiff")  # nur in diesem Prozess
    runner = thinning_run.Runner(SimpleNamespace(
        gruppe="gegeneinander", modelle=["gru", "agent_s42", {"moflow": "student"}.get(extra, extra)], stride=stride, stufen=[0.0],
        ziehungen=[1], max_szenen=None, nur_stempel=False, device="cpu", split="val"))
    ego_path = checkpoint_path(thinning_run.CHECKPOINTS["egomf_w6b_a"])
    used = {**runner.stamp["checkpoints"], EGO: {"pfad": str(ego_path.relative_to(ROOT)), "sha256": table.file_sha256(ego_path)}}
    table.verify_manifest({"checkpoints": used, "spdiff": runner.stamp["spdiff"]},
                          json.loads((ROOT / "docs/Endstand_Liste_Testlauf_2026-12-23.json").read_text(encoding="utf-8")))
    base, _ = thinning_run.load_ego_moflow("egomf_w6b_a", ego_path)
    chooser = orakel.OracleChooser(base, *orakel.MODELS[EGO][1:], contact_m=runner.contact_m)
    return SimpleNamespace(runner=runner, checkpoints=used, policy=runner.agents["agent_s42"], gru=runner.suite.models["gru"].handle,
                           chooser=chooser, choosers={"ego": chooser, "ego_ohne": base},
                           moflow=closed_loop.SuitePredictor(runner.suite, "moflow_student") if extra == "moflow" else None,
                           spdiff=runner.suite.models["spdiff"].handle if extra == "spdiff" else None)


def load_scene(models: SimpleNamespace, scene: int) -> SimpleNamespace:
    """Eine Szene mit allen Personen; ``new`` startet je Modell einen frischen Lauf."""
    runner = models.runner
    number = runner.indices.index(scene)
    item = runner.wrapped[scene]
    ids = item["agent_ids"].numpy()
    batch = runner.batches(scene, ids)["base"][0]
    if batch.inputs.agent_mask.shape != (1, len(ids)) or not bool(batch.inputs.agent_mask.all()):
        raise ValueError("In der Szene fehlen Personen")
    obs, _ = to_observation(batch, runner.bands)
    raw, seed = thinning_run.thinned_raw(runner.raw_scenes[scene], ids), thinning_run.MODEL_SEED + scene
    if not np.array_equal(np.asarray(raw["agent_ids"]), ids):
        raise ValueError("Die Rohszene hat eine andere Reihenfolge")
    noise = options = None
    if models.spdiff:  # dasselbe Startrauschen wie in der Endtabelle, davon die erste Zukunft
        noise = runner.spdiff_noise(seed, len(ids))[:, :1]
        options = {key: runner.spdiff_options(seed)[key] for key in ("sampling_steps", "sampler")}
    new = {"policy": lambda: Window(lambda o: models.policy(o).displacement, obs), "gru": lambda: Gru(models.gru, batch.inputs),
           "ego": lambda: Window(lambda o: models.chooser.decide(o)[0], obs),
           "ego_ohne": lambda: Window(lambda o: models.choosers["ego_ohne"].decide(o)[0], obs),
           "moflow": lambda: MoFlow(models.moflow, raw, seed), "spdiff": lambda: SPDiff(models.spdiff, batch.inputs, noise, options)}
    past, valid = batch.inputs.past_position[0].double().numpy(), batch.inputs.past_valid[0].numpy().astype(bool)
    return SimpleNamespace(
        **vars(models), scene=scene, raw=raw, seed=seed, noise=noise, options=options, new=new, ids=ids, obs=obs, inputs=batch.inputs, past=past, valid=valid,
        right=goes_right(past, valid), rows=runner.layout.rows[number], truth=runner.layout.truth[number], recording=str(item["recording_name"]),
        future=np.where(batch.targets.future_valid[0].numpy()[..., None], batch.targets.future_position[0].numpy(), np.nan))


# Gegenproben -------------------------------------------------------------------------------------------------------

def largest_gap(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(first, float) - np.asarray(second, float), axis=-1).max())


@torch.no_grad()
def normal_rollout(world, name: str) -> np.ndarray:
    """Der unveränderte Rollout des eingefrorenen Codes [A,12,2]."""
    if name == "policy":
        return policy_rollout(world.policy, world.obs, STEPS).positions[0].double().numpy()
    if name in world.choosers:
        return ego_rollout(world.choosers[name], world.obs, STEPS)[0][0].double().numpy()
    if name == "moflow":
        return closed_loop.rollout(world.raw, world.moflow, k=1, worlds=[0], seed_of_round=closed_loop.fixed_seed(world.seed), horizon=STEPS)[0][0]
    values = world.inputs
    if name == "spdiff":
        return world.spdiff.sample(values.past_position, values.past_valid, values.agent_mask, horizon=STEPS, num_samples=1,
                                   initial_noise=world.noise, **world.options)[0, 0].double().numpy()
    return world.gru.rollout(values.past_position, values.past_valid, values.agent_mask, horizon=STEPS).positions[0].double().numpy()


@torch.no_grad()
def replay(world, name: str, tracks: np.ndarray, own: np.ndarray) -> float:
    """Jeden Schritt aus den fertigen Bahnen mit dem eingefrorenen Code nachrechnen: größte Abweichung der Personen
    ``own`` in Metern. Policy und Ego-MoFlow über ``ego_anchor_view``, Social-GRU über ``teacher_position``."""
    given = torch.as_tensor(tracks, dtype=torch.float32)[None]
    if name == "gru":
        values = world.inputs
        foreign = torch.as_tensor(~own)[None, :, None].expand(1, -1, STEPS)
        found = world.gru.rollout(values.past_position, values.past_valid, values.agent_mask, horizon=STEPS,
                                  teacher_position=given, teacher_valid=foreign).positions[0].numpy()
        return largest_gap(found[own], tracks[own])
    if name == "moflow":
        steps = []
        for step in range(STEPS):  # Lage je Schritt neu aus den fertigen Bahnen, höchstens 8 Punkte auf einmal
            raw = world.raw
            for begin in range(0, step, 8):
                raw = closed_loop.advance_raw(raw, tracks[:, begin:min(begin + 8, step)])
            steps.append(world.moflow(raw, world.seed)[0, :, 0])
        return largest_gap(np.stack(steps, 1)[own], tracks[own])
    if name == "spdiff":  # Lage je Schritt nur aus den fertigen Bahnen, auch für die eigenen Personen
        model, values, steps = world.spdiff, world.inputs, []
        state = model.encode_history(values.past_position, values.past_valid, values.agent_mask)
        for step in range(STEPS):
            push = model._sample_step(state, generator=None, initial_noise=world.noise[:, 0, step], **world.options)
            steps.append(model.advance(state, push).position[0].numpy())
            state = model.advance(state, model.acceleration_target(state, given[:, :, step]))
        return largest_gap(np.stack(steps, 1)[own], tracks[own])
    known = Targets(given, torch.ones(given.shape[:-1], dtype=torch.bool), torch.ones(given.shape[:2], dtype=torch.bool))
    steps = []
    for step in range(STEPS):
        view, _ = ego_anchor_view(world.obs, known, step)
        move = world.policy(view).displacement if name == "policy" else world.choosers[name].decide(view)[0]
        steps.append(advance(view, move).history[0, :, -1].numpy())
    return largest_gap(np.stack(steps, 1)[own], tracks[own])


# Messen ------------------------------------------------------------------------------------------------------------

def measure(world, tracks: np.ndarray, wall_limit: float = table.WALL_LIMIT_M) -> dict[str, np.ndarray]:
    """Kennzahlen je Person der Kohorte; Kontakt und Wand mit den Funktionen der Endtabelle."""
    runner, rows = world.runner, world.rows
    anchor, future, right = world.past[rows, -1], tracks[rows], world.right[rows]
    nearest = closest_approach(np.concatenate([anchor[:, None], future], 1))
    start = np.linalg.norm(anchor[:, None] - anchor[None], axis=-1)
    opposite = right[:, None] != right[None]
    box = table.shorten(wall_boxes([world.recording], runner.bands), wall_limit)
    wall = wall_crossing(torch.as_tensor(future - anchor[:, None], dtype=torch.float32)[None, None],
                         torch.as_tensor(anchor, dtype=torch.float32)[None], torch.ones(1, len(rows), dtype=torch.bool), box)
    apart = np.linalg.norm(future - world.truth, axis=-1)
    return {"abstand": apart.mean(-1), "ende": apart[:, -1],
            "gegenstrom": person_hits(nearest, start, runner.contact_m, opposite),
            "eigener": person_hits(nearest, start, runner.contact_m, ~opposite),
            "wand": wall[0, 0].numpy().astype(bool)}


def compare_stored(world, name: str, tracks: np.ndarray) -> dict[str, float]:
    """Eigenlauf gegen die gespeicherten val-Werte der Endtabelle (Kohorte; Wand dort bis 4,25 m) und gegen früher
    gespeicherte Bahnen, wo es sie gibt. MoFlow mit k = 1 steht nicht in der Endtabelle, dort zählen die Bahnen vom 17.11."""
    if name == "moflow":
        stored = np.load(ROOT / f"outputs/abschluss_20261115/kreis/teile/student/haupt/szene_{world.scene:04d}.npz")
        if not np.array_equal(stored["r_person"], world.ids[world.rows]):
            raise ValueError("Kohorte weicht vom Closed-Loop-Lauf ab")
        return {"abstand_m": largest_gap(stored["kreis1|bahnen"][0], tracks[world.rows]), "kontakt": 0, "wand": 0}
    group, key = STORED[name]
    stored = np.load(ENDTABELLE / group / f"szene_{world.scene:04d}.npz")
    if not np.array_equal(stored["r_person"], world.ids[world.rows]):
        raise ValueError("Kohorte weicht von der Endtabelle ab")
    found = measure(world, tracks, wall_limit=float("inf"))
    result = {"abstand_m": float(np.abs(found["abstand"] - stored[f"{key}|ade_m"][0]).max()),
              "kontakt": int(((found["gegenstrom"] | found["eigener"]) != (stored[f"{key}|kontakt"][0] > 0.5)).sum()),
              "wand": int((found["wand"] != (stored[f"{key}|wand"][0] > 0.5)).sum())}
    if name in OTHER_STORES and world.scene == SCENE:
        file, field = OTHER_STORES[name]
        other = np.load(ROOT / file, allow_pickle=True)
        if not np.array_equal(other["ids"], world.ids):
            raise ValueError(f"{file}: andere Personen")
        result["bahnen_m"] = largest_gap(other[field], tracks)
    return result


# Tabelle -----------------------------------------------------------------------------------------------------------

def number(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def deviation(metres: float) -> str:
    return "bitgleich" if metres == 0 else f"größte Abweichung {number(1000 * metres, 4)} mm"


def extra_lines(world, runs: dict, unsafe: dict, a: str, b: str) -> list[str]:
    """Unter der Tabelle: engster Abstand der hervorgehobenen Gegenpaare und, bei Ego-MoFlow, wie oft die Vorausschau leer ausgeht."""
    order = ((f"{LABEL[a]} gegen sich", (a, a)), (f"{LABEL[b]} gegen sich", (b, b)), ("gemischt (a)", (a, b)), ("gemischt (b)", (b, a)))
    lines = ["Engster Abstand der hervorgehobenen Paare:", ""]
    for first, second in PAIRS:
        both = [int(np.flatnonzero(world.ids == person)[0]) for person in (first, second)]
        near = lambda tracks: number(closest_approach(np.concatenate([world.past[both, -1:], tracks[both]], 1))[0, 1])  # noqa: E731
        lines.append(f"- {first} und {second}: echt {near(world.future)} m, " + ", ".join(f"{title} {near(runs[key])} m" for title, key in order))
    if "ego" in (a, b):
        rows, right = world.rows, world.right[world.rows]
        other = b if a == "ego" else a
        share = lambda key, side: f"{100 * unsafe[key][:, rows[side]].mean():.0f} %"  # noqa: E731
        me = int(np.flatnonzero(world.ids == SHOWN[0])[0])
        lines += ["", "Schritte, in denen Ego-MoFlow keinen sicheren Kandidaten fand (alle 15 kämen jemandem in den nächsten 2 s zu nahe):", "",
                  f"- nach rechts: Eigenlauf {share(('ego', 'ego'), right)}, gegen {LABEL[other]} {share(('ego', other), right)}",
                  f"- nach links: Eigenlauf {share(('ego', 'ego'), ~right)}, gegen {LABEL[other]} {share((other, 'ego'), ~right)}",
                  f"- Person {SHOWN[0]} (nach rechts): Eigenlauf {unsafe['ego', 'ego'][:, me].sum()} von 12, gegen {LABEL[other]} "
                  f"{unsafe['ego', other][:, me].sum()} von 12"]
    return lines


def pair_table(world, runs: dict, a: str, b: str) -> list[str]:
    """Zeilen der Tabelle einer Paarung: je Lauf zwei Ströme, unten die echten Bahnen zum Vergleich."""
    rows, right = world.rows, world.right[world.rows]
    lines = ["| Lauf | Strom | bewegt von | ADE_L bzw. ADE_R ¹ | Kontakt mit Gegenstrom | Kontakt im eigenen Strom | Wand | Δ_Gegner ² |",
             "|---|---|---|---|---|---|---|---|"]
    for title, first, second in ((f"{LABEL[a]} gegen sich", a, a), (f"{LABEL[b]} gegen sich", b, b),
                                 ("gemischt (a)", a, b), ("gemischt (b)", b, a)):
        values = measure(world, runs[first, second])
        for side, name, stream in ((right, first, "L → R"), (~right, second, "R → L")):
            change = "–"
            if first != second:
                shift = np.linalg.norm(runs[first, second][rows] - runs[name, name][rows], axis=-1).mean(-1)[side]
                change = f"{number(shift.mean())} m (größter Wert {number(shift.max())} m)"
            count = {key: f"{int(values[key][side].sum())} von {int(side.sum())}" for key in ("gegenstrom", "eigener", "wand")}
            lines.append(f"| {title if stream == 'L → R' else ''} | {stream} | {LABEL[name]} | {number(values['abstand'][side].mean())} m | "
                         f"{count['gegenstrom']} | {count['eigener']} | {count['wand']} | {change} |")
    real = np.full((len(world.ids), STEPS, 2), np.nan)
    real[rows] = world.truth
    values = measure(world, real)
    for side, stream in ((right, "L → R"), (~right, "R → L")):
        count = {key: f"{int(values[key][side].sum())} von {int(side.sum())}" for key in ("gegenstrom", "eigener", "wand")}
        lines.append(f"| {'echte Bahnen' if stream == 'L → R' else ''} | {stream} | – | – | {count['gegenstrom']} | {count['eigener']} | {count['wand']} | – |")
    return lines


def main() -> None:
    began = time.perf_counter()
    world = load_scene(load_models(), SCENE)
    right = torch.as_tensor(world.right)
    rows = world.rows
    if [bool(world.right[world.ids == person][0]) for person in SHOWN] != [True, True, False, False]:
        raise ValueError("Die hervorgehobenen Personen stehen nicht im erwarteten Strom")
    print(f"geladen in {time.perf_counter() - began:.0f} s: {len(world.ids)} Personen, nach rechts {world.right.sum()}, "
          f"nach links {(~world.right).sum()}; Kohorte {world.right[rows].sum()} und {(~world.right[rows]).sum()}", flush=True)

    runs, seconds, unsafe, checks = {}, {}, {}, []
    tolerance = thinning_run.CHECK_TOLERANCE_M  # 0,1 mm wie in der Ausdünnung

    def run(first: str, second: str) -> None:
        start, world.chooser.log = time.perf_counter(), []
        runs[first, second] = play(world.new[first](), world.new[second](), right)
        seconds[first, second] = time.perf_counter() - start
        if world.chooser.log:  # je Schritt ein Eintrag, im Eigenlauf zwei gleiche
            entries = world.chooser.log[::(first, second).count("ego")]
            unsafe[first, second] = torch.stack([entry["kein_sicherer"][0] for entry in entries]).numpy().astype(bool)

    def check(text: str, passed: bool) -> None:
        print(("ok      " if passed else "FEHLER  ") + text, flush=True)
        checks.append(text)
        if not passed:
            raise SystemExit("Gegenprobe nicht bestanden, nichts geschrieben")

    for name in ("policy", "ego", "gru"):
        run(name, name)
        gap = largest_gap(runs[name, name], normal_rollout(world, name))
        check(f"{LABEL[name]} gegen sich und normaler Rollout: {deviation(gap)}",
              gap == 0 if name != "gru" else gap < tolerance)
        found = compare_stored(world, name, runs[name, name])
        other = f"; früher gespeicherte Bahnen aller 78 Personen: {deviation(found['bahnen_m'])}" if "bahnen_m" in found else ""
        check(f"{LABEL[name]}, Eigenlauf und val-Werte der Endtabelle: ADE je Person höchstens {number(1000 * found['abstand_m'], 4)} mm "
              f"anders, Kontakt und Wand bei {found['kontakt'] + found['wand']} Personen anders{other}",
              max(found["abstand_m"], found.get("bahnen_m", 0.0)) < tolerance and found["kontakt"] == found["wand"] == 0)
    for a, b in PAIRINGS:
        for first, second in ((a, b), (b, a)):
            run(first, second)
            gaps = [replay(world, first, runs[first, second], world.right), replay(world, second, runs[first, second], ~world.right)]
            check(f"nach rechts {LABEL[first]}, nach links {LABEL[second]}, Schritt für Schritt nachgerechnet: {deviation(max(gaps))}",
                  max(gaps) < tolerance)

    box = table.shorten(wall_boxes([world.recording], world.runner.bands), table.WALL_LIMIT_M)[0].tolist()
    meta = {"szene": SCENE, "split": "val", "aufnahme": world.recording, "kontakt_m": world.runner.contact_m,
            "wand": box, "checkpoints": world.checkpoints, "gezeigt": SHOWN, "paarungen": PAIRINGS, "gegenproben": checks,
            "sekunden": {"|".join(key): value for key, value in seconds.items()}}
    np.savez_compressed(HERE / f"bahnen_{SCENE}.npz", ids=world.ids, rechts=world.right, kohorte=rows, vergangenheit=world.past,
                        gueltig=world.valid, echt=world.future, meta=np.array(json.dumps(meta, ensure_ascii=False)),
                        **{"|".join(key): value for key, value in runs.items()},
                        **{"ohne_sicheren_kandidaten|" + "|".join(key): value for key, value in unsafe.items()})

    text = ["# Modelle gegeneinander: Ergebnis für eine val-Szene", "",
            f"val-Szene {SCENE}, 78 Personen bewegt, gezählt die Kohorte der Endtabelle (29 nach rechts, 26 nach links). Auswahl, Regeln und "
            "Maße stehen in [FESTLEGUNG.md](FESTLEGUNG.md). Erzeugt von `kopplung.py`.", "",
            "**Eine Szene ist ein Beispiel, kein Vergleich.** Welches Modell besser ist, sagt sie nicht. Mittelwerte über 25 Szenen stehen in "
            "[KURZTEST.md](KURZTEST.md).", ""]
    for index, (a, b) in enumerate(PAIRINGS, 1):
        text += [f"## Paarung {index}: {LABEL[a]} und {LABEL[b]}", "", f"![Paarung {index}](bild_{a}_{b}.png)", "", *pair_table(world, runs, a, b), "",
                 *extra_lines(world, runs, unsafe, a, b), ""]
    text += ["## Erklärung", "", "¹ Abstand zur Originalbahn, Mittel über 12 Schritte (**im gemischten Lauf kein Gütemaß**). L: links → rechts, R: rechts → links.",
             "", "² Mittlerer Abstand derselben Person zwischen gemischtem Lauf und Eigenlauf ihres Modells.", "",
             f"Kontakt: Abstand unter {number(world.runner.contact_m, 4)} m. Wand: ein Punkt hinter der Wandlinie bei |x| ≤ 4,00 m.", "",
             "## Gegenproben (alle bestanden)", "", *[f"- {line}" for line in checks], "", STUDENT, ""]
    (HERE / "ERGEBNIS.md").write_text("\n".join(text), encoding="utf-8")
    print(f"fertig nach {time.perf_counter() - began:.0f} s; Rechenzeit je Lauf:",
          {" gegen ".join(key): round(value, 2) for key, value in seconds.items()})


if __name__ == "__main__":
    main()
