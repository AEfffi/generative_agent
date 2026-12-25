"""Lokale Weboberfläche des Weltbaukastens (nur 127.0.0.1, nur Standardbibliothek).

``WorldbuilderApp`` enthält die ganze Logik als Methoden mit Dict-Ein- und -Ausgabe (testbar
ohne HTTP); ``Handler`` verteilt nur Anfragen. Schnittstelle:

``GET  /api/config``   Datensatz-Kontext, Vorlagen, geladene Modelle, Standardwerte
``POST /api/preset``   {name, values} -> Szene aus einer Vorlage
``POST /api/check``    {scene} -> geprüfte Szene, Warnungen, automatischer Schirmabstand
``POST /api/predict``  {scene, models, seed, repetitions, noise_sigma, null_measurement,
                       threshold, display_repetitions} -> Vorhersagen und Auswertung je Modell,
                       dazu Befunde (Fehlerbilder) und echte Begegnungen mit ähnlichem Versatz zum Vergleich
``POST /api/interference``  {models, seed, repetitions, noise_sigma, [gap_width, gap_separation, ...]}
                       -> Doppelspalt-Test an der Wand mit Lücken (``interference``)
``POST /api/decision``  {models, seed, repetitions, noise_sigma, threshold}
                       -> Entscheidungskurve: Seitenwahl über den Versatz b (``decision``)
"""
from __future__ import annotations

import argparse
import json
import math
import mimetypes
import threading
import time
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import numpy as np

from .decision import run_decision
from .findings import assess, encounter_findings
from .interference import run_interference
from .metrics import (
    COORDINATION_LABELS,
    FIXED_THRESHOLDS_M,
    default_screen_distance,
    evaluate,
    outcome,
    repetition_spread,
    score_label,
    summarize,
)
from .scene import PRESETS, Scene, scene_from_dict, scene_to_dict, scene_warnings

STATIC = Path(__file__).resolve().with_name("static")
DEFAULT_SEED = 42
DEFAULT_REPETITIONS = 20  # von Hand gesetzt: hält eine Anfrage mit allen Modellen bei wenigen Sekunden
MAX_REPETITIONS = 500  # von Hand gesetzt: Obergrenze, damit eine Anfrage unter etwa einer Minute bleibt
DEFAULT_DISPLAY_REPETITIONS = 5  # von Hand gesetzt: so viele Wiederholungen werden als Linien gezeichnet
MAX_DISPLAY_REPETITIONS = 20
MIN_INTERFERENCE_REPETITIONS = 5  # von Hand gesetzt: darunter hat der Permutationstest zu wenige Einheiten
DEFAULT_INTERFERENCE_REPETITIONS = 30  # von Hand gesetzt: drei Szenen mit allen gewählten Modellen, etwa eine Minute
MAX_INTERFERENCE_REPETITIONS = 100  # von Hand gesetzt: darüber dauert eine Anfrage mehrere Minuten
INTERFERENCE_OVERRIDES = ("v", "t_star", "gap_width", "gap_separation", "spacing")
MIN_DECISION_REPETITIONS = 3  # von Hand gesetzt: je Versatz mindestens 3 × K Zukünfte
DEFAULT_DECISION_REPETITIONS = 10  # von Hand gesetzt: 13 Versätze × Wiederholungen × Modelle, etwa eine Minute
MAX_DECISION_REPETITIONS = 50  # von Hand gesetzt: darüber dauert eine Anfrage mehrere Minuten
MAX_NOISE_M = 0.5  # von Hand gesetzt: darüber ist die Eingabe keine gestörte Gerade mehr
MAX_BODY_BYTES = 1_000_000


def _numbers(values: Any, digits: int = 3) -> Any:
    """Gerundete verschachtelte Liste; nicht endliche Werte werden zu ``None`` (gültiges JSON)."""
    array = np.round(np.asarray(values, dtype=np.float64), digits)
    if np.isfinite(array).all():
        return array.tolist()
    return np.where(np.isfinite(array), array, None).tolist()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _integer(body: dict[str, Any], name: str, default: int, low: int, high: int, label: str) -> int:
    value = body.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
        raise ValueError(f"{label} muss eine ganze Zahl sein")
    if not low <= int(value) <= high:
        raise ValueError(f"{label} muss zwischen {low} und {high} liegen")
    return int(value)


def _number(body: dict[str, Any], name: str, default: float, low: float, high: float, label: str) -> float:
    value = body.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} muss eine Zahl sein")
    if not low <= float(value) <= high:
        raise ValueError(f"{label} muss zwischen {low} und {high} liegen")
    return float(value)


class WorldbuilderApp:
    """Logik hinter der Oberfläche. ``suite`` braucht ``context``, ``models``, ``describe()`` und ``run()``.

    Hat sie auch ``reference`` (echte Begegnungen, ``reference.EncounterReference``), kommt zu jeder
    Vorhersage die Vergleichszeile.
    """

    def __init__(self, suite: Any, *, presets=None):
        self.suite = suite
        self.presets = PRESETS if presets is None else presets
        self.context = suite.context
        self.reference = getattr(suite, "reference", None)
        self.baseline = getattr(suite, "baseline", None)
        self.horizon_s = self.context.future_frames * self.context.dt
        self.lock = threading.Lock()

    def config(self) -> dict[str, Any]:
        context = self.context
        return _json_safe({
            "context": context.to_dict(),
            "horizon_s": self.horizon_s,
            "presets": [preset.spec(context) for preset in self.presets.values()],
            "models": self.suite.describe(),
            "coordination_labels": list(COORDINATION_LABELS),
            "baseline": None if self.baseline is None else self.baseline.to_dict(),
            # Standard-Rauschen wie in den Trainingsdaten: Ohne Rauschen liefern deterministische
            # Modelle und MoFlow (Seed ändert die Zukünfte kaum) fast gleiche Wiederholungen.
            "defaults": {"seed": DEFAULT_SEED, "repetitions": DEFAULT_REPETITIONS,
                         "noise_sigma": round(context.track_noise_sigma, 3),
                         "noise_sigma_data": round(context.track_noise_sigma, 3),
                         "threshold": round(context.nn_p1, 2), "display_repetitions": DEFAULT_DISPLAY_REPETITIONS},
            "limits": {"repetitions": MAX_REPETITIONS, "display_repetitions": MAX_DISPLAY_REPETITIONS,
                       "noise_sigma": MAX_NOISE_M,
                       "interference_repetitions": [MIN_INTERFERENCE_REPETITIONS, DEFAULT_INTERFERENCE_REPETITIONS,
                                                    MAX_INTERFERENCE_REPETITIONS],
                       "decision_repetitions": [MIN_DECISION_REPETITIONS, DEFAULT_DECISION_REPETITIONS,
                                                MAX_DECISION_REPETITIONS]},
        })

    def _describe(self, scene: Scene) -> dict[str, Any]:
        return _json_safe({"scene": scene_to_dict(scene), "warnings": scene_warnings(scene, self.context),
                           "screen_distance": default_screen_distance(scene, self.horizon_s)})

    def preset(self, body: dict[str, Any]) -> dict[str, Any]:
        name = body.get("name")
        if name not in self.presets:
            raise ValueError(f"Unbekannte Vorlage: {name!r}")
        values = body.get("values") or {}
        if not isinstance(values, dict):
            raise ValueError("'values' muss ein Objekt sein")
        return self._describe(self.presets[name].make(self.context, values))

    def check(self, body: dict[str, Any]) -> dict[str, Any]:
        return self._describe(scene_from_dict(body.get("scene") or {}))

    def _model_keys(self, body: dict[str, Any]) -> list[str]:
        keys = body.get("models")
        if not isinstance(keys, list) or not keys or not all(isinstance(key, str) for key in keys):
            raise ValueError("Mindestens ein Modell auswählen")
        if len(set(keys)) != len(keys) or any(key not in self.suite.models for key in keys):
            raise ValueError(f"Unbekannte oder doppelte Modelle: {keys}")
        return keys

    def predict(self, body: dict[str, Any]) -> dict[str, Any]:
        context = self.context
        scene = scene_from_dict(body.get("scene") or {})
        keys = self._model_keys(body)
        seed = _integer(body, "seed", DEFAULT_SEED, 0, 2**31 - 1 - MAX_REPETITIONS, "Seed")
        repetitions = _integer(body, "repetitions", DEFAULT_REPETITIONS, 1, MAX_REPETITIONS, "Wiederholungen")
        noise = _number(body, "noise_sigma", 0.0, 0.0, MAX_NOISE_M, "Eingangsrauschen")
        threshold = round(_number(body, "threshold", context.nn_p1, 0.05, 2.0, "Kollisionsschwelle"), 2)
        display = min(repetitions, _integer(body, "display_repetitions", DEFAULT_DISPLAY_REPETITIONS, 1,
                                            MAX_DISPLAY_REPETITIONS, "Angezeigte Wiederholungen"))
        null = bool(body.get("null_measurement", False)) and len(scene.persons) > 1
        thresholds = sorted({threshold, round(context.nn_p1, 2), round(context.nn_p5, 2), *FIXED_THRESHOLDS_M})
        screen = default_screen_distance(scene, self.horizon_s)
        with self.lock:
            scored = getattr(self.suite, "run_scored", None)  # Auswahlgewichte der Zukünfte, wenn die Suite sie kennt
            if scored is None:
                futures, anchors, seconds = self.suite.run(scene, keys, seed=seed, repetitions=repetitions,
                                                           noise_sigma=noise)
                weights = {}
            else:
                futures, anchors, seconds, weights = scored(scene, keys, seed=seed, repetitions=repetitions,
                                                            noise_sigma=noise)
            alone = None
            if null:
                alone = self.suite.run(scene, keys, seed=seed, repetitions=repetitions, noise_sigma=noise,
                                       keep=[scene.target])
        solo = Scene(persons=(scene.persons[scene.target],), target=0, partner=None, screen_distance=screen,
                     name=f"{scene.name} (nur Zielperson)")
        reference = None if self.reference is None else self.reference.compare(scene, threshold, self.horizon_s)
        results = []
        for key in keys:
            result = self._evaluate(key, scene, futures[key], anchors, screen, thresholds, threshold, display)
            if weights.get(key) is not None:
                result["summary"]["bewertung"] = score_label(weights[key])
            result["befunde"] = [*encounter_findings(result["summary"], reference), *result["befunde"]]
            result["seconds"] = seconds[key]
            if alone is not None:
                null_result = self._evaluate(key, solo, alone[0][key], alone[1], screen, thresholds, threshold,
                                             display)
                result["null"] = {name: null_result[name] for name in ("summary", "per_future", "display")}
                result["seconds"] += alone[2][key]
            results.append(result)
        return _json_safe({
            "scene": scene_to_dict(scene), "warnings": scene_warnings(scene, context), "screen_distance": screen,
            "settings": {"models": keys, "seed": seed, "repetitions": repetitions, "noise_sigma": noise,
                         "null_measurement": null, "display_repetitions": display, "threshold": threshold,
                         "thresholds": thresholds, "dt": context.dt, "horizon_s": self.horizon_s},
            "threshold_key": f"{threshold:.2f}",
            "results": results,
            "reference": reference,
        })

    def interference(self, body: dict[str, Any]) -> dict[str, Any]:
        """Doppelspalt-Test: die Wand mit beiden Lücken, nur links und nur rechts, ausgewertet je Modell."""
        keys = self._model_keys(body)
        repetitions = _integer(body, "repetitions", DEFAULT_INTERFERENCE_REPETITIONS, MIN_INTERFERENCE_REPETITIONS,
                               MAX_INTERFERENCE_REPETITIONS, "Wiederholungen")
        seed = _integer(body, "seed", DEFAULT_SEED, 0, 2**31 - 1 - MAX_INTERFERENCE_REPETITIONS, "Seed")
        noise = _number(body, "noise_sigma", round(self.context.track_noise_sigma, 3), 0.0, MAX_NOISE_M,
                        "Eingangsrauschen")
        overrides = {name: body[name] for name in INTERFERENCE_OVERRIDES if name in body}
        return _json_safe(run_interference(self.suite, keys, repetitions=repetitions, seed=seed, noise_sigma=noise,
                                           overrides=overrides, lock=self.lock))

    def decision(self, body: dict[str, Any]) -> dict[str, Any]:
        """Entscheidungskurve: die Frontalbegegnung für viele Versätze b, Seitenwahl je Modell und echt."""
        keys = self._model_keys(body)
        repetitions = _integer(body, "repetitions", DEFAULT_DECISION_REPETITIONS, MIN_DECISION_REPETITIONS,
                               MAX_DECISION_REPETITIONS, "Wiederholungen")
        seed = _integer(body, "seed", DEFAULT_SEED, 0, 2**31 - 1 - MAX_DECISION_REPETITIONS, "Seed")
        noise = _number(body, "noise_sigma", round(self.context.track_noise_sigma, 3), 0.0, MAX_NOISE_M,
                        "Eingangsrauschen")
        threshold = round(_number(body, "threshold", self.context.nn_p1, 0.05, 2.0, "Kollisionsschwelle"), 2)
        return _json_safe(run_decision(self.suite, self.reference, keys, repetitions=repetitions, seed=seed,
                                       noise_sigma=noise, threshold=threshold, lock=self.lock))

    def _evaluate(self, key: str, scene: Scene, futures: np.ndarray, anchors: np.ndarray, screen: float | None,
                  thresholds: list[float], threshold: float, display: int) -> dict[str, Any]:
        repetitions, samples = futures.shape[:2]
        flat = futures.reshape(repetitions * samples, *futures.shape[2:])
        evaluation = evaluate(flat, np.repeat(anchors, samples, axis=0), scene, self.context.dt, screen)
        summary = summarize(evaluation, repetitions, samples, thresholds, threshold)
        summary["streuung"] = repetition_spread(futures[:, :, scene.target, -1])
        # Die Modelle sagen auch für stehende Personen eine Zukunft vorher; laufen sie los, ist
        # die Wand oder das Hindernis für das Modell kein festes Hindernis.
        standing = [index for index, person in enumerate(scene.persons) if person.standing and index != scene.target]
        if standing:
            shift = np.linalg.norm(futures[:, :, standing, -1] - anchors[:, None, standing], axis=-1)
            summary["stehende_bewegung"] = {"median": float(np.median(shift)), "q90": float(np.quantile(shift, 0.9))}
        per_future = {name: _numbers(evaluation[name]) for name in ("side", "d_min", "screen_lateral", "end_lateral")
                      if name in evaluation}
        result = outcome(evaluation, threshold)
        if result is not None:
            per_future["outcome"] = result.astype(int).tolist()
        per_future["end"] = _numbers(flat[:, scene.target, -1])
        if "coordination" in evaluation:
            per_future["coordination"] = evaluation["coordination"].astype(int).tolist()
        model = self.suite.models[key]
        befunde = [] if self.baseline is None else assess(flat, np.repeat(anchors, samples, axis=0), scene,
                                                          self.baseline, self.context.dt)
        return {"key": key, "label": model.label, "samples": samples, "summary": summary, "per_future": per_future,
                "befunde": befunde,
                "display": {"futures": _numbers(futures[:display]), "anchors": _numbers(anchors[:display])}}


class MapCatalog:
    """Jede Anfrage wählt ihren eigenen Datensatz, auch bei mehreren offenen Browserfenstern."""

    def __init__(self, app: WorldbuilderApp, crossing_loader: Callable | None = None):
        self.default = app
        self.crossing_loader = crossing_loader
        self.crossing = None
        self.load_lock = threading.Lock()

    def resolve(self, map_id):
        if map_id == "corridor":
            return self.default
        if map_id != "crossing90" or self.crossing_loader is None:
            raise ValueError(f"Unbekannte Karte: {map_id!r}")
        with self.load_lock:
            if self.crossing is None:
                from .crossing_map import CROSSING_PRESETS

                # Manche Modelle setzen den globalen Seed beim Laden oder Sampeln.
                with self.default.lock:
                    app = WorldbuilderApp(self.crossing_loader(), presets=CROSSING_PRESETS)
                    app.lock = self.default.lock
                    self.crossing = app
            return self.crossing

    def config(self, map_id):
        app = self.resolve(map_id)
        maps = [{"id": "corridor", "label": self.default.context.label}]
        if self.crossing_loader is not None:
            maps.append({"id": "crossing90", "label": "90°-Kreuzung (Jülich)"})
        geometry = None
        if map_id == "crossing90":
            from .crossing_map import crossing_geometry

            geometry = crossing_geometry()
        return {**app.config(), "map_id": map_id, "maps": maps, "geometry": geometry,
                "default_preset": "crossing90" if map_id == "crossing90" else "frontal"}


class Handler(BaseHTTPRequestHandler):
    catalog: MapCatalog
    allowed_hosts: frozenset[str] = frozenset()
    server_version = "Weltbaukasten/1"

    def _host_ok(self) -> bool:
        # Schutz gegen DNS-Rebinding: nur Anfragen an die eigene lokale Adresse beantworten.
        return self.headers.get("Host", "") in self.allowed_hosts

    def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json({"error": message}, status)

    def do_GET(self) -> None:  # noqa: N802  Name von BaseHTTPRequestHandler vorgegeben
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "Unerwarteter Host")
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/api/config":
            selected = parse_qs(parsed.query, keep_blank_values=True).get("map", ["corridor"])
            if len(selected) != 1:
                return self._error(HTTPStatus.BAD_REQUEST, "Genau eine Karte auswählen")
            try:
                return self._json(self.catalog.config(selected[0]))
            except ValueError as error:
                return self._error(HTTPStatus.BAD_REQUEST, str(error))
            except Exception as error:
                traceback.print_exc()
                return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"Karte konnte nicht geladen werden: {error}")
        name = "index.html" if path in ("/", "/index.html") else path.removeprefix("/static/")
        if path not in ("/", "/index.html") and not path.startswith("/static/"):
            return self._error(HTTPStatus.NOT_FOUND, "Nicht gefunden")
        target = (STATIC / name).resolve()
        if target.parent != STATIC or not target.is_file():
            return self._error(HTTPStatus.NOT_FOUND, "Nicht gefunden")
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type.endswith("javascript"):
            content_type += "; charset=utf-8"
        self._send(HTTPStatus.OK, target.read_bytes(), content_type)

    def do_HEAD(self) -> None:  # noqa: N802  Erreichbarkeitsprüfung, gleiche Antwort wie GET ohne Inhalt
        self.do_GET()

    def do_POST(self) -> None:  # noqa: N802
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "Unerwarteter Host")
        routes = {"/api/preset": "preset", "/api/check": "check", "/api/predict": "predict",
                  "/api/interference": "interference", "/api/decision": "decision"}
        route = routes.get(urlparse(self.path).path)
        if route is None:
            return self._error(HTTPStatus.NOT_FOUND, "Nicht gefunden")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self._error(HTTPStatus.BAD_REQUEST, "Ungültige Länge")
        if not 0 <= length <= MAX_BODY_BYTES:
            return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Anfrage zu groß")
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self._error(HTTPStatus.BAD_REQUEST, "Kein gültiges JSON")
        if not isinstance(body, dict):
            return self._error(HTTPStatus.BAD_REQUEST, "Erwartet ein JSON-Objekt")
        try:
            map_id = body.get("map_id", "corridor")
            app = self.catalog.resolve(map_id)
            result = getattr(app, route)(body)
            return self._json({**result, "map_id": map_id})
        except (ValueError, KeyError, TypeError) as error:
            return self._error(HTTPStatus.BAD_REQUEST, str(error))
        except Exception as error:  # noqa: BLE001  Fehler im Modell sollen den Server nicht beenden
            traceback.print_exc()
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(error).__name__}: {error}")

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if not (len(args) > 1 and str(args[1]) == "200"):
            super().log_message(format, *args)


def make_server(app: WorldbuilderApp, port: int, *, crossing_loader: Callable | None = None) -> ThreadingHTTPServer:
    """Server nur auf 127.0.0.1; ``port=0`` wählt einen freien Port (für Tests)."""
    handler = type("BoundHandler", (Handler,), {"catalog": MapCatalog(app, crossing_loader)})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    bound = server.server_address[1]
    handler.allowed_hosts = frozenset({f"127.0.0.1:{bound}", f"localhost:{bound}"})
    return server


def preload_crossing(catalog: MapCatalog) -> threading.Thread | None:
    """Kreuzungsmodelle im Hintergrund laden. Beim ersten Aufruf der Karte dauert das sonst ~40 s ohne
    Rückmeldung; bricht der Browser in der Zeit ab, erscheint „Karte konnte nicht geladen werden“."""
    if catalog.crossing_loader is None:
        return None

    def load():
        started = time.perf_counter()
        print("Kreuzungs-Karte wird im Hintergrund geladen …", flush=True)
        try:
            catalog.resolve("crossing90")
        except Exception as error:  # noqa: BLE001 - Fehler zeigt die Karte beim Aufruf erneut
            print(f"Kreuzungs-Karte konnte nicht vorgeladen werden: {error}", flush=True)
            return
        print(f"Kreuzungs-Karte bereit ({time.perf_counter() - started:.0f} s)", flush=True)

    thread = threading.Thread(target=load, name="kreuzung-vorladen", daemon=True)
    thread.start()
    return thread


def serve(app: WorldbuilderApp, port: int, *, open_browser: bool = False, crossing_loader=None) -> None:
    server = make_server(app, port, crossing_loader=crossing_loader)
    url = f"http://127.0.0.1:{port}/"
    print(f"Weltbaukasten läuft: {url}  (Beenden mit Strg+C)", flush=True)
    preload_crossing(server.RequestHandlerClass.catalog)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def parse_extra_teachers(values: list[str], option: str = "--moflow-teacher-extra") -> dict[str, str]:
    """``["V1=pfad", …]`` -> ``{"V1": "pfad", …}``; Namen eindeutig (ohne Groß/klein), Pfad nicht leer."""
    from .agent_model import agent_key
    from .suite import extra_teacher_key

    key_of = agent_key if option == "--agent-extra" else extra_teacher_key
    extras: dict[str, str] = {}
    for value in values:
        name, separator, path = value.partition("=")
        name, path = name.strip(), path.strip()
        if not separator or not path:
            raise ValueError(f"{option} erwartet NAME=PFAD, bekommen: {value!r}")
        key = key_of(name)
        if any(key_of(other) == key for other in extras):
            raise ValueError(f"{option}: Name doppelt: {name}")
        extras[name] = path
    return extras


def parse_guidance(values: list[str]) -> list[tuple[str | None, str]]:
    """``["ende", "V3=ende"]`` -> ``[(None, "ende"), ("V3", "ende")]``; ``None`` ist der Haupt-Teacher."""
    from .suite import extra_teacher_key

    modes = ("zwischen", "ende", "alle")  # wie moflow_objectives.guidance.MODES (dort mit Torch-Importen)
    guided: list[tuple[str | None, str]] = []
    for value in values:
        name, separator, mode = value.rpartition("=")
        name, mode = name.strip() or None, mode.strip()
        if separator and name is None:
            raise ValueError(f"--moflow-guidance erwartet [NAME=]ART, bekommen: {value!r}")
        if mode not in modes:
            raise ValueError(f"--moflow-guidance: unbekannte Art {mode!r}; möglich: {', '.join(modes)}")
        if name is not None:
            extra_teacher_key(name)
        if any((other or "").lower() == (name or "").lower() and other_mode == mode for other, other_mode in guided):
            raise ValueError(f"--moflow-guidance doppelt: {value}")
        guided.append((name, mode))
    return guided


def build_parser(prog: str = "python -m model_comparison.worldbuilder", description: str | None = None,
                 server: bool = True) -> argparse.ArgumentParser:
    """Gemeinsame Optionen zum Laden der Modelle (Weltbaukasten und Kommandozeilen-Läufe)."""
    parser = argparse.ArgumentParser(
        prog=prog, description=description or "Weltbaukasten: Begegnungen von Hand bauen und von den trainierten "
                                              "Modellen vorhersagen lassen.")
    parser.add_argument("--moflow-student-checkpoint", help="Pfad oder Glob, genau ein Treffer")
    parser.add_argument("--moflow-teacher-checkpoint", help="Pfad oder Glob, genau ein Treffer")
    parser.add_argument("--moflow-teacher-extra", action="append", default=[], metavar="NAME=PFAD",
                        help="weiterer Teacher zum Vergleich, z. B. V3=outputs/…/checkpoint_best_avg.pt; mehrfach möglich")
    parser.add_argument("--moflow-guidance", action="append", default=[], metavar="[NAME=]ART",
                        help="Teacher zusätzlich mit Kollisions-Guidance beim Sampeln (ART: zwischen, ende, alle);"
                             " ohne NAME der Haupt-Teacher, sonst der weitere Teacher NAME; mehrfach möglich")
    parser.add_argument("--spdiff-checkpoint", help="Pfad oder Glob, genau ein Treffer")
    parser.add_argument("--gru-checkpoint", help="Pfad oder Glob, genau ein Treffer")
    parser.add_argument("--agent-checkpoint", help="Agenten-Policy (agent_based_pedestrians), Pfad oder Glob, "
                                                   "genau ein Treffer, z. B. outputs/agent_based_pedestrians/…/best.pt")
    parser.add_argument("--agent-extra", action="append", default=[], metavar="NAME=PFAD",
                        help="weitere Agenten-Policy zum Vergleich, z. B. rel=outputs/…_rel_seed42/checkpoints/best.pt;"
                             " mehrfach möglich")
    parser.add_argument("--data-dir", default="data/interim/moflow_bi2009")
    parser.add_argument("--subset", default="bi2009")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--num-samples", type=int, default=20, help="SPDiff-Samples je Aufruf (MoFlow: fest)")
    parser.add_argument("--spdiff-sampler", choices=("ddim", "ddpm"))
    parser.add_argument("--spdiff-steps", type=int)
    if server:
        parser.add_argument("--port", type=int, default=8765)
        parser.add_argument("--open", action="store_true", help="Browser automatisch öffnen")
    return parser


def load_suite(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Any:
    """Modelle und Trainingsdaten laden, wie die Optionen aus ``build_parser`` es verlangen."""
    if args.num_threads < 1 or args.num_samples < 1:
        parser.error("Threads und Samples müssen positiv sein")

    import torch

    from model_comparison.run import checkpoint_path
    from simple_social_step.common import resolve_device
    from simple_social_step.data import DataSettings

    from .suite import ModelSuite

    torch.set_num_threads(args.num_threads)
    paths = {name: None if value is None else checkpoint_path(value) for name, value in (
        ("moflow_student", args.moflow_student_checkpoint), ("moflow_teacher", args.moflow_teacher_checkpoint),
        ("spdiff", args.spdiff_checkpoint), ("gru", args.gru_checkpoint), ("agent", args.agent_checkpoint))}
    try:
        extras = parse_extra_teachers(args.moflow_teacher_extra)
        extra_agents = parse_extra_teachers(args.agent_extra, "--agent-extra")
        guided = parse_guidance(args.moflow_guidance)
    except ValueError as error:
        parser.error(str(error))
    extras = {name: checkpoint_path(value) for name, value in extras.items()}
    extra_agents = {name: checkpoint_path(value) for name, value in extra_agents.items()}
    print("Lade Trainingsdaten und Modelle …", flush=True)
    suite = ModelSuite(DataSettings(directory=args.data_dir, subset=args.subset), resolve_device(args.device),
                       num_samples=args.num_samples, spdiff_sampler=args.spdiff_sampler,
                       spdiff_steps=args.spdiff_steps, extra_teachers=extras, guided=guided,
                       extra_agents=extra_agents, **paths)
    for model in suite.describe():
        notes = "; ".join(model["warnings"]) or "ok"
        print(f"  {model['label']}: {model['samples']} Zukunft/Zukünfte je Aufruf – {notes}", flush=True)
    print(f"  Vergleichszeile: {len(suite.reference.offset)} echte Begegnungen ({suite.reference.label})", flush=True)
    return suite


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Der Port muss zwischen 1024 und 65535 liegen")
    suite = load_suite(args, parser)

    def crossing_suite():
        from .crossing_models import CrossingSuite

        return CrossingSuite(suite.device, num_samples=args.num_samples,
                             spdiff_sampler=args.spdiff_sampler, spdiff_steps=args.spdiff_steps)

    serve(WorldbuilderApp(suite), args.port, open_browser=args.open, crossing_loader=crossing_suite)


if __name__ == "__main__":
    main()
