"""Portable, corrected three-model corridor presentation with an explicit audit."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from .corridor_presentation_package import STYLE

ROOT = Path(__file__).resolve().parents[1]
KEYS = ('moflow', 'gru', 'spdiff')
NAMES = {'moflow': 'MoFlow-Student', 'gru': 'Social-GRU', 'spdiff': 'SPDiff'}
SCRIPT = '''document.querySelectorAll('[data-player]').forEach(box=>{const prefix=box.dataset.player,img=box.querySelector('img'),slider=box.querySelector('input'),out=box.querySelector('output'),toggle=box.querySelector('[data-toggle]');let index=0,running=true,timer=null;const draw=()=>{img.src=prefix+'/schritt_'+String(index+1).padStart(2,'0')+'.png';slider.value=index;out.textContent='Schritt '+(index+1)+'/12 · '+(index*.4).toFixed(1)+'–'+((index+1)*.4).toFixed(1)+' s';toggle.textContent=running?'Anhalten':'Abspielen';};const next=()=>{clearTimeout(timer);if(running)timer=setTimeout(()=>{index=(index+1)%12;draw();next();},index===11?2200:1100);};const pause=()=>{running=false;clearTimeout(timer);draw();};const play=()=>{running=true;draw();next();};toggle.onclick=()=>{running?pause():play();};slider.oninput=()=>{index=Number(slider.value);pause();};box.querySelector('[data-prev]').onclick=()=>{index=(index+11)%12;pause();};box.querySelector('[data-next]').onclick=()=>{index=(index+1)%12;pause();};box.playerControl={pause,play};box.tabIndex=0;box.addEventListener('keydown',e=>{if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();index=(index+(e.key==='ArrowRight'?1:11))%12;pause();}else if(e.code==='Space'){e.preventDefault();toggle.click();}});draw();next();});const showModel=key=>{document.querySelectorAll('[data-model-panel]').forEach(p=>{const active=p.dataset.modelPanel===key;p.hidden=!active;p.querySelectorAll('[data-player]').forEach(f=>{active?f.playerControl.play():f.playerControl.pause();});});document.querySelectorAll('[data-model-switch]').forEach(b=>b.setAttribute('aria-selected',String(b.dataset.modelSwitch===key)));};document.querySelectorAll('[data-model-switch]').forEach(b=>b.onclick=()=>showModel(b.dataset.modelSwitch));if(document.querySelector('[data-model-panel]'))showModel('moflow');'''


def player(key, kind):
    base = f'artifacts/{key}/{kind}'
    return f'''<figure data-player="{base}_frames"><img src="{base}.gif" alt="{NAMES[key]}: {kind}"><div class="controls"><button data-toggle>Anhalten</button><button data-prev aria-label="Voriger Schritt">←</button><button data-next aria-label="Nächster Schritt">→</button><input aria-label="Schritt" type="range" min="0" max="11" value="0"><output>Schritt 1/12</output></div><figcaption><a href="{base}.gif">GIF groß öffnen</a> · <a href="{base}.gif" download>GIF speichern</a> · <a href="{base}.png">Standbild</a>. Mit Regler oder Pfeiltasten einzeln durchgehen.</figcaption></figure>'''


def tabs(kind):
    buttons = ''.join(f'<button role="tab" data-model-switch="{key}" aria-selected="{str(key=="moflow").lower()}">{NAMES[key]}</button>' for key in KEYS)
    panels = []
    for key in KEYS:
        note = ('Gelernte Korrektur nach Abzug des festen Geschwindigkeitsfortsatzes.' if key == 'moflow' else
                'Korrektur gegenüber der letzten Bewegung als CV-Referenz; keine behauptete interne Modellzerlegung.')
        if key == 'spdiff': note += ' SPDiff: gespeicherter Zwischenstand bei Update 15.985; feste Zukunft 0, DDIM-50.'
        panels.append(f'<section data-model-panel="{key}" {"hidden" if key!="moflow" else ""}><h2>{NAMES[key]}</h2><p class="muted">{note}</p>{player(key, kind)}</section>')
    return f'<div class="model-tabs" role="tablist" aria-label="Modell auswählen">{buttons}</div>' + ''.join(panels)


def page(title, body):
    css = STYLE + '.model-tabs{display:flex;gap:10px;flex-wrap:wrap;margin:26px 0}.model-tabs button[aria-selected=true]{background:#102e3b;outline:3px solid #86bbc9}[hidden]{display:none!important}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:10px;border-bottom:1px solid #d7dfe5}.audit{border-left:5px solid #be6f20;background:#fff7eb;padding:16px}.good{border-left:5px solid #3b8c77;padding:16px;background:#f0f9f5}'
    return f'''<!doctype html><html lang="de"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{css}</style><main><header><p class="muted">Korridorfall · Szene 420 · Zielperson 166 · korrigierte Ausgabe für 5. November 2026</p><h1>{title}</h1><nav><a href="START_HIER.html">Auswahl</a><a href="01_Gradienten.html">Nur Gradienten</a><a href="02_Kombination.html">Gemeinsame Szenenkarte</a><a href="03_Pruefung_238_249.html">Prüfung 238/249</a></nav></header>{body}<footer>MoFlow, Social-GRU und SPDiff sehen dieselben beobachteten Personen. Innerhalb jedes Modells stimmen Gradientenszene und Kantenversuch mit seiner eigenen nativen Zukunft überein. Verschiedene Modelle haben verschiedene Modellbahnen. Keine menschliche Kausalität oder datensatzweite Rangliste. <a href="LEITFADEN.md">Leitfaden</a> · <a href="package_manifest.json">Herkunft und Prüfungen</a></footer></main><script>{SCRIPT}</script></html>'''


AUDIT_CALLOUT = '''<div class="audit"><b>Korrektur zu ID 238 und 249:</b> Beide waren bereits im beobachteten Kontext. Die alte Kamera und die Auswahl nach späteren Spitzenwerten ließen sie erst später wichtig erscheinen. In MoFlow-Schritt 6 liegen ihre Korrekturanteile nur bei 0,000325 % / 0,000399 %; ihre direkte Kantenwirkung ist 0 cm. Punktflächen sind jetzt linear im Gewicht, kleine Prozente lesbar und beide Kontrollpersonen von Anfang an sichtbar. <a href="03_Pruefung_238_249.html">Vollständige Prüfung →</a></div>'''


def build(output_dir):
    output = Path(output_dir).resolve()
    for key in KEYS:
        for kind in ('gradienten', 'kombiniert'):
            for path in [output/f'artifacts/{key}/{kind}.gif', output/f'artifacts/{key}/{kind}.png',
                         *(output/f'artifacts/{key}/{kind}_frames/schritt_{i:02d}.png' for i in range(1,13))]:
                if not path.is_file(): raise FileNotFoundError(path)
    source = ROOT/'outputs/model_comparison/gradient_fenster_test420_id166'
    edges = ROOT/'outputs/model_comparison/schritt_einfluss_test420_id166'
    data = output/'daten'; data.mkdir(exist_ok=True)
    for path in [source/'gradient_window.npz', source/'gradient_window_meta.json',
                 edges/'step_influence.npz', edges/'step_influence_meta.json', edges/'manifest.json']:
        shutil.copy2(path, data/path.name)
    overview = '''<p>Dies ist die überarbeitete Ausgabe für den bekannten geraden Korridor mit Gegenverkehr. MoFlow, GRU und SPDiff können auf beiden Seiten gewählt werden.</p>''' + AUDIT_CALLOUT + '''<div class="grid"><section class="card"><h2>1 · Nur das Gradientenverfahren</h2><p>Eine Zielperson, ihre Eingabepunkte und die zugehörige Heatmap.</p><a href="01_Gradienten.html">Gradientenseite öffnen →</a><img src="artifacts/moflow/gradienten.png" alt="Gradientenvorschau"></section><section class="card"><h2>2 · Kombination in einer Szenenkarte</h2><p>Gewichtete Punkte und gerichtete Nachbarkanten gemeinsam an derselben Zielperson. Heatmap und Kantenbalken darunter bleiben getrennt.</p><a href="02_Kombination.html">Kombinierte Seite öffnen →</a><img src="artifacts/moflow/kombiniert.png" alt="Gemeinsame Szenenkartenvorschau"></section></div>'''
    gradient_body = '''<p>Wie empfindlich ist der nächste Schritt gegenüber einer kleinen Verschiebung eines früheren x/y-Punktes? Alle anderen Punkte bleiben fest. Alle Hauptansichten verwenden einen normalen Modellrollout; es wird nach einem Schritt nicht neu verankert.</p>''' + AUDIT_CALLOUT + tabs('gradienten') + '''<section class="card"><h2>Gewicht und Einheit</h2><div class="math">J = ∂(Δx, Δy) / ∂(x, y)<br>w = J₁₁² + J₁₂² + J₂₁² + J₂₂²<br>Empfindlichkeit = √(w/2) [cm/cm]<br>Personenanteil = Summe ihrer Gewichte / Summe aller Gewichte</div><p>Die Punktfläche ist jetzt <b>linear im Gewicht</b>, mit einem kleinen Grundmarker für die Lesbarkeit. Die Farbskala bleibt ausdrücklich logarithmisch. Ein heller Punkt kann also einen sehr kleinen Wert haben. Die Personen 238/249 sind als Kontrollfälle immer beschriftet; weitere Namen werden nach ihrem Gewicht im gerade gezeigten Schritt gewählt.</p><p>„Hinten“ bezeichnet die Lage relativ zur aktuellen Modellbewegungsrichtung. Tatsächliche Blickrichtung oder Verdeckung wurden nicht gemessen. Die Grafik behauptet deshalb keine Sichtbarkeit.</p><p>Bei MoFlow wird die feste Trägheit des Decoders abgezogen. Bei GRU/SPDiff wird die letzte Bewegung als Vergleichsreferenz abgezogen; dies ist keine identische interne Modellkomponente.</p></section><div class="note">Eine große infinitesimale Ableitung kann durch eine 1-cm-Verschiebung unbestätigt bleiben. Genau das passiert bei den MoFlow-Spitzen von 238/249 in Schritt 9. Dieser Schritt ist in der Grafik gekennzeichnet.</div>'''
    combination_body = '''<p><b>Eine gemeinsame Karte pro Modell:</b> Die gewichteten früheren Punkte und die gerichteten Nachbarkanten treffen auf dieselbe Zielperson. Die Punktgradienten-Heatmap und die Kantenentfernungsbalken bleiben als zwei getrennte Messungen darunter stehen.</p>''' + tabs('kombiniert') + '''<div class="grid"><section class="card"><h2>Punkte und Heatmap</h2><p>Kleine Verschiebung einer Punktkoordinate; lokale Ableitung in cm/cm. Globale Encoderwege, Szenenmittelwerte und Gedächtnis können beteiligt sein. Logarithmische Farbskala, lineare Punktfläche.</p></section><section class="card"><h2>Kanten und Balken</h2><p>Gezieltes Ausschalten eines direkten Nachrichtenpfades nur im aktuellen Schritt; Änderung der nächsten Bewegung in cm. Gleicher Zustand und gleiche Zufallszahlen, Nenner bleibt fest. Es handelt sich um einen Auswertungsversuch, kein zufälliges Trainingsdropout.</p></section></div><p>Die Kantenpfeile zeigen die nach der bisherigen physikalischen Heuristik plausiblen und relevanten direkten Effekte. Die Balken behalten auch verworfene Rohwerte. Die beiden Kontrollpersonen 238/249 bleiben überprüfbar. Die Größen lassen sich wegen verschiedener Eingriffe und Einheiten nicht addieren.</p>''' + AUDIT_CALLOUT
    audit_body = '''<p>Der Einwand war berechtigt: Die vorherige Darstellung legte eine starke lokale Nachbarschaftswirkung nahe, die die Messwerte in Schritt 6 nicht stützen.</p><section class="card"><h2>Schritt 6: beide hinter der Zielperson</h2><table><tr><th></th><th>ID 238</th><th>ID 249</th></tr><tr><td>Abstand zum Ziel</td><td>5,09 m</td><td>4,38 m</td></tr><tr><td>Winkel zur Bewegungsrichtung</td><td>160,44°</td><td>160,22°</td></tr><tr><td>Anteil Korrekturgradient</td><td>0,000325 %</td><td>0,000399 %</td></tr><tr><td>Direkte Kantenentfernung</td><td>0 cm</td><td>0 cm</td></tr></table></section><section class="card"><h2>Warum erschienen sie erst später?</h2><p>Beide waren am Beobachtungsanker gültige Kontextpersonen. ID 238 hat sechs gültige Vergangenheitspunkte, ID 249 acht. Sie starteten bei x = −6,02 m und −5,17 m außerhalb der alten Kamera [−5,5] m. Außerdem wählte die Beschriftung Personen nach ihrem stärksten Wert irgendwo in den zwölf Schritten. Das war keine Auswahl nach ihrer Bedeutung im aktuellen Bild.</p><p>Die Punktflächen waren ebenfalls logarithmisch: Ein ungefähr 500-mal kleinerer Punktgradient bekam noch etwa ein Drittel der Fläche des wichtigsten Zielpunktes. Die Größenordnung wurde zusätzlich als „0,00 %“ weggerundet. Kamera, Flächenskalierung und Zahlenformat sind korrigiert.</p></section><section class="card"><h2>Weshalb hat das Modell trotzdem einen Gradienten?</h2><p>Der trainierte MoFlow-Student hat keine harte Sichtfeld- oder Verdeckungsregel. Sein 4-m-Radius beschränkt nur die direkte Nachbarkante. Der Encoder und der Plan verwenden globalen Kontext. Auch der Szenenmittelpunkt und ein Mittel über Hidden States koppeln alle gültigen Personen an die weitere Bewegung. Darum ist „direkte Kante aus = 0 cm“ mit einem kleinen Punktgradienten vereinbar.</p><p>Die Trainingsverluste erzwingen keine Nullabhängigkeit von Personen hinter der Zielperson. Ein Modell mit ausdrücklich lokaler Sicht müsste diese globalen Wege konsistent einschränken und anschließend separat trainiert und bewertet werden. Eine Filterung der Grafik wäre kein entsprechender Modellnachweis.</p></section><section class="card"><h2>Spätere Spitze: numerisch und mechanistisch geprüft</h2><p>In Schritt 9 steigen die infinitesimalen Ableitungen. Eine echte ±1-cm-Verschiebung erreicht jedoch nur etwa 1,7 % beziehungsweise 0,8 % der vorhergesagten lokalen Steigung. Das sind keine großen bestätigten 1-cm-Effekte.</p><p>Bei einer Diagnose mit festgehaltenen nativen Positions-/Geschwindigkeitsschnappschüssen und vorübergehend deaktiviertem TTC-Paarbias sinken die Spitzen um 99,46 % / 99,29 %. Das weist auf den steilen Kollisionszeit-Merkmalspfad hin: Fast gleiche Geschwindigkeiten lassen dessen Nenner sehr klein werden. Diese Diagnose verändert vorübergehend Gleichungen; sie ist kein neu trainiertes oder nachweislich besseres Modell. Die ursprünglichen Gewichte wurden wiederhergestellt.</p><div class="good">Keine spätere Person aus der echten Zukunft eingefügt; ungültige und spätere Eingabepunkte haben exakt null Gradient. Frischer Ausgangsforward und gespeicherte Vorhersage stimmen überein. Der Befund betrifft Darstellung und globale/steile Modellwege, keinen nachgewiesenen Datenleckfehler.</div></section><p>Details mit Rohwerten und Quellstellen: <a href="diagnose/visibility.md">Kontext- und Trainingsprüfung</a> · <a href="diagnose/numerik.md">Verschiebungsproben und TTC-Diagnose</a> · <a href="diagnose/visibility.json">Geometrie/Masken JSON</a> · <a href="diagnose/numerik.json">Numerik JSON</a>.</p>'''
    for name,title,body in [('START_HIER.html','Korridor: korrigierte Auswertung für drei Modelle',overview),
                            ('01_Gradienten.html','Punktgradienten: MoFlow, GRU und SPDiff',gradient_body),
                            ('02_Kombination.html','Punkte und Kanten in einer gemeinsamen Szenenkarte',combination_body),
                            ('03_Pruefung_238_249.html','Prüfung der Personen 238 und 249',audit_body)]:
        (output/name).write_text(page(title,body))
    notes = '''# Korridor-Revision für 5. November 2026

START_HIER.html öffnen. Auf 01_Gradienten.html und 02_Kombination.html können MoFlow-Student, Social-GRU und SPDiff gewählt werden. Jede Animation hat zwölf Schritte, Pause, Regler und Einzelschritt.

Die Kombination enthält genau eine gemeinsame Karte pro Modell: frühere gewichtete Punkte und aktuelle Nachbarkanten. Heatmap und Kantenbalken bleiben darunter getrennt. Innerhalb eines Modells werden derselbe native Modellpfad und dieselben gepaarten Zufallszahlen verwendet. Die Modelle selbst erzeugen unterschiedliche Pfade; eine feste Sample-Nummer macht diese nicht semantisch identisch.

Die Prüfung zu 238/249 steht in 03_Pruefung_238_249.html sowie diagnose/visibility.md und diagnose/numerik.md. Die alte logarithmische Punktfläche, die Zukunftsspitzen-Auswahl für Beschriftungen und die begrenzte Kamera waren irreführend. Neue Punktflächen sind linear in JtJ-Gewichten; die Farbskala ist ausdrücklich logarithmisch. Es wurden keine Trainingsgewichte als Korrektur verändert.

MoFlow hat globale Encoder- und Szenenmittelwertwege ohne harte Sichtfeldregel. Kleine Abhängigkeiten hinter der Zielperson sind deshalb im Modell möglich, auch ohne direkte Kante. Die späteren TTC-Spitzen wurden durch echte Verschiebungsproben nicht als entsprechende 1-cm-Effekte bestätigt. Eine vorübergehende TTC-Bias-Abschaltung im Replay ist eine mechanistische Diagnose, kein Verbesserungsnachweis.

MoFlow zeigt seine gelernte Korrektur nach fester Trägheit. Bei GRU und SPDiff ist die abgezogene letzte Bewegung eine CV-Vergleichsreferenz. Alle Roh-Jacobians, Ausgangspfade, Gültigkeitsmasken und Kontrollen bleiben in den Datenordnern erhalten. SPDiff verwendet den bereits vorhandenen Zwischencheckpoint bei Update 15.985. Die neuen Analysen starten kein Training.

Die bisherige gemeinsame GRU/SPDiff-Kantenquelle hat einen dokumentierten Override der ursprünglichen Daten-Bytehash-Prüfung. Für diese Ergänzung werden exakt ihre gespeicherten Koordinaten/Masken verwendet; die aus dem Checkpoint frisch erzeugten nativen Modellbahnen müssen numerisch mit der Quelle übereinstimmen. Diese Prüfung beweist die Identität dieser Auswertung, nicht nachträglich die vollständige Herkunft aller damaligen Trainingsdateien.
'''
    (output/'LEITFADEN.md').write_text(notes)
    render_meta = json.loads((output/'artifacts/render_manifest.json').read_text())
    files = {str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(output.rglob('*')) if p.is_file() and p.name!='package_manifest.json'}
    manifest = {'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),
                'presentation_date':'2026-11-05','models':KEYS,'render':render_meta,'file_sha256':files}
    (output/'package_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    archive = output.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.rglob('*')):
            if path.is_file() and path.suffix not in ('.pt',):z.write(path,Path(output.name)/path.relative_to(output))
    print(output/'01_Gradienten.html',flush=True);print(output/'02_Kombination.html',flush=True);print(archive,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default=str(ROOT/'outputs/model_comparison/korridor_revision_20261105'))
    build(parser.parse_args().output_dir)
