"""Two offline presentation pages for the existing straight-corridor example."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
STYLE = '''body{margin:0;background:#f3f5f7;color:#17212d;font:17px/1.5 system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:28px 24px 60px}header{border-bottom:3px solid #287d92;padding-bottom:18px}h1{font-size:34px;line-height:1.2;margin:12px 0}h2{margin-top:34px}a{color:#176880}nav{display:flex;gap:22px;flex-wrap:wrap}.muted,figcaption{font-size:14px;color:#53616d}figure,.card,details{margin:22px 0;background:#fff;padding:18px;border:1px solid #d9e0e6;border-radius:12px}img{display:block;width:100%;height:auto;margin:auto}.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:14px 0 6px}button{background:#176880;color:white;border:0;border-radius:6px;padding:10px 14px;font:inherit;cursor:pointer}input[type=range]{flex:1;min-width:180px}output{font-variant-numeric:tabular-nums;min-width:200px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:18px}.math{font-size:19px;overflow:auto;background:#f4f7f9;padding:16px;border-radius:6px}.note{border-left:4px solid #c68a32;padding:10px 18px;background:#fff9ef}summary{cursor:pointer;font-weight:600}li{margin:8px 0}footer{font-size:14px;color:#53616d;margin-top:30px}p{max-width:1150px}kbd{border:1px solid #ccd4db;padding:1px 6px;border-radius:4px}'''
PLAYER_JS = '''document.querySelectorAll('[data-player]').forEach(box=>{const prefix=box.dataset.player;const img=box.querySelector('img');const slider=box.querySelector('input');const out=box.querySelector('output');const toggle=box.querySelector('[data-toggle]');let index=0,running=true,timer=null;const draw=()=>{img.src=prefix+'/schritt_'+String(index+1).padStart(2,'0')+'.png';slider.value=index;out.textContent='Schritt '+(index+1)+'/12 · '+(index*.4).toFixed(1)+'–'+((index+1)*.4).toFixed(1)+' s';toggle.textContent=running?'Anhalten':'Abspielen';};const next=()=>{clearTimeout(timer);if(running)timer=setTimeout(()=>{index=(index+1)%12;draw();next();},index===11?2200:1100);};const pause=()=>{running=false;clearTimeout(timer);draw();};toggle.onclick=()=>{running=!running;draw();next();};slider.oninput=()=>{index=Number(slider.value);pause();};box.querySelector('[data-prev]').onclick=()=>{index=(index+11)%12;pause();};box.querySelector('[data-next]').onclick=()=>{index=(index+1)%12;pause();};box.tabIndex=0;box.addEventListener('keydown',e=>{if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();index=(index+(e.key==='ArrowRight'?1:11))%12;pause();}else if(e.code==='Space'){e.preventDefault();toggle.click();}});draw();next();});'''


def player(kind, caption):
    return f'''<figure data-player="artifacts/{kind}_frames"><img src="artifacts/{kind}.gif" alt="{caption}">
<div class="controls"><button data-toggle>Anhalten</button><button data-prev aria-label="Voriger Schritt">←</button><button data-next aria-label="Nächster Schritt">→</button><input aria-label="Schritt" type="range" min="0" max="11" value="0"><output>Schritt 1/12</output></div>
<figcaption>{caption} · <a href="artifacts/{kind}.gif">GIF groß öffnen</a> · <a href="artifacts/{kind}.gif" download>GIF speichern</a> · <a href="artifacts/{kind}.png">Standbild öffnen</a>. Mit den Pfeiltasten oder dem Regler einzeln durchgehen.</figcaption></figure>'''


def page(title, content):
    return f'''<!doctype html><html lang="de"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{STYLE}</style><main>
<header><p class="muted">Vorstellung am 5. November 2026 · MoFlow-Student · gerader Korridor</p><h1>{title}</h1><nav><a href="START_HIER.html">Auswahl</a><a href="01_Gradienten.html">Nur Gradienten</a><a href="02_Kombination.html">Kombination</a><a href="LEITFADEN.md">Sprechzettel</a></nav></header>{content}
<footer>Testszene 420 · Aufnahme bot-360-160-160 · Zielperson ID 166 · festes Sample 0 · Szenenseed 462. Der Korridor enthält beide Laufrichtungen entlang einer Hauptachse. Lokale Modellabhängigkeiten sind keine menschliche Kausalität. <a href="package_manifest.json">Herkunft und Prüfungen</a></footer></main><script>{PLAYER_JS}</script></html>'''


def build(gradient_dir, neighbour_dir, output_dir):
    gradient, neighbour, output = map(lambda p: Path(p).resolve(), (gradient_dir, neighbour_dir, output_dir))
    output.mkdir(parents=True, exist_ok=True)
    for kind in ('gradienten', 'kombiniert'):
        for path in [output/'artifacts'/f'{kind}.gif', output/'artifacts'/f'{kind}.png',
                     *(output/'artifacts'/f'{kind}_frames'/f'schritt_{i:02d}.png' for i in range(1,13))]:
            if not path.is_file():
                raise FileNotFoundError(path)
    extras, data = output/'extra', output/'daten'
    extras.mkdir(exist_ok=True); data.mkdir(exist_ok=True)
    for variant in ('a','b'):
        shutil.copy2(gradient/f'variante_{variant}'/'fenster_correction.gif', extras/f'gradienten_{variant}_mittel20.gif')
    for path in [gradient/'gradient_window.npz', gradient/'gradient_window_meta.json',
                 neighbour/'step_influence.npz', neighbour/'step_influence_meta.json', neighbour/'manifest.json']:
        shutil.copy2(path, data/path.name)
    gradient_content = '''<p><b>Welche früheren Punkte beeinflussen die nächste Bewegung dieser einen Person?</b> Die Animation erklärt den normalen Modellablauf. Für diese Hauptdarstellung verwenden wir eine festgelegte Zukunft: Sample 0.</p>''' + player('gradienten', 'Punktgradienten der gelernten Korrektur · normale Modellbahn, Sample 0') + '''
<div class="grid"><section class="card"><h2>Was wird verändert?</h2><p>Ein x/y-Punkt in der Vergangenheit einer Person wird gedanklich minimal verschoben. Die anderen Punkte bleiben fest. Gemessen wird, wie empfindlich der nächste Bewegungsschritt der Zielperson darauf reagiert.</p></section>
<section class="card"><h2>Was zeigt das Bild?</h2><p>Links: Positionen und gewichtete Fensterpunkte. Rechts: dieselben Gewichte als Heatmap. Die Spalte <b>älter</b> erfasst Punkte vor dem Acht-Punkte-Fenster; die Trennlinie markiert beobachtete und vorhergesagte Punkte.</p></section></div>
<section class="card"><h2>Von der Jacobi-Matrix zum Punktgewicht</h2><p>Für einen Eingabepunkt q = (x, y) und die nächste Bewegung Δp = (Δx, Δy) erhalten wir vier Ableitungen:</p>
<div class="math">J = ∂(Δx, Δy) / ∂(x, y)<br>w = J₁₁² + J₁₂² + J₂₁² + J₂₂²<br>angezeigte Empfindlichkeit = √(w / 2) &nbsp; [cm / cm]<br>Personenanteil = Summe ihrer Punktgewichte / Summe aller Punktgewichte</div>
<p>x und y gehören damit gemeinsam zu einem Punkt. Die Wurzel ist eine über Richtungen gemittelte Empfindlichkeit. Sie sagt nicht, dass jede beliebige 1-cm-Verschiebung genau diesen Wert erzeugt.</p>
<p>Die Hauptgrafik zeigt die <b>gelernte Korrektur</b> nach Abzug des festen Geschwindigkeitsfortsatzes des MoFlow-Decoders. So überlagert die eingebaute Fortsetzung der eigenen letzten Bewegung nicht die sozialen Abhängigkeiten.</p></section>
<div class="note">Die Heatmap nutzt eine logarithmische Skala in cm/cm. Punktfarben auf der Karte kennzeichnen Personen; ihre Größe zeigt das Gewicht. Die grüne echte Zukunft dient nur als Vergleich und wird für die Wahl von Sample 0 nicht benutzt.</div>
<details><summary>Zusatz: Gradientenmittel über alle 20 Zukünfte, normaler Ablauf</summary><p>Diese frühere Ansicht mittelt zuerst die quadrierten Jacobi-Einträge über 20 Zukünfte. Karte und Pfeil zeigen weiterhin Zukunft 0. Ihre 1-cm-Gegenproben sind ebenfalls über die 20 Zukünfte ausgewertet.</p><img loading="lazy" src="extra/gradienten_a_mittel20.gif" alt="20-Modus-Mittel des normalen Ablaufs"></details>
<details><summary>Zusatz: neu verankertes Acht-Punkte-Fenster, Variante B</summary><p>Hier startet das Modell nach jedem Schritt neu. Die letzten acht Punkte werden zur neuen Vergangenheit. Das erzeugt eine eigene Bahn und ist deshalb ein zusätzlicher Methodenvergleich.</p><img loading="lazy" src="extra/gradienten_b_mittel20.gif" alt="Neuverankerte Gradientenvariante B"></details>'''
    combined_content = '''<p><b>Eine Modellbewegung, zwei Eingriffe:</b> Beide Zeilen zeigen denselben Zeitpunkt, dieselbe Zielperson, denselben Checkpoint und dasselbe Sample 0. Die Zielbahnen wurden vor dem Zusammenfügen numerisch abgeglichen.</p>''' + player('kombiniert', 'Synchron: Punktgradienten und gezieltes Ausschalten von Nachbarkanten') + '''
<div class="grid"><section class="card"><h2>Oben: Punktgradient</h2><p>Wie empfindlich ist die nächste Bewegung gegenüber einer kleinen Verschiebung eines früheren Punktes? Einheit <b>cm/cm</b>, logarithmische Farbskala. Das Gewicht kann auch über Plan und Modellgedächtnis entstehen.</p></section>
<section class="card"><h2>Unten: Nachbarkante ausschalten</h2><p>Wie stark ändert sich der nächste Schritt, wenn der direkte Nachrichtenpfad eines bestimmten Nachbarn zur Zielperson in genau diesem Schritt ausgeschaltet wird? Einheit <b>cm</b>, lineare Skala. Ausgangszustand und Zufallszahlen bleiben gleich.</p></section></div>
<section class="card"><h2>Wie liest man Unterschiede?</h2><p>Ein Punktgradient und eine abgeschaltete Kante sind verschiedene Eingriffe. Ein Nachbar kann über ältere Information oder indirekte Wege im Modell wichtig sein, während seine direkte Kante im aktuellen Schritt wenig verändert. Deshalb müssen die Rangfolgen nicht übereinstimmen.</p>
<p>Der Kantenversuch ist eine gezielte Diagnose, kein zufälliges Dropout beim Training. Der Normalisierungsnenner bleibt erhalten; bereits gespeicherte Information wird nicht gelöscht. Einzelkanteneffekte lassen sich wegen Nichtlinearität nicht einfach addieren. Der gemeinsame Effekt „alle Nachbarn aus“ steht gesondert unter der Kantenkarte.</p></section>
<div class="note">Die kombinierte Hauptansicht verwendet den normalen Ablauf (Variante A). Die neu verankerte Variante B hat eine andere Modellbahn und wird auf der reinen Gradientenseite separat gezeigt. Schraffierte Balken erfüllen die bisherige physikalische Heuristik nicht; blasse Balken liegen unter ihrer Relevanzschwelle.</div>'''
    (output/'01_Gradienten.html').write_text(page('Welche Punkte beeinflussen den nächsten Schritt?', gradient_content))
    (output/'02_Kombination.html').write_text(page('Gradienten und Nachbarschaftseinfluss gemeinsam', combined_content))
    (output/'START_HIER.html').write_text(page('Korridorfall: zwei Ansichten für die Vorstellung', '''<p>Dies ist der bekannte gerade Korridorfall mit Zielperson 166. Beide Hauptansichten verwenden den MoFlow-Student, seinen normalen Ablauf und festes Sample 0.</p><div class="grid"><section class="card"><h2>1 · Nur das Gradientenverfahren</h2><p>Die Methode vorstellen: Eingabepunkt, Jacobi-Matrix, Punktgewicht und wanderndes Fenster.</p><p><a href="01_Gradienten.html">Gradientenseite öffnen →</a></p><img src="artifacts/gradienten.png" alt="Gradientenvorschau"></section><section class="card"><h2>2 · Beide Verfahren zusammen</h2><p>Eine synchronisierte Animation verbindet Punktgradienten mit dem gezielten Ausschalten einzelner Nachbarkanten.</p><p><a href="02_Kombination.html">Kombinierte Seite öffnen →</a></p><img src="artifacts/kombiniert.png" alt="Kombinationsvorschau"></section></div><p>Offline nutzbar. Auf beiden Seiten lassen sich Animationen anhalten und Schritt für Schritt durchgehen. <a href="LEITFADEN.md">Sprechzettel öffnen</a>.</p>'''))
    readme = '''# Vorstellung am 5. November – gerader Korridor

`START_HIER.html` öffnen. Seite 1 enthält ausschließlich das Gradientenverfahren; Seite 2 kombiniert es mit der Nachbarschaftsanalyse. Beide Seiten funktionieren offline und haben Anhalten, Einzelschritt und Zeitregler. Die Hauptanimationen liegen zusätzlich als GIF und PNG im Ordner `artifacts`.

## Sprechzettel für das Gradientenverfahren

1. Eine Zielperson (ID 166) wird im bekannten Korridorfall betrachtet: Testszene 420, bot-360-160-160. Der Korridor hat Gegenverkehr entlang einer Hauptachse.
2. Wir fragen für jeden Schritt: Wie ändert sich die nächste Bewegung, wenn ein früherer x/y-Punkt einer Person sehr leicht verschoben wird und die anderen Punkte fest bleiben?
3. Vier Ableitungen ergeben die 2×2-Jacobi-Matrix. Die Summe ihrer Quadrate ist das Gewicht des Punkts (entspricht dem Punktanteil aus diag(JᵀJ)).
4. Die Anzeige sqrt(w/2) hat die Einheit cm/cm. Personenanteile werden aus den ungewurzelten Gewichten gebildet. Die Heatmap ist logarithmisch.
5. Die feste Weiterführung der eigenen letzten Bewegung wird bei der gezeigten Korrektur abgezogen. Bei Nachbarpunkten sind Bewegungs- und Korrekturgradient gleich.
6. Das Modell läuft hier normal weiter (Variante A). Die acht Punkte sind eine Fensteransicht. Frühere Information steht in der Spalte „älter“. Beobachtete und vorhergesagte Fensterpunkte sind markiert.

## Was die Kombination zusätzlich zeigt

Oben werden Punktkoordinaten infinitesimal verändert; unten wird eine direkte Nachbarkante nur im aktuellen Schritt ausgeschaltet. Dies ist ein gezielter Auswertungsversuch, kein zufälliges Trainingsdropout. Normierungsnenner, vorheriger Zustand und Rauschen bleiben erhalten. Ältere Information und indirekte Wege können weiterwirken. Die Größen haben verschiedene Einheiten und sind keine additiven Ursachen.

## Gemeinsame Grundlage

Die Hauptgrafiken verwenden exakt denselben MoFlow-Checkpoint, denselben Szenenseed 462 und Sample 0. Die Gradientengewichte stammen aus dem Jacobian dieses einen Samples, ohne Mittelung über die übrigen 19. Die native Zielbahn ist zwischen Gradienten- und Kantenquelle exakt gleich (Abweichung 0 m). Über alle 114 Personen beträgt die maximale Rundungsabweichung 0,000002861 m.

Die echte Zukunft der Zielperson ist für alle 12 Schritte gemessen. Ungültige historische Punkte anderer Personen sind maskiert. Der vorab festgelegte Sampleindex benutzt keine echte Zukunft zur Moduswahl. Dies ist der schon zuvor verwendete Testfall, keine neue Auswahl für eine globale Modellrangliste.

## Zusätzliche Ansichten

Auf der Gradientenseite können die bisherigen Mittelwerte über 20 Zukünfte aufgeklappt werden. Für Variante A erklären sie unterschiedliche Zukunftssamples des normalen Ablaufs. Bei Variante B startet das Modell nach jedem Schritt neu; ihre Zielbahn endet etwa 0,459 m neben der normalen Zielbahn. Deshalb wird B nicht mit der normalen Kantenanalyse als eine gemeinsame Bahn kombiniert.

Die gespeicherten 1-cm-Gegenproben des ursprünglichen Gradientenlaufs sind über 20 Zukünfte gemittelt. Sie sind kein gesonderter Gegenprobennachweis für den jetzt isoliert gezeigten Sample-0-Jacobian. Die ursprünglichen Checks bleiben mit ihrer korrekten Zuordnung in `daten/gradient_window_meta.json` erhalten.

Alle Abhängigkeiten beschreiben das Modell, keine menschliche Kausalität. Rohartefakte und Herkunft liegen unter `daten`; die neuen Darstellungen überschreiben die alten Ergebnisordner nicht.
'''
    (output/'LEITFADEN.md').write_text(readme)
    files = {str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(output.rglob('*')) if p.is_file() and p.name!='package_manifest.json'}
    manifest = {'created_utc':datetime.now(timezone.utc).isoformat(), 'presentation_date':'2026-11-05',
                'gradient_source':str(gradient), 'neighbour_source':str(neighbour),
                'primary':'MoFlow student; native rollout A; fixed sample0 gradients and directed edge removal',
                'render_validation':json.loads((output/'artifacts/render_manifest.json').read_text())['validation'],
                'status':'complete','file_sha256':files}
    (output/'package_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    archive = output.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.rglob('*')):
            if path.is_file(): z.write(path, Path(output.name)/path.relative_to(output))
    print(output/'01_Gradienten.html',flush=True)
    print(output/'02_Kombination.html',flush=True)
    print(archive,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gradient-dir',default=str(ROOT/'outputs/model_comparison/gradient_fenster_test420_id166'))
    parser.add_argument('--neighbour-dir',default=str(ROOT/'outputs/model_comparison/schritt_einfluss_test420_id166'))
    parser.add_argument('--output-dir',default=str(ROOT/'outputs/model_comparison/vorbereitung_korridor_20261105_scene420'))
    args=parser.parse_args();build(args.gradient_dir,args.neighbour_dir,args.output_dir)
