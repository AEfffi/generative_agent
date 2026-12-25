"""Evaluate trained direct-horizon MoFlow checkpoints against a saved paired reference.

No decoder is replaced: checkpoint architecture must already be MTRDecoder.
Reference metrics are reused only after an exact scene/cohort fingerprint match.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import torch

from simple_social_step.data import DataSettings, build_split, train_normalization
from spdiff_baseline.compare import load_moflow_runtime, predict_moflow, validate_moflow_config
from spdiff_baseline.common import file_sha256, now_iso
from spdiff_baseline.evaluate import SampleMetrics, fingerprint_scene, scene_iterator
from .run import checkpoint_path


def validate_reference(reference, fingerprint, count):
    if reference.get('subset_evaluation') or reference.get('num_scenes') != count:
        raise ValueError('Reference is not the same full split')
    if reference.get('cohort_and_data_sha256') != fingerprint:
        raise ValueError('Reference scene/cohort/data fingerprint differs; do not reuse its metrics')


def require_direct_decoder(cfg):
    name = cfg.MODEL.MOTION_DECODER.get('NAME', 'MTRDecoder')
    if name != 'MTRDecoder':
        raise ValueError(f'Expected a trained direct MTRDecoder checkpoint, found {name}')


def write_plot(report, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = ['social_gru', 'spdiff', 'moflow', 'moflow_direct_student', 'moflow_direct_teacher']
    names = [n for n in names if n in report['models']]
    labels = {'social_gru': 'Social-GRU (Referenz)', 'spdiff': 'SPDiff (Referenz)',
              'moflow': 'MoFlow AR-Student (Referenz)',
              'moflow_direct_student': 'MoFlow direkter Student (neu)',
              'moflow_direct_teacher': 'MoFlow direkter Teacher (neu)'}
    colours = {'social_gru': '#287bb5', 'spdiff': '#8b4eb3', 'moflow': '#df792e',
               'moflow_direct_student': '#238c70', 'moflow_direct_teacher': '#155947'}
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), sharey=True)
    for ax, title, key in zip(axes, ['Mittlerer Fehler: ADE', 'Mittlerer Fehler: FDE',
                                    'Best-of-20 ADE (Orakel)'], ['ADE_avg', 'FDE_avg', 'ADE_min']):
        for i, name in enumerate(names):
            protocols = report['models'][name]['protocols']
            if 'deterministic' in protocols:
                if key == 'ADE_min':
                    ax.text(.01, i, 'nicht anwendbar', va='center', color='.5', fontsize=9)
                    continue
                value = protocols['deterministic'][key.removesuffix('_avg')][-1]
            else:
                value = protocols['all_samples'][key][-1]
            ax.barh(i, value, color=colours[name], height=.6)
            ax.text(value, i, f'  {value:.3f}', va='center', fontsize=9)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('Positionsfehler [m]')
        ax.set_axisbelow(True)
        ax.grid(axis='x', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlim(0, ax.get_xlim()[1]*1.18)
    axes[0].set_yticks(range(len(names)), [labels[n] for n in names])
    axes[0].invert_yaxis()
    fig.suptitle('Direkter MoFlow verbessert diese vorhandenen Checkpoints nicht', fontsize=15)
    fig.text(.5, .015, 'bi2009 Val: 373 Szenen, 7.337 Personenfenster; 4,8 s; K=20. '
             'Referenzwerte nach exakt gleichem Datenfingerprint übernommen. Kein isolierter Decodervergleich.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, .94))
    fig.savefig(output/'vergleich.png', dpi=170)
    plt.close(fig)


def interpretation():
    return '''
## Ergebnis und Einordnung

Die beiden neu ausgewerteten direkten MoFlow-Checkpoints verbessern die Referenz nicht:
Das gilt hier sowohl für den mittleren Samplefehler als auch für Best-of-20.
Die Hypothese, die bisherige Ungenauigkeit entstehe hauptsächlich durch die zwölf
internen Bewegungsschritte, wird durch diese vorhandenen Läufe nicht gestützt.
Ein allgemeiner Vorteil des autoregressiven Decoders ist damit ebenfalls nicht bewiesen:
Es sind getrennte historische Trainingsläufe mit verschiedenen Lernzielen und Checkpoint-Auswahlen.
Es wurde kein neuer Trainingslauf gestartet und kein Decoder eines trainierten Modells ausgetauscht.

Der direkte Student berechnet die gesamte Bahn in einem Netzaufruf. Der direkte Teacher
verwendet zehn numerische Flow-Schritte für die gesamte Bahn; diese sind keine physischen Bewegungsschritte.
Die Referenzwerte von SPDiff, GRU und AR-Student stammen vom gespeicherten vollständigen
Vergleich und wurden über den identischen Szenen-, Daten- und Kohortenfingerprint geprüft.
Laufzeitvergleiche mit dessen anderer Hardware wären unzulässig.

## Einordnung des MoFlow-Papers

Das [MoFlow-Paper (CVPR 2025)](https://arxiv.org/html/2503.09950v1) berichtet unter anderem
minADE/minFDE bei 20 Samples auf NBA, ETH-UCY und SDD. Das sind andere Datensätze als
unser bi2009-Vergleich. Best-of-20 wählt nachträglich mit Kenntnis der echten Zukunft;
dies darf nicht mit dem durchschnittlichen Samplefehler gleichgesetzt werden.
Die dortige Diffusionsreferenz DDPM gehört zu LED und ist nicht unsere SPDiff-Adaption.
Ein genereller MoFlow-Vorteil gegenüber unserem SPDiff lässt sich daraus nicht ableiten.
'''


@torch.no_grad()
def run(args):
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    ref_path = Path(args.reference).resolve()
    reference = json.loads(ref_path.read_text())
    settings = DataSettings.from_dict(reference['data'])
    k = reference['models']['spdiff']['sampling']['num_samples']
    fixed = reference['fixed_index']
    seed = reference['seed']
    results = {}
    for kind in ('student', 'teacher'):
        argument = getattr(args, f'{kind}_checkpoint')
        if not argument:
            continue
        checkpoint = checkpoint_path(argument)
        runtime = load_moflow_runtime(checkpoint, kind, settings, torch.device(args.device))
        require_direct_decoder(runtime.cfg)
        validate_moflow_config(runtime.cfg, settings, k)
        cfg = copy.deepcopy(runtime.cfg)
        for key in ('fut_traj_min', 'fut_traj_max'):
            cfg[key] = torch.as_tensor(cfg[key]).cpu().tolist()
        dataset = build_split(settings, reference['split'], cfg)
        indices = list(range(len(dataset)))
        digest = hashlib.sha256()
        for _, batch in scene_iterator(dataset, indices, 4):
            fingerprint_scene(digest, batch)
        fingerprint = digest.hexdigest()
        validate_reference(reference, fingerprint, len(indices))
        print(f'{kind}: verified {len(indices)} identical scenes; direct decoder, K={k}', flush=True)
        accumulator = SampleMetrics(settings.future_frames, settings.dt, fixed)
        seconds = 0.0
        from data.dataloader_juelich import seq_collate_juelich
        for number, (item, batch) in enumerate(scene_iterator(dataset, indices, 4), 1):
            start = time.perf_counter()
            prediction = predict_moflow(runtime, kind, seq_collate_juelich([item]),
                                       seed + batch.meta.dataset_index[0])
            if args.device == 'cuda':
                torch.cuda.synchronize()
            seconds += time.perf_counter()-start
            expected = (1, k, batch.inputs.agent_mask.shape[1], settings.future_frames, 2)
            if tuple(prediction.shape) != expected:
                raise ValueError(f'Invalid prediction shape {prediction.shape}; expected {expected}')
            accumulator.add(prediction.cpu(), batch.targets)
            if number in (1, 5, 10) or number % 25 == 0 or number == len(indices):
                print(f'{kind}: {number}/{len(indices)} scenes, inference {seconds:.1f}s', flush=True)
        name = f'moflow_direct_{kind}'
        results[name] = {
            'protocols': accumulator.summary(name), 'checkpoint': str(checkpoint),
            'checkpoint_sha256': file_sha256(checkpoint), 'model_config': str(runtime.model_config),
            'model_config_sha256': file_sha256(runtime.model_config), 'model_kind': kind,
            'decoder': 'MTRDecoder', 'physical_autoregression': False,
            'normalization': train_normalization(runtime.cfg),
            'timing': {'seconds': seconds, 'device': args.device, 'threads': args.num_threads},
            'network_calls_per_scene': 1 if kind == 'student' else int(runtime.cfg.sampling_steps),
        }
        (output/f'{name}.json').write_text(json.dumps(results[name], indent=2)+'\n')
        del runtime
    report = {
        'created': now_iso(), 'split': reference['split'], 'num_scenes': len(indices),
        'cohort_and_data_sha256': fingerprint, 'seed': seed, 'fixed_index': fixed,
        'reference': str(ref_path), 'reference_sha256': file_sha256(ref_path),
        'reference_metrics_reused_after_exact_fingerprint_match': True,
        'models': {**reference['models'], **results},
        'limitations': [
            'Direct and autoregressive models were trained in different historical runs; this is not an isolated decoder ablation.',
            'Old checkpoint selection and training objectives differ; existing best checkpoints are evaluated without test-based selection.',
            'Best-of-K uses the real future to select a sample and is reported separately.',
            'Historical checkpoints may lack training-data provenance; the exact current evaluation cohort matches the reference.',
            'Old reference runtimes and new runtimes were measured on different devices; do not compare speed using these timings.',
        ],
    }
    (output/'metrics.json').write_text(json.dumps(report, indent=2)+'\n')
    lines = ['# Direkte MoFlow-Vorhersage: vollständige Validierung', '',
             'Gleiche 373 Szenen und exakt gleicher Daten-/Kohortenfingerprint wie die Referenz. '
             'Fehler in Metern; Horizont 4,8 s, K=20 für generative Modelle.', '',
             '| Modell | Mittlerer Samplefehler ADE | FDE | ADE der Mittelwertbahn | Best-of-20 ADE (Orakel) |',
             '|---|---:|---:|---:|---:|']
    labels = {'social_gru': 'Social-GRU', 'spdiff': 'SPDiff',
              'moflow': 'MoFlow AR-Student (bisher)',
              'moflow_direct_student': 'MoFlow direkter Student',
              'moflow_direct_teacher': 'MoFlow direkter Teacher'}
    for name, label in labels.items():
        if name not in report['models']:
            continue
        protocols = report['models'][name]['protocols']
        if 'deterministic' in protocols:
            p = protocols['deterministic']
            values = [p['ADE'][-1], p['FDE'][-1], None, None]
        else:
            p = protocols['all_samples']
            values = [p['ADE_avg'][-1], p['FDE_avg'][-1],
                      protocols['mean_trajectory']['ADE'][-1], p['ADE_min'][-1]]
        lines.append('| '+label+' | '+' | '.join('-' if v is None else f'{v:.4f}' for v in values)+' |')
    lines += ['', 'ADE/FDE: gleicher strikter Nenner; 7.337 Personenfenster in 335 Zielszenen. '
              'Bei der GRU ist die erste Spalte der Fehler ihrer einen deterministischen Bahn.', '',
              '## Interpretation und Grenzen', '',
              *['- '+v for v in report['limitations']], '',
              'Die Referenzmodelle wurden nicht neu ausgeführt. Ihre Werte werden erst nach exaktem '
              'Fingerprintvergleich übernommen. Die neue Inferenz erhält keine Zukunftskoordinaten oder Zukunftsmasken.',
              '', '## Reproduzieren', '', '```bash',
              '.venv/bin/python -m model_comparison.direct_run --reference '+str(ref_path)+' \\',
              *['  --'+kind+'-checkpoint '+str(results[f'moflow_direct_{kind}']['checkpoint'])+' \\'
                for kind in ('student', 'teacher') if f'moflow_direct_{kind}' in results],
              '  --device cpu --num-threads 4 --output-dir outputs/model_comparison/direct_repeat',
              '```', '']
    (output/'comparison.md').write_text('\n'.join(lines))
    with (output/'comparison.md').open('a') as handle:
        handle.write(interpretation())
    write_plot(report, output)
    print('\n'.join(lines[:13]), flush=True)
    print(f'Written: {output}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', required=True)
    p.add_argument('--student-checkpoint')
    p.add_argument('--teacher-checkpoint')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--num-threads', type=int, default=4)
    p.add_argument('--output-dir', required=True)
    args = p.parse_args()
    if not args.student_checkpoint and not args.teacher_checkpoint:
        p.error('Provide a student or teacher checkpoint')
    if args.num_threads < 1:
        p.error('num-threads must be positive')
    torch.set_num_threads(args.num_threads)
    run(args)


if __name__ == '__main__':
    main()
