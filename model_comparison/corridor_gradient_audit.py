"""Fixed-sample finite differences for the two questioned corridor senders."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from .gradient_window import rollout, point_weights
from .gradient_window_run import load_bundle
from simple_social_step.data import DataSettings, _WithRecording, build_split
from spdiff_baseline.compare import load_moflow_runtime, causal_moflow_batch
from data.dataloader_juelich import seq_collate_juelich

ROOT = Path(__file__).resolve().parents[1]


def run(source=None, output=None):
    source = Path(source or ROOT/'outputs/model_comparison/gradient_fenster_test420_id166')
    output = Path(output or ROOT/'outputs/model_comparison/korridor_revision_20261105/diagnose')
    output.mkdir(parents=True, exist_ok=True)
    arrays, meta = load_bundle(source/'gradient_window.npz')
    row = list(arrays['modes']).index(meta['fixed_index'])
    jac = arrays['a_jacobian_movement'][row] - arrays['a_jacobian_inertia'][row]
    weights = point_weights(jac[None])[0]
    total = weights.sum((1, 2))
    target, past = meta['target_index'], meta['past_frames']
    cases = []
    for pid in (238, 249):
        agent = int(np.flatnonzero(arrays['agent_ids'] == pid)[0])
        window_share = np.array([weights[s, agent, s:s+past].sum()/total[s] for s in range(12)])
        peak = int(window_share.argmax())
        for step in sorted({5, peak}):
            index = int(weights[step, agent].argmax())
            coordinate = int(np.square(jac[step, :, agent, index]).sum(0).argmax())
            cases.append({'person_id': pid, 'agent_index': agent, 'step': step+1,
                          'input_index': index, 'lag': index-(step+past-1),
                          'coordinate': 'xy'[coordinate], 'coordinate_index': coordinate,
                          'selected_by': 'largest point-JtJ for this sender at step 6 or its maximum window share',
                          'sender_total_share': float(weights[step, agent].sum()/total[step]),
                          'sender_window_share': float(window_share[step])})
    torch.set_num_threads(4)
    settings = DataSettings(directory=meta['data_dir'], subset=meta['subset'])
    runtime = load_moflow_runtime(Path(meta['checkpoint']), 'student', settings, torch.device('cpu'))
    cfg = copy.deepcopy(runtime.cfg)
    for key in ('fut_traj_min', 'fut_traj_max'):
        cfg[key] = torch.as_tensor(cfg[key]).cpu().tolist()
    dataset = build_split(settings, meta['split'], cfg)
    item = _WithRecording(dataset)[meta['scene_index']]
    raw = seq_collate_juelich([item])
    batch = causal_moflow_batch(raw, runtime.device)
    position = batch['past_traj_original_scale'][..., :2].detach().clone().requires_grad_(True)
    base = rollout(runtime, batch, position, seed=meta['scene_seed'])
    base_error = float(np.max(np.abs(base['absolute'][meta['fixed_index']].detach().cpu().numpy()-arrays['a_predicted'][row])))
    if base_error > 1e-5:
        raise ValueError(f'Fresh native forward differs from stored source by {base_error} m')
    report = {'created_unix': time.time(), 'method': 'central paired finite differences with same native replay; fixed sample0 only',
              'source': str(source.resolve()), 'checkpoint': meta['checkpoint'],
              'checkpoint_sha256': meta['checkpoint_sha256'], 'scene_seed': meta['scene_seed'],
              'fresh_vs_stored_prediction_max_m': base_error,
              'later_input_max_gradient': max(float(np.abs(jac[s, :, :, past+s:]).max()) if jac[s, :, :, past+s:].size else 0 for s in range(12)),
              'invalid_observed_point_max_gradient': float(np.max(np.abs(jac[:, :, :, :past, :][:, :, ~arrays['past_valid']]))),
              'cases': []}
    mode = int(meta['fixed_index'])
    for case in cases:
        step, agent, index, coordinate = case['step']-1, case['agent_index'], case['input_index'], case['coordinate_index']
        derivative = jac[step, :, agent, index, coordinate].astype(np.float64)
        leaf = position if index < past else base['leaves'][index-past]
        fresh = []
        for out in range(2):
            g = torch.autograd.grad(base['movement'][mode, target, step, out], leaf, retain_graph=True)[0]
            fresh.append(float(g[0, agent, index, coordinate]) if index < past else float(g[0, mode, agent, coordinate]))
        norm = float(np.linalg.norm(derivative))
        case.update(gradient_vector=derivative.tolist(), gradient_norm_cm_per_cm=norm,
                    fresh_autograd_vector=fresh,
                    fresh_stored_gradient_max_difference=float(np.max(np.abs(np.asarray(fresh)-derivative))),
                    finite_differences=[])
        for epsilon in (.01, .001, .0001):
            answers = []
            for sign in (1., -1.):
                moved = position.detach().clone()
                shifts = {}
                if index < past:
                    moved[0, agent, index, coordinate] += sign*epsilon
                else:
                    shift = torch.zeros_like(base['leaves'][0])
                    shift[0, mode, agent, coordinate] = sign*epsilon
                    shifts[index-past+1] = shift
                other = rollout(runtime, batch, moved.requires_grad_(True), seed=meta['scene_seed'], replay=base['states'], shifts=shifts)
                answers.append(other['movement'][mode, target, step].detach().double().cpu().numpy())
                del other
            finite = (answers[0]-answers[1])/(2*epsilon)
            case['finite_differences'].append({'shift_m': epsilon, 'derivative_vector': finite.tolist(),
                'derivative_norm_cm_per_cm': float(np.linalg.norm(finite)),
                'norm_ratio': float(np.linalg.norm(finite)/norm) if norm else None,
                'relative_vector_error': float(np.linalg.norm(finite-derivative)/max(norm, 1e-12)),
                'central_effect_cm': float(np.linalg.norm((answers[0]-answers[1])/2)*100),
                'linear_effect_cm': norm*epsilon*100})
        report['cases'].append(case)
        print(case['person_id'], 'step', case['step'], 'input', case['input_index'], 'norm', round(norm,6),
              'FD ratios',[round(v['norm_ratio'],3) for v in case['finite_differences']],flush=True)
    decoder = runtime.model.model.motion_decoder
    if getattr(decoder, 'use_ttc_pair_features', False):
        saved_weight = decoder.ttc_pair_bias.weight.detach().clone()
        saved_bias = decoder.ttc_pair_bias.bias.detach().clone()
        diagnostic = {'method': 'analysis-only TTC pair-bias zero ablation; original native position/velocity snapshots replayed',
                      'warning': 'This alters model equations, not training. Hidden-state evolution can differ; values are a diagnostic, not a replacement result.',
                      'original_ttc_weight': saved_weight.cpu().tolist(), 'original_ttc_bias': saved_bias.cpu().tolist(),
                      'cases': []}
        try:
            with torch.no_grad():
                decoder.ttc_pair_bias.weight.zero_(); decoder.ttc_pair_bias.bias.zero_()
            ablation_position = position.detach().clone().requires_grad_(True)
            ablation = rollout(runtime, batch, ablation_position, seed=meta['scene_seed'], replay=base['states'])
            for case in report['cases']:
                if case['step'] != 9:
                    continue
                step, agent, index, coordinate = case['step']-1, case['agent_index'], case['input_index'], case['coordinate_index']
                leaf = ablation_position if index < past else ablation['leaves'][index-past]
                derivative = []
                for out in range(2):
                    g = torch.autograd.grad(ablation['movement'][mode, target, step, out], leaf, retain_graph=True)[0]
                    derivative.append(float(g[0,agent,index,coordinate]) if index < past else float(g[0,mode,agent,coordinate]))
                values=[]
                for sign in (1.,-1.):
                    shifts={}; moved=position.detach().clone()
                    if index < past:
                        moved[0,agent,index,coordinate]+=sign*.01
                    else:
                        shift=torch.zeros_like(base['leaves'][0]);shift[0,mode,agent,coordinate]=sign*.01
                        shifts[index-past+1]=shift
                    response=rollout(runtime,batch,moved.requires_grad_(True),seed=meta['scene_seed'],replay=base['states'],shifts=shifts)
                    values.append(response['movement'][mode,target,step].detach().double().cpu().numpy())
                    del response
                finite=(values[0]-values[1])/.02
                value={'person_id':case['person_id'],'step':case['step'],'input_index':index,'coordinate':case['coordinate'],
                       'original_gradient_norm_cm_per_cm':case['gradient_norm_cm_per_cm'],
                       'ttc_zero_gradient_vector':derivative,'ttc_zero_gradient_norm_cm_per_cm':float(np.linalg.norm(derivative)),
                       'ttc_zero_finite_1cm_vector':finite.tolist(),'ttc_zero_finite_1cm_norm_cm_per_cm':float(np.linalg.norm(finite))}
                diagnostic['cases'].append(value)
                print('TTC zero',case['person_id'],'original',case['gradient_norm_cm_per_cm'],'new',value['ttc_zero_gradient_norm_cm_per_cm'],flush=True)
            del ablation
        finally:
            with torch.no_grad():
                decoder.ttc_pair_bias.weight.copy_(saved_weight);decoder.ttc_pair_bias.bias.copy_(saved_bias)
        report['ttc_bias_zero_diagnostic']=diagnostic
    (output/'numerik.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    lines=['# Numerische Gegenprobe: MoFlow, ID 238 und 249', '',
           'Native Variante A, feste Zukunft 0, Zielperson 166. Alle anderen Punkte werden auf dem nativen Ausgangspfad festgehalten; pro Versuch wird nur eine Koordinate eines Punktes verschoben.', '',
           f"Frischer Ausgangsforward gegen gespeicherte Vorhersage: maximal {base_error:.9g} m Abweichung.", '',
           '| Person | Schritt | Eingabepunkt / Lag | Richtung | Autograd cm/cm | ±1 cm | ±1 mm | ±0,1 mm |',
           '|---|---:|---|---|---:|---:|---:|---:|']
    for c in report['cases']:
        f=c['finite_differences']
        lines.append(f"| {c['person_id']} | {c['step']} | {c['input_index']} / {c['lag']} | {c['coordinate']} | {c['gradient_norm_cm_per_cm']:.6f} | {f[0]['derivative_norm_cm_per_cm']:.6f} | {f[1]['derivative_norm_cm_per_cm']:.6f} | {f[2]['derivative_norm_cm_per_cm']:.6f} |")
    lines += ['', 'Die Zahlen sind Ableitungsnormen, nicht Personenwahrscheinlichkeiten. Der endliche Versuch misst einen 1-cm-, 1-mm- oder 0,1-mm-Eingriff. Ein Unterschied zur infinitesimalen Ableitung weist auf Nichtlinearität oder Rundung bei sehr kleinen Effekten hin. Diese lokalen Punktinterventionen sind keine Entfernung einer direkten Nachbarkante.']
    if 'ttc_bias_zero_diagnostic' in report:
        lines += ['', '## Zusätzliche Diagnose mit vorübergehend auf null gesetztem TTC-Paarbias', '',
                  'Hier werden die Modellgleichungen für eine zusätzliche Diagnose verändert, ohne Trainings- oder Checkpoint-Dateien zu ändern. Die ursprünglichen Positions-/Geschwindigkeitsschnappschüsse werden abgespielt; innere Zustände können sich dennoch unterscheiden. Dies ist kein verbessertes oder neu trainiertes Modell.', '']
        for c in report['ttc_bias_zero_diagnostic']['cases']:
            lines.append(f"- ID {c['person_id']}, Schritt 9: ursprünglicher Gradient {c['original_gradient_norm_cm_per_cm']:.6f} cm/cm; TTC-Bias auf null {c['ttc_zero_gradient_norm_cm_per_cm']:.6f} cm/cm; zentrale 1-cm-Differenz der veränderten Rechnung {c['ttc_zero_finite_1cm_norm_cm_per_cm']:.6f} cm/cm.")
    (output/'numerik.md').write_text('\n'.join(lines)+'\n')
    return report


if __name__=='__main__':
    run()
