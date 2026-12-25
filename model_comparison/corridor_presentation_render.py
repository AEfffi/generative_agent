"""Synchronized fixed-sample gradient and edge-removal figures for the corridor.

All inputs are stored analysis bundles. No model is trained or evaluated here.
Only the native A trajectory can be combined with the native edge experiment.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image

from .gradient_window import gain
from .gradient_window_render import (build_views, top_neighbours, window_matrix, TARGET_COLOR,
                                     NEIGHBOUR_COLORS)
from .gradient_window_run import load_bundle as load_gradients
from .step_run import load_bundle as load_edges
from .step_render import (_draw_map as edge_map, _draw_bars, _bar_scale, _info_text, scale_for)

BOUNDS = (-5., 5., -.5, 4.)
GRAD_CMAP = plt.get_cmap('magma_r').with_extremes(bad='white')
EDGE_CMAP = plt.get_cmap('magma')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def validate_sources(arrays, gradient_meta, scene, results, edge_meta, tolerance=1e-5):
    """Reject mismatched identities, source masks, fixed modes and native paths."""
    target = int(gradient_meta['target_index'])
    if 'moflow' not in results:
        raise ValueError('The edge result has no MoFlow Student analysis')
    for name in ('split', 'scene_index', 'target_agent_id', 'start_frame'):
        if gradient_meta.get(name) != edge_meta.get(name):
            raise ValueError(f'Scene identity differs: {name}')
    if gradient_meta['recording_name'] != edge_meta['recording']:
        raise ValueError('Recordings differ')
    if target != int(scene['target']):
        raise ValueError('Target indices differ')
    if gradient_meta['fixed_index'] != edge_meta['fixed_index']:
        raise ValueError('Fixed sample indices differ')
    if gradient_meta['scene_seed'] != edge_meta['sampling']['seed']:
        raise ValueError('Scene seeds differ')
    checkpoint = Path(gradient_meta['checkpoint']).resolve()
    if checkpoint != Path(edge_meta['checkpoints']['moflow']).resolve():
        raise ValueError('MoFlow checkpoint paths differ')
    if 'oracle' in edge_meta.get('moflow_source', '').lower() or 'stored diagnostic' in edge_meta.get('moflow_source', '').lower():
        raise ValueError('An outcome-selected oracle sample cannot be combined as fixed sample 0')
    if checkpoint.is_file() and digest(checkpoint) != gradient_meta['checkpoint_sha256']:
        raise ValueError('Current MoFlow checkpoint differs from gradient source checksum')
    for key in ('agent_ids', 'context', 'future_valid'):
        if not np.array_equal(np.asarray(arrays[key]), np.asarray(scene[key])):
            raise ValueError(f'Scene arrays differ: {key}')
    valid = np.asarray(arrays['past_valid'], bool)
    if not np.array_equal(np.isfinite(scene['past']).all(-1), valid):
        raise ValueError('Observed-history validity masks differ')
    if not np.allclose(arrays['past'][valid], scene['past'][valid], atol=1e-7, rtol=0):
        raise ValueError('Observed positions differ')
    future_valid = np.asarray(arrays['future_valid'], bool)
    if not np.allclose(arrays['future'][future_valid], scene['future'][future_valid], atol=1e-7, rtol=0):
        raise ValueError('Observed futures differ')
    if float(gradient_meta['dt']) != float(scene['dt']):
        raise ValueError('Physical time steps differ')
    row = list(arrays['modes']).index(gradient_meta['fixed_index'])
    delta = np.abs(arrays['a_predicted'][row] - results['moflow']['predictions'])
    maximum = float(delta.max())
    if maximum > tolerance:
        raise ValueError(f'Native gradient trajectory differs from edge baseline by {maximum:g} m')
    return {'maximum_all_agent_path_difference_m': maximum,
            'maximum_target_path_difference_m': float(delta[target].max()),
            'sample_index': int(gradient_meta['fixed_index']), 'scene_seed': int(gradient_meta['scene_seed']),
            'checkpoint_sha256': gradient_meta['checkpoint_sha256'],
            'scene_and_masks_match': True,
            'edge_checkpoint_provenance': 'same stored path, matching full native trajectory, current file hash matches gradient source',
            'source_shift_checks': 'RMS across 20 source futures; not a fixed-sample numerical check'}


def fixed_native_view(arrays, meta):
    """Take J for the chosen sample before J^T J; never average other samples."""
    row = list(arrays['modes']).index(meta['fixed_index'])
    fixed = {k: arrays[k] for k in ('past', 'past_valid', 'context', 'future', 'future_valid', 'agent_ids')}
    fixed['modes'] = np.array([meta['fixed_index']])
    for key in ('a_jacobian_movement', 'a_jacobian_inertia', 'a_predicted'):
        fixed[key] = arrays[key][row:row+1]
    metadata = copy.deepcopy(meta)
    metadata['modes'] = [meta['fixed_index']]
    # Stored checks describe the RMS across all source futures, not sample 0.
    metadata['checks'] = {}
    return fixed, metadata, build_views(fixed, metadata)['a']


def _heatmap(ax, arrays, meta, view, step, rows, others, norm):
    summary = view.summary['correction']
    matrix = window_matrix(view.summary, 'correction', step, rows, others)
    window = np.flatnonzero(view.summary['window'][step])
    older = np.asarray(view.summary['older'][step], bool)
    valid = view.path_valid
    input_valid = [np.r_[valid[a, older].any(), valid[a, window]] for a in rows]
    input_valid.append(np.r_[valid[others][:, older].any(), valid[others][:, window].any(0)])
    shown = np.ma.array(np.maximum(gain(matrix), norm.vmin), mask=~np.asarray(input_valid))
    image = ax.imshow(shown, cmap=GRAD_CMAP, norm=norm, aspect='auto', interpolation='nearest')
    past = meta['past_frames']
    ax.set_xticks(range(past+1), ['älter', *map(str, range(-past+1, 1))], fontsize=8)
    labels = [f"Ziel {int(arrays['agent_ids'][rows[0]])}",
              *[f"ID {int(arrays['agent_ids'][a])}" for a in rows[1:]], 'übrige']
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.axvline(.5, color='.45', ls=':', lw=.8)
    observed = max(0, past-step)
    if 0 < observed < past:
        ax.axvline(observed+.5, color='black', lw=1.2)
    for row, group in enumerate([*[np.array([a]) for a in rows], others]):
        win = float(summary['window_share'][step, group].sum())
        old = float(summary['older_share'][step, group].sum())
        ax.text(past+.67, row, f'Fenster {100*win:.2f} % · älter {100*old:.2f} %',
                va='center', ha='left', fontsize=7.5, clip_on=False)
    ax.set_xlabel('Acht Punkte vor dem Schritt (0 = Startpunkt)', fontsize=9)
    ax.set_title('Punktgradienten der gelernten Korrektur · Sample 0', fontsize=11)
    return image


def _gradient_map(ax, arrays, meta, view, step, rows, norm):
    now = step+meta['past_frames']-1
    window = np.flatnonzero(view.summary['window'][step])
    weights = view.summary['correction']['weights'][step]
    target, ids = meta['target_index'], arrays['agent_ids']
    for agent in np.flatnonzero(arrays['context']):
        valid = view.path_valid[agent, :now+1]
        values = np.where(valid[:, None], view.path[agent, :now+1], np.nan)
        if agent not in rows:
            ax.plot(*values.T, color='.7', lw=.55, alpha=.32, zorder=1)
            if view.path_valid[agent, now]:
                ax.scatter(*view.path[agent, now], s=7, color='.6', alpha=.75, zorder=2)
    for agent, colour in zip(rows, (TARGET_COLOR, *NEIGHBOUR_COLORS)):
        valid = view.path_valid[agent, :now+1]
        values = np.where(valid[:, None], view.path[agent, :now+1], np.nan)
        ax.plot(*values.T, color=colour, lw=.85, alpha=.5, zorder=3)
        for predicted, marker in ((False, 'o'), (True, 'D')):
            times = window[view.path_valid[agent, window] & ((window >= meta['past_frames']) == predicted)]
            sizes = 7+145*np.clip(norm(np.maximum(gain(weights[agent, times]), norm.vmin)), 0, 1)
            ax.scatter(*view.path[agent, times].T, s=sizes, color=colour, marker=marker,
                       edgecolors='black', linewidths=.35, alpha=.87, zorder=5)
        position = view.path[agent, now]
        ax.annotate(f"{'Ziel' if agent == target else 'ID'} {int(ids[agent])}", position,
                    xytext=(6, 7 if agent == target else 9+(rows.index(agent)%2)*8),
                    textcoords='offset points', color=colour, fontsize=8, fontweight='bold', zorder=7)
    true_future = np.where(arrays['future_valid'][target, :, None], arrays['future'][target], np.nan)
    ax.plot(*np.concatenate((arrays['past'][target, -1:], true_future)).T,
            '--', color='tab:green', lw=1.2, alpha=.8, label='echte Zukunft (nur Anzeige)')
    ax.annotate('', xy=view.end[target, step], xytext=view.path[target, now],
                arrowprops={'arrowstyle': '-|>', 'color': 'black', 'lw': 1.5, 'mutation_scale': 12}, zorder=8)
    ax.scatter(*arrays['past'][target, -1], marker='*', color='gold', edgecolors='black', s=145, zorder=8)
    ax.set(xlim=BOUNDS[:2], ylim=BOUNDS[2:], xlabel='x [m]', ylabel='y [m]')
    ax.set_aspect('equal'); ax.grid(alpha=.18)
    ax.set_title('Gradienten · Welche früheren Punkte verändern den nächsten Schritt?', fontsize=11)
    ax.legend(handles=[Line2D([], [], color='tab:green', ls='--', label='echte Zukunft (nur Anzeige)'),
                       Line2D([], [], marker='o', color='.4', ls='', label='beobachteter Punkt'),
                       Line2D([], [], marker='D', color='.4', ls='', label='vorhergesagter Punkt')],
              fontsize=7, loc='lower left', framealpha=.9)


def _frame(path, arrays, meta, view, scene, result, step, rows, others, norm, edge_scale, bars, combined, dpi):
    target_id = int(arrays['agent_ids'][meta['target_index']])
    fig = plt.figure(figsize=(19, 11.6 if combined else 6.7), dpi=dpi)
    grid = fig.add_gridspec(2 if combined else 1, 2, width_ratios=(1.15, 1),
                            left=.055, right=.80, bottom=.17 if combined else .19,
                            top=.84 if combined else .80, wspace=.19, hspace=.43)
    _gradient_map(fig.add_subplot(grid[0, 0]), arrays, meta, view, step, rows, norm)
    image = _heatmap(fig.add_subplot(grid[0, 1]), arrays, meta, view, step, rows, others, norm)
    color = fig.add_axes((.925, .58 if combined else .27, .009, .245 if combined else .45))
    colorbar = fig.colorbar(image, cax=color)
    colorbar.set_label('Empfindlichkeit [cm/cm] (log)', fontsize=8.5, labelpad=5)
    colorbar.ax.tick_params(labelsize=8)
    if combined:
        map_ax = fig.add_subplot(grid[1, 0])
        edge_map(map_ax, {**scene, 'view_bounds': np.asarray(BOUNDS)}, result, step, edge_scale, TARGET_COLOR)
        map_ax.set_title('Kantenversuch · Nachbarpfad kurz aus', fontsize=11)
        map_ax.set_ylabel('y [m]', fontsize=9)
        bar_ax = fig.add_subplot(grid[1, 1])
        _draw_bars(bar_ax, result, scene, step, 8, bars[0], None, edge_scale)
        bar_ax.set_title('Kantenentfernung · dieselbe Zukunft 0', fontsize=11)
        bar_ax.text(0, -.14, _info_text(result, scene, step), transform=bar_ax.transAxes,
                    va='top', fontsize=8.2, linespacing=1.5)
        color2 = fig.add_axes((.925, .21, .009, .245))
        scalar = plt.cm.ScalarMappable(norm=Normalize(0, edge_scale), cmap=EDGE_CMAP)
        colorbar2 = fig.colorbar(scalar, cax=color2, format=FuncFormatter(lambda v, _: f'{v*100:.2f}'))
        colorbar2.set_label('Bewegungseffekt [cm]', fontsize=8.5, labelpad=5)
        colorbar2.ax.tick_params(labelsize=8)
        fig.text(.5, .068, 'Kantenkarte: Zahlen = Top-5 plausible Sender · rotes × = verworfene Rohkante · '
                 'schraffierter Balken = physikalische Heuristik verwirft Kante.', ha='center', fontsize=8, color='.3')
    fig.suptitle(f"MoFlow-Student · Gerader Korridor · Zielperson {target_id} · Schritt {step+1}/12 "
                 f"({step*meta['dt']:.1f}–{(step+1)*meta['dt']:.1f} s)", fontsize=15, y=.975)
    fig.text(.5, .925 if combined else .905, 'Normaler Modellrollout · feste Zukunft 0 · dieselbe Person, '
             'dieselbe Modellbahn' + (' · zwei verschiedene Eingriffe' if combined else ''),
             ha='center', fontsize=11, color='.25')
    fig.text(.5, .111 if not combined else .044,
             'Gradient: JᵀJ über x/y je Punkt; Anzeige √(Gewicht/2). Eigene feste Trägheit abgezogen. '
             'Punktfarbe: Person; Punktgröße: lokale Empfindlichkeit.', ha='center', fontsize=8.5, color='.3')
    fig.text(.5, .069 if not combined else .025,
             'Fensterlinie: links beobachtet, rechts vorhergesagt. „Älter“ zeigt frühere Punkte über Plan/Gedächtnis. '
             'Weiß: kein gültiger Punkt; gültige Nullgewichte: hell.', ha='center', fontsize=8, color='.35')
    fig.text(.5, .028 if not combined else .008,
             'Lokale Modellabhängigkeiten, keine menschliche Kausalität. Test · bot-360-160-160 · Szene 420. '
             'Alle dargestellten Gewichte und Kantenversuche gehören zu Sample 0.', ha='center', fontsize=8, color='.35')
    fig.savefig(path, dpi=dpi)
    fig.canvas.draw(); frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return frame


def render(gradient_dir, neighbour_dir, output_dir, dpi=110, duration_ms=1100):
    gradient_dir, neighbour_dir, output = map(Path, (gradient_dir, neighbour_dir, output_dir))
    arrays, meta = load_gradients(gradient_dir / 'gradient_window.npz')
    scene, results, edge_meta = load_edges(neighbour_dir / 'step_influence.npz')
    audit = validate_sources(arrays, meta, scene, results, edge_meta)
    fixed, fixed_meta, view = fixed_native_view(arrays, meta)
    neighbours = top_neighbours(fixed, fixed_meta, [view], 6)
    rows = [fixed_meta['target_index'], *neighbours]
    others = np.flatnonzero(fixed['context'].astype(bool) & ~np.isin(np.arange(len(fixed['context'])), rows))
    largest = max(float(gain(view.summary['correction']['weights']).max()), 1e-9)
    norm = LogNorm(vmin=largest*1e-4, vmax=largest)
    result = results['moflow']
    edge_scale = scale_for({'moflow': result})
    bars = _bar_scale({'moflow': result}, 8, False)
    output.mkdir(parents=True, exist_ok=True)
    products = {}
    for combined, name in ((False, 'gradienten'), (True, 'kombiniert')):
        folder = output / f'{name}_frames'; folder.mkdir(exist_ok=True)
        frames = []
        for step in range(meta['future_frames']):
            file = folder / f'schritt_{step+1:02d}.png'
            frame = _frame(file, fixed, fixed_meta, view, scene, result, step, rows, others, norm,
                           edge_scale, bars, combined, dpi)
            frames.append(Image.fromarray(frame))
        frames[0].save(output / f'{name}.gif', save_all=True, append_images=frames[1:], loop=0,
                       duration=[duration_ms]*11+[duration_ms*2], disposal=2, optimize=True)
        frames[5].save(output / f'{name}.png')
        products[name] = {'gif': str(output / f'{name}.gif'), 'png': str(output / f'{name}.png'),
                          'frames': meta['future_frames'], 'still_step': 6}
        print(f'{name}: 12 frames + GIF', flush=True)
    manifest = {'status': 'complete', 'gradient_source': str(gradient_dir.resolve()),
                'edge_source': str(neighbour_dir.resolve()), 'validation': audit, 'products': products,
                'source_sha256': {str(path.resolve()): digest(path) for path in (
                    gradient_dir / 'gradient_window.npz', gradient_dir / 'gradient_window_meta.json',
                    neighbour_dir / 'step_influence.npz', neighbour_dir / 'step_influence_meta.json')},
                'gradient_variant': 'native A, fixed sample 0, learned correction after fixed inertia subtraction',
                'gradient_aggregation': 'single fixed-sample J^T J; no average across futures',
                'edge_method': edge_meta['method'], 'bounds_m': BOUNDS,
                'gradient_scale_cm_per_cm': {'min': norm.vmin, 'max': norm.vmax, 'logarithmic': True},
                'edge_scale_cm': edge_scale*100, 'bar_max_cm': bars[0],
                'named_person_ids': [int(fixed['agent_ids'][a]) for a in rows],
                'limitations': ['A single corridor test example, not a model ranking.',
                    'Local model sensitivity and directed edge effects are distinct interventions and not additive.',
                    'Source finite-difference checks summarize all 20 futures and are not shown as fixed-sample checks.',
                    'The source edge analysis records checkpoint path but not its historical SHA; full trajectory matches the hashed gradient source.']}
    (output / 'render_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gradient-dir', required=True)
    parser.add_argument('--neighbour-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--dpi', type=int, default=110)
    args = parser.parse_args()
    render(args.gradient_dir, args.neighbour_dir, args.output_dir, dpi=args.dpi)
