"""Corrected corridor presentation: one scene map, two distinct diagnostics.

Reads stored native-rollout Jacobians/edge probes only. Raw nonlocal model
dependencies remain visible, with linear point areas and explicit small shares.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image

from .corridor_presentation_render import fixed_native_view, validate_sources
from .gradient_window import gain
from .gradient_window_render import window_matrix
from .gradient_window_run import load_bundle as load_gradients
from .step_run import load_bundle as load_edges
from .step_render import _info_text

KEYS = ('moflow', 'gru', 'spdiff')
NAMES = {'moflow': 'MoFlow-Student', 'gru': 'Social-GRU', 'spdiff': 'SPDiff'}
GRAD_CMAP = plt.get_cmap('magma_r').with_extremes(bad='white')
EDGE_CMAP = plt.get_cmap('viridis')
CONTROLS = (238, 249)


def point_area(weight, maximum):
    """Small locator footprint plus area LINEAR in unrooted JtJ weight."""
    return 3. + 180. * np.asarray(weight, float) / max(float(maximum), 1e-30)


def percent(value):
    value = 100 * float(value)
    return '0 %' if value == 0 else (f'{value:.2f} %' if value >= .1 else f'{value:.2e} %')


def select_rows(view, arrays, target, step, count=4):
    """Current-step ranking, never a maximum taken from later outcomes."""
    ids = np.asarray(arrays['agent_ids'])
    controls = [int(np.flatnonzero(ids == pid)[0]) for pid in CONTROLS if np.any(ids == pid)]
    scores = view.summary['correction']['window_share'][step].copy()
    scores[~np.asarray(arrays['context'], bool)] = -1
    scores[[target, *controls]] = -1
    others = [int(a) for a in np.argsort(-scores) if scores[a] > 0][:count]
    rows = [target, *controls, *others]
    remainder = np.flatnonzero(np.asarray(arrays['context'], bool) & ~np.isin(np.arange(len(ids)), rows))
    return rows, remainder


def bounds_from_observations(arrays):
    valid = np.asarray(arrays['past_valid'], bool) & np.asarray(arrays['context'], bool)[:, None]
    points = np.asarray(arrays['past'])[valid]
    low, high = points.min(0)-.45, points.max(0)+.45
    return np.array([np.floor(low[0]*2)/2, np.ceil(high[0]*2)/2,
                     min(-.5, np.floor(low[1]*2)/2), max(4., np.ceil(high[1]*2)/2)])


def geometry(view, meta, step):
    now = step+meta['past_frames']-1
    positions = view.path[:, now]
    velocity = (positions-view.path[:, now-1])/meta['dt']
    target = meta['target_index']
    relative = positions-positions[target]
    distance = np.linalg.norm(relative, axis=1)
    heading = velocity[target]
    behind = (relative@heading < 0) & (np.linalg.norm(heading) > .05)
    return positions, velocity, distance, behind


def _load(gradient_dir, baseline_dir, edge_dir):
    scene, results, edge_meta = load_edges(Path(edge_dir)/'step_influence.npz')
    models = {}
    for key in KEYS:
        folder = Path(gradient_dir) if key == 'moflow' else Path(baseline_dir)/key
        arrays, meta = load_gradients(folder/'gradient_window.npz')
        fixed, fm, view = fixed_native_view(arrays, meta)
        if key == 'moflow':
            audit = validate_sources(arrays, meta, scene, results, edge_meta)
        else:
            for name in ('agent_ids', 'context', 'future_valid'):
                if not np.array_equal(arrays[name], scene[name]):
                    raise ValueError(f'{key}: scene mismatch {name}')
            valid = np.asarray(arrays['past_valid'], bool)
            if not np.array_equal(valid, np.isfinite(scene['past']).all(-1)):
                raise ValueError(f'{key}: past-valid mismatch')
            if not np.allclose(arrays['past'][valid], scene['past'][valid], atol=1e-7, rtol=0):
                raise ValueError(f'{key}: observed positions differ')
            difference = float(np.max(np.abs(view.end-results[key]['predictions'])))
            if difference > 5e-5:
                raise ValueError(f'{key}: native gradient path differs from edge baseline by {difference:g} m')
            audit = {'maximum_all_agent_path_difference_m': difference,
                     'maximum_target_path_difference_m': float(np.max(np.abs(view.end[fm['target_index']]-results[key]['predictions'][fm['target_index']]))),
                     'scene_and_masks_match': True, 'sample_index': fm['fixed_index']}
        models[key] = {'arrays': fixed, 'meta': fm, 'view': view, 'edge': results[key], 'audit': audit}
    return scene, models


def _heat(ax, model, step, rows, others, gradnorm):
    arrays, meta, view = model['arrays'], model['meta'], model['view']
    matrix = window_matrix(view.summary, 'correction', step, rows, others)
    window = np.flatnonzero(view.summary['window'][step]); older = view.summary['older'][step]
    valid = [np.r_[view.path_valid[a, older].any(), view.path_valid[a, window]] for a in rows]
    valid.append(np.r_[view.path_valid[others][:, older].any(), view.path_valid[others][:, window].any(0)])
    values = np.ma.array(np.maximum(gain(matrix), gradnorm.vmin), mask=~np.asarray(valid))
    ax.imshow(values, cmap=GRAD_CMAP, norm=gradnorm, aspect='auto', interpolation='nearest')
    ids = arrays['agent_ids']; target = meta['target_index']
    _, _, distance, behind = geometry(view, meta, step)
    labels = [f"{'Ziel' if a == target else 'ID'} {int(ids[a])}" + (' · hinten' if a != target and behind[a] else '') for a in rows] + ['übrige']
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    p = meta['past_frames']; ax.set_xticks(range(p+1), ['älter', *map(str, range(-p+1, 1))], fontsize=8)
    ax.axvline(.5, color='.4', ls=':', lw=.8)
    observed = max(0, p-step)
    if 0 < observed < p: ax.axvline(observed+.5, color='black', lw=1.2)
    summary = view.summary['correction']
    for row, group in enumerate([*[np.array([a]) for a in rows], others]):
        text = 'Fenster '+percent(summary['window_share'][step, group].sum())+'\nälter '+percent(summary['older_share'][step, group].sum())
        ax.text(p+.65, row, text, ha='left', va='center', fontsize=7.1, clip_on=False)
    ax.set(xlabel='Acht-Punkte-Ansicht (0 = Startpunkt)')
    ax.set_title('Punktgradienten der Korrektur · Sample 0', fontsize=11)


def _shared_map(ax, model, step, rows, norm, edge_norm, maximum_weight, bounds, combined):
    arrays, meta, view, result = model['arrays'], model['meta'], model['view'], model['edge']
    positions, _, distance, behind = geometry(view, meta, step)
    target, ids, p = meta['target_index'], arrays['agent_ids'], meta['past_frames']
    now = step+p-1; window = np.flatnonzero(view.summary['window'][step]); weights=view.summary['correction']['weights'][step]
    ax.set(xlim=bounds[:2],ylim=bounds[2:]);ax.set_aspect('equal')
    ax.apply_aspect()
    for a in np.flatnonzero(arrays['context']):
        xy = np.where(view.path_valid[a, :now+1, None], view.path[a, :now+1], np.nan)
        ax.plot(*xy.T, color='.7', lw=.65, alpha=.37, zorder=1)
        ax.scatter(*positions[a], s=3, color='.7', alpha=.65, zorder=2)
    if combined:
        relevant = result['masks']['relevant'][step]
        effects = result['effects_m'][step]
        active = np.flatnonzero(relevant & np.isfinite(effects))
        order = active[np.argsort(-effects[active])][:5]
        if not len(order):
            ax.text(.02,.96,'Keine plausibel relevante direkte Kante in diesem Schritt',transform=ax.transAxes,
                    ha='left',va='top',fontsize=7.5,color='.35',bbox={'facecolor':'white','alpha':.85,'edgecolor':'none','pad':2})
        for rank, a in enumerate(order, 1):
            colour=EDGE_CMAP(edge_norm(effects[a]))
            ax.annotate('', xy=positions[target], xytext=positions[a],
                arrowprops={'arrowstyle':'-|>', 'color':colour, 'lw':1.5,
                            'alpha':.8, 'shrinkA':5,'shrinkB':9}, zorder=6)
            ax.scatter(*positions[a], s=90, facecolors='none', edgecolors=colour, linewidths=1.6,zorder=7)
            ax.annotate(f'K{rank}', positions[a], xytext=(-7,-13),textcoords='offset points',fontsize=7,color=colour,zorder=8)
    label_boxes=[]
    for a in rows:
        times = window[view.path_valid[a,window]]
        for predicted, marker in ((False,'o'),(True,'D')):
            sub = times[(times >= p) == predicted]
            ax.scatter(*view.path[a,sub].T, s=point_area(weights[a,sub], maximum_weight),
                       c=np.maximum(gain(weights[a,sub]),norm.vmin), cmap=GRAD_CMAP,norm=norm,
                       marker=marker,edgecolors='.3',linewidths=.3,zorder=8)
        text=f"{'Ziel' if a==target else 'ID'} {int(ids[a])}"
        offset=(6,11) if a==target else (5,9+(rows.index(a)%3)*7)
        if int(ids[a]) == 238: offset=(-48,16)
        if int(ids[a]) == 249: offset=(8,23)
        # Keep nearby labels readable without displacing any physical point.
        screen=ax.transData.transform(positions[a]);px=ax.figure.dpi/72
        trials=[offset,(5,10),(5,-16),(-55,10),(-55,-16),(5,28),(5,-34),(-55,28),(-55,-34)]
        for trial in trials:
            x,y=screen+np.asarray(trial)*px
            box=(x-3,y-3,x+len(text)*7.8*.58*px+3,y+7.8*px+3)
            if not any(box[0]<b[2] and box[2]>b[0] and box[1]<b[3] and box[3]>b[1] for b in label_boxes):
                offset=trial;break
        label_boxes.append(box)
        ax.annotate(text, positions[a],xytext=offset,textcoords='offset points',fontsize=7.8,
                    color='#9b5420' if a==target else '.25',zorder=9,
                    arrowprops={'arrowstyle':'-','color':'.5','lw':.4,'alpha':.6},
                    bbox={'facecolor':'white','alpha':.7,'edgecolor':'none','pad':.5})
    anchor=arrays['past'][target,-1]
    native=np.concatenate((anchor[None], view.end[target,:step+1]))
    ax.plot(*native.T,'o-',color='#25496b',lw=2,ms=2.5,zorder=9,label='Ziel: Modellbahn')
    true=np.where(arrays['future_valid'][target,:,None],arrays['future'][target],np.nan)
    ax.plot(*np.concatenate((anchor[None],true)).T,'--',color='tab:green',lw=1.25,alpha=.8,zorder=3,label='echte Zukunft (nur Anzeige)')
    ax.scatter(*positions[target],marker='*',s=150,color='gold',edgecolors='black',zorder=10)
    ax.annotate('',xy=view.end[target,step],xytext=positions[target],arrowprops={'arrowstyle':'-|>','color':'black','lw':1.5},zorder=10)
    ax.set(xlim=bounds[:2],ylim=bounds[2:],xlabel='x [m]',ylabel='y [m]');ax.set_aspect('equal');ax.grid(alpha=.16)
    handles=[Line2D([],[],marker='o',color='.4',ls='',label='beobachtet'),Line2D([],[],marker='D',color='.4',ls='',label='vorhergesagt'),
             Line2D([],[],color='#25496b',label='Ziel: Modellbahn'),Line2D([],[],color='tab:green',ls='--',label='echte Zukunft (nur Anzeige)')]
    if combined:handles.append(Line2D([],[],color=EDGE_CMAP(.65),label='Kante: Top-5 plausibel relevant'))
    ax.legend(handles=handles,fontsize=7,loc='lower right',framealpha=.9,ncol=2)
    ax.set_title('Eine Zielperson: Punktgradienten'+(' und direkte Nachbarkanten' if combined else ''),fontsize=12)


def _bars(ax, model, scene, step, edge_norm, bar_max):
    result, arrays, meta, view=model['edge'],model['arrays'],model['meta'],model['view']
    ids=arrays['agent_ids'];target=meta['target_index'];effect=result['effects_m'][step]
    controls=[int(np.flatnonzero(ids==pid)[0]) for pid in CONTROLS if np.any(ids==pid)]
    relevant=np.flatnonzero(result['masks']['relevant'][step] & np.isfinite(effect))
    ranks={int(a):rank for rank,a in enumerate(relevant[np.argsort(-effect[relevant])][:5],1)}
    candidates=[int(a) for a in ranks if a not in controls and a!=target]
    for a in np.argsort(-np.nan_to_num(effect,nan=-1)):
        if len(candidates)>=6:break
        if a not in candidates and a not in controls and a!=target and np.isfinite(effect[a]): candidates.append(int(a))
    candidates.sort(key=lambda a:-effect[a])
    order=[*candidates,*controls]
    _,_,distance,behind=geometry(view,meta,step)
    labels=[]
    for row,a in enumerate(order):
        labels.append((f'K{ranks[a]} · ' if a in ranks else '')+f"ID {int(ids[a])} · {distance[a]:.1f} m"+(' · hinten' if behind[a] else ''))
        value=effect[a]
        if not np.isfinite(value):
            ax.text(.01*bar_max*100,row,'nicht gemessen',ha='left',va='center',fontsize=8,color='.45');continue
        rejected=bool(result['masks']['rejected'][step,a]); relevant=bool(result['masks']['relevant'][step,a])
        colour=EDGE_CMAP(edge_norm(value)) if relevant else '#d5dce1'
        ax.barh(row,value*100,height=.68,color=colour,edgecolor='#bb5555' if rejected else '.35',
                linewidth=.7,hatch='////' if rejected else None)
        text=(f'{value*100:.2e} cm' if 0 < value*100 < .001 else f'{value*100:.3f} cm')
        if int(ids[a]) in CONTROLS and value==0:text+=' · direkte Wirkung 0'
        ax.text(value*100+.01*bar_max*100,row,text,ha='left',va='center',fontsize=7.3,color='.2')
    ax.set_yticks(range(len(order)),labels,fontsize=7.7);ax.invert_yaxis();ax.set_xlim(0,bar_max*100*1.35)
    ax.grid(axis='x',alpha=.18);ax.set_xlabel('Änderung der Zielbewegung [cm]',fontsize=9)
    ax.set_title('Kantenentfernung · dieselbe Zukunft 0',fontsize=11)
    ax.text(0,-.18,_info_text(result,scene,step),transform=ax.transAxes,fontsize=7.8,va='top',linespacing=1.4)


def _frame(path,key,model,scene,step,norm,edge_norm,maxweight,bounds,bar_max,combined,dpi):
    fig=plt.figure(figsize=(21,11.5 if combined else 7.5),dpi=dpi)
    rows,others=select_rows(model['view'],model['arrays'],model['meta']['target_index'],step)
    if combined:
        mapax=fig.add_axes((.055,.565,.84,.31))
        heatax=fig.add_axes((.075,.17,.345,.295))
        barax=fig.add_axes((.60,.17,.33,.295))
    else:
        mapax=fig.add_axes((.055,.25,.43,.52))
        heatax=fig.add_axes((.55,.25,.27,.52))
    _shared_map(mapax,model,step,rows,norm,edge_norm,maxweight,bounds,combined)
    _heat(heatax,model,step,rows,others,norm)
    gax=fig.add_axes((.89 if combined else .94,.59 if combined else .27,.009,.26 if combined else .46))
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=GRAD_CMAP),cax=gax);cb.set_label('Punktgradient [cm/cm] (log)',fontsize=8);cb.ax.tick_params(labelsize=8)
    cb.ax.text(.5,-.055,'≤ 10⁻⁵',transform=cb.ax.transAxes,ha='center',va='top',fontsize=7)
    if combined:
        _bars(barax,model,scene,step,edge_norm,bar_max)
        eax=fig.add_axes((.975,.59,.008,.26))
        cb=fig.colorbar(plt.cm.ScalarMappable(norm=edge_norm,cmap=EDGE_CMAP),cax=eax,format=FuncFormatter(lambda x,_:f'{x*100:.2f}'))
        cb.set_label('Kanteneffekt [cm]',fontsize=8,labelpad=2);cb.ax.tick_params(labelsize=7)
        # Place the label inside the figure, on the left of the second scale.
        cb.ax.yaxis.set_label_position('left');cb.ax.yaxis.set_ticks_position('left')
    target=int(model['arrays']['agent_ids'][model['meta']['target_index']])
    fig.suptitle(f'{NAMES[key]} · Gerader Korridor · Zielperson {target} · Schritt {step+1}/12 ({step*.4:.1f}–{(step+1)*.4:.1f} s)',fontsize=15,y=.975)
    fig.text(.5,.925 if combined else .90,'Normaler Modellrollout · festes Sample 0 · Personen bereits am Beobachtungsanker bekannt',ha='center',fontsize=10.5,color='.3')
    if key=='moflow' and step==8:
        fig.text(.5,.905 if combined else .835,'Achtung: TTC-Gradientenspitzen bei 238/249 werden durch eine ±1-cm-Verschiebung nicht bestätigt.',
                 ha='center',fontsize=9,color='#a33b26',bbox={'facecolor':'#fff4ea','edgecolor':'#e5b89f','pad':3})
    definition='Gelernte Korrektur ohne festen Geschwindigkeitsfortsatz' if key=='moflow' else 'Bewegung minus letzte Verschiebung (äußere Konstantgeschwindigkeitsreferenz)'
    fig.text(.5,.08 if combined else .17,definition+'. Punktfläche linear in JᵀJ; kleine Grundpunkte dienen nur zur Ortung.',ha='center',fontsize=8.2,color='.3')
    fig.text(.5,.056 if combined else .125,'Heatmap: Ziel, Kontrollpersonen 238/249 und vier stärkste andere Personen dieses Schritts. Kleine Anteile in wissenschaftlicher Schreibweise.',ha='center',fontsize=8,color='.3')
    footer='„Hinten“ = hinter der Bewegungsrichtung, kein gemessenes Sichtfeld. Rohe Gradienten bleiben sichtbar.'
    if combined: footer+=' Schraffierte Kanten bestehen die physikalische Heuristik nicht.'
    fig.text(.5,.033 if combined else .08,footer,ha='center',fontsize=7.9,color='.35')
    fig.text(.5,.012 if combined else .035,'Infinitesimale Modell-Sensitivität ≠ Wirkung einer 1-cm-Änderung oder menschliche Kausalität. Details zur Sichtbarkeit und Gegenprobe im Diagnosebericht.',ha='center',fontsize=8,color='.35')
    fig.savefig(path,dpi=dpi);fig.canvas.draw();frame=np.asarray(fig.canvas.buffer_rgba())[...,:3].copy();plt.close(fig)
    return frame


def render(gradient_dir,baseline_dir,edge_dir,output_dir,dpi=110,duration_ms=1100):
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    scene,models=_load(gradient_dir,baseline_dir,edge_dir)
    bounds=bounds_from_observations(models['moflow']['arrays'])
    maxweight=max(float(m['view'].summary['correction']['weights'].max()) for m in models.values())
    maxgain=float(gain(maxweight));norm=LogNorm(vmin=1e-5,vmax=max(1.,float(np.ceil(maxgain))))
    relevant=[r['edge']['effects_m'][r['edge']['masks']['relevant']] for r in models.values()]
    maxedge=max([float(np.max(x)) for x in relevant if len(x)]+[.001]);edge_norm=Normalize(0,maxedge)
    maxbar=max(float(np.nanmax(m['edge']['effects_m'])) for m in models.values());maxbar=max(maxbar,.001)
    manifest={'status':'complete','layout':'one shared map; separate point-gradient heatmap and directed-edge-removal bars',
              'bounds_m':bounds.tolist(),'point_area':'3 locator pixels² + 180*raw_point_JtJ/global_max_JtJ; linear',
              'gradient_color_cm_per_cm':{'min':norm.vmin,'max':norm.vmax,'log':True},'edge_color_max_cm':maxedge*100,
              'bar_max_cm':maxbar*100,'selection':'controls238/249 always; other four neighbours ranked per current step only',
              'bar_selection':'all top5 relevant map edges, filled to6 by strongest remaining raw effects, then controls238/249',
              'models':{}}
    for key,model in models.items():
        folder=output/key;folder.mkdir(exist_ok=True)
        for combined,name in ((False,'gradienten'),(True,'kombiniert')):
            frames=[];framesdir=folder/f'{name}_frames';framesdir.mkdir(exist_ok=True)
            for step in range(12):
                frame=_frame(framesdir/f'schritt_{step+1:02d}.png',key,model,scene,step,norm,edge_norm,maxweight,bounds,maxbar,combined,dpi)
                frames.append(Image.fromarray(frame))
            frames[0].save(folder/f'{name}.gif',save_all=True,append_images=frames[1:],duration=[duration_ms]*11+[duration_ms*2],loop=0,disposal=2,optimize=True)
            frames[5].save(folder/f'{name}.png')
            print(f'{key}: {name} complete',flush=True)
        manifest['models'][key]={'label':NAMES[key],'audit':model['audit'],'gradient_meta':model['meta']}
    (output/'render_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gradient-dir',required=True);p.add_argument('--baseline-dir',required=True)
    p.add_argument('--edge-dir',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--dpi',type=int,default=110)
    a=p.parse_args();render(a.gradient_dir,a.baseline_dir,a.edge_dir,a.output_dir,a.dpi)
