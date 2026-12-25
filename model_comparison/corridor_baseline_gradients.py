"""Native point-coordinate Jacobians for the corridor GRU and SPDiff.

Predicted positions become independent local coordinate inputs without changing
their forward values. GRU hidden memory is retained; SPDiff's rolling history
and fixed anchor intent keep the native sampler protocol. No re-anchoring.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .gradient_window_run import save_bundle
from .influence import _noise_bank
from .step_run import load_bundle


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preserve_value(base, derived):
    """Native value exactly, derivatives of the local coordinate expression."""
    return base.detach() + (derived - derived.detach())


def native_jacobians(model, kind, position, valid, mask, target, *, horizon=12,
                     seed=462, num_samples=20, fixed_index=0, sampling_steps=50,
                     progress=None):
    """Fixed-sample native next-movement Jacobians [1,H,2,A,P+H-1,2].

    Every predicted point is an independent input when explaining subsequent
    steps. Current velocity/acceleration follow coordinate differences, with
    value-preserving expressions to avoid floating-point forward drift.
    """
    if kind not in ('gru', 'spdiff'):
        raise ValueError(kind)
    if position.ndim != 4 or position.shape[0] != 1 or not position.requires_grad:
        raise ValueError('Require one raw-position scene with gradients enabled')
    state = model.encode_history(position, valid, mask)
    initial_velocity = state.velocity
    intent = state.intent_velocity if kind == 'spdiff' else None
    agents, past = position.shape[1:3]
    times = past+horizon-1
    jac = np.zeros((1,horizon,2,agents,times,2), np.float32)
    cv_jac = np.zeros_like(jac)
    leaves, local_velocities, predictions = [], [initial_velocity], []
    replay = {'position': [], 'velocity': [], 'acceleration': [], 'input': position.detach().clone()}
    noise = _noise_bank(position, horizon=horizon, num_samples=num_samples, seed=seed)
    dt = float(model.config.dt)
    for step in range(horizon):
        replay['position'].append(state.position.detach().clone())
        replay['velocity'].append(state.velocity.detach().clone())
        if kind == 'spdiff':
            replay['acceleration'].append(state.acceleration.detach().clone())
        if step:
            leaf = state.position.detach().clone().requires_grad_(True)
            previous = position[:, :, -1] if step == 1 else leaves[-1]
            local_velocity = preserve_value(state.velocity, (leaf-previous)/dt*mask[...,None])
            if kind == 'spdiff':
                local_acceleration = preserve_value(state.acceleration,
                                                    (local_velocity-local_velocities[-1])/dt)
                history = torch.cat((position, torch.stack([*leaves,leaf], dim=2)),dim=2)[:, :, -past:]
                history_valid = torch.cat((valid, mask[...,None].expand(-1,-1,step)),dim=2)[:, :, -past:]
                state = replace(state, past_position=history, past_valid=history_valid,
                                position=leaf, velocity=local_velocity, acceleration=local_acceleration,
                                intent_velocity=intent)
            else:
                state = replace(state, position=leaf, velocity=local_velocity)
            leaves.append(leaf)
            local_velocities.append(local_velocity)
        start = state.position
        cv = state.velocity*dt
        if kind == 'gru':
            next_state = model.step(state, mask).state
        else:
            acceleration = model._sample_step(state,sampling_steps=sampling_steps,sampler='ddim',
                generator=None,initial_noise=noise[step,fixed_index:fixed_index+1])
            next_state = model.advance(state,acceleration)
        movement = next_state.position-start
        inputs = [position,*leaves]
        for name, output, array in (('movement',movement,jac),('cv',cv,cv_jac)):
            for coordinate in range(2):
                grads = torch.autograd.grad(output[0,target,coordinate],inputs,retain_graph=True,allow_unused=True)
                if grads[0] is not None:
                    array[0,step,coordinate,:,:past] = grads[0][0].detach().cpu().numpy()
                for slot,g in enumerate(grads[1:]):
                    if g is not None:
                        array[0,step,coordinate,:,past+slot] = g[0].detach().cpu().numpy()
        predictions.append(next_state.position[0].detach().cpu().numpy())
        state = next_state
        if progress:
            progress(step+1,horizon)
    replay['noise'] = noise
    return {'a_jacobian_movement':jac,'a_jacobian_inertia':cv_jac,
            'a_predicted':np.stack(predictions,axis=1)[None], '_replay': replay}


@torch.no_grad()
def shifted_response(model, kind, position, valid, mask, target, replay, *, step,
                     agent, time_index, coordinate, offset, fixed_index=0, sampling_steps=50):
    """Finite difference counterpart: all other predicted coordinates held fixed."""
    past = position.shape[2]
    moved = position.clone()
    if time_index < past:
        moved[0,agent,time_index,coordinate] += offset
    initial = model.encode_history(moved,valid,mask)
    dt = float(model.config.dt)

    def point_delta(s):
        delta = torch.zeros_like(initial.position)
        if s == 0:
            return moved[:,:,-1]-replay['input'][:,:,-1]
        if time_index == past-1+s:
            delta[0,agent,coordinate] = offset
        return delta

    def velocity_delta(s):
        if s == 0:
            return initial.velocity-replay['velocity'][0]
        return (point_delta(s)-point_delta(s-1))/dt

    def state_at(base,s):
        if s == 0:
            return initial
        current = replay['position'][s]+point_delta(s)
        velocity = replay['velocity'][s]+velocity_delta(s)
        if kind == 'gru':
            return replace(base,position=current,velocity=velocity)
        points = [replay['position'][i]+point_delta(i) for i in range(1,s+1)]
        history = torch.cat((moved,torch.stack(points,dim=2)),dim=2)[:,:,-past:]
        history_valid = torch.cat((valid,mask[...,None].expand(-1,-1,s)),dim=2)[:,:,-past:]
        return replace(initial,past_position=history,past_valid=history_valid,position=current,
            velocity=velocity,acceleration=replay['acceleration'][s]+(velocity_delta(s)-velocity_delta(s-1))/dt,
            velocity_known=mask,acceleration_known=(initial.velocity_known & mask) if s==1 else mask)

    # SPDiff has no persistent hidden state: its history is re-encoded from
    # the fixed coordinate window, and its intent stays the initial one.
    if kind == 'spdiff':
        state = state_at(initial,step)
        acceleration=model._sample_step(state,sampling_steps=sampling_steps,sampler='ddim',generator=None,
                                        initial_noise=replay['noise'][step,fixed_index:fixed_index+1])
        following=model.advance(state,acceleration)
        return (following.position-state.position)[0,target].cpu().numpy()
    state=initial
    for s in range(step+1):
        state=state_at(state,s)
        following=model.step(state,mask).state
        if s==step:
            return (following.position-state.position)[0,target].cpu().numpy()
        state=following


def finite_checks(model,kind,position,valid,mask,target,arrays,replay,sampling_steps=50):
    checks=[]
    past=position.shape[2]
    candidates=[(0,'observed'),(min(5,arrays['a_jacobian_movement'].shape[1]-1),'predicted')]
    jac=arrays['a_jacobian_movement']-arrays['a_jacobian_inertia']
    for step,source in candidates:
        weights=np.square(jac[0,step].astype(np.float64)).sum((0,3))
        weights[target]=0
        if source=='observed':weights[:,past:]=0
        else:weights[:,:past]=0
        if weights.max()<=0:
            checks.append({'step':step+1,'input_kind':source,'status':'no nonzero neighbour derivative'})
            continue
        agent,slot=np.unravel_index(weights.argmax(),weights.shape)
        coordinate=int(np.square(jac[0,step,:,agent,slot]).sum(0).argmax())
        expected=jac[0,step,:,agent,slot,coordinate].astype(np.float64)
        for shift in (.01,.001):
            outputs=[shifted_response(model,kind,position.detach(),valid,mask,target,replay,step=step,
                agent=int(agent),time_index=int(slot),coordinate=coordinate,offset=sign*shift,
                sampling_steps=sampling_steps) for sign in (1,-1)]
            finite=(outputs[0]-outputs[1])/(2*shift)
            checks.append({'step':step+1,'input_kind':source,'agent_index':int(agent),'input_slot':int(slot),
                'coordinate':'xy'[coordinate],'shift_m':shift,
                'gradient_vector_cm_per_cm':expected.tolist(),'finite_vector_cm_per_cm':finite.tolist(),
                'relative_vector_error':float(np.linalg.norm(finite-expected)/max(np.linalg.norm(expected),1e-12))})
    return checks


def compute(edge_dir, output_dir, device='cpu', num_threads=4):
    edge, output = Path(edge_dir).resolve(), Path(output_dir).resolve()
    scene, results, origin = load_bundle(edge/'step_influence.npz')
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(num_threads)
    valid = np.isfinite(scene['past']).all(-1)
    clean = np.where(valid[...,None],scene['past'],0.)
    inputs = torch.as_tensor(clean,dtype=torch.float32,device=device)[None]
    flags = torch.as_tensor(valid,device=device)[None]
    mask = torch.as_tensor(scene['context'],device=device)[None]
    manifest = {'source_edge_dir':str(edge),'source_edge_npz_sha256':digest(edge/'step_influence.npz'),
                'status':'running','models':{}}
    for key in ('gru','spdiff'):
        folder=output/key
        folder.mkdir(exist_ok=True)
        path=Path(origin['checkpoints'][key])
        if key=='gru':
            from spdiff_baseline.compare import load_gru_checkpoint
            model,payload,_=load_gru_checkpoint(path,device)
        else:
            from spdiff_baseline.common import load_checkpoint
            model,payload=load_checkpoint(path,device)
        model.eval().requires_grad_(False)
        start=time.perf_counter()
        leaf=inputs.clone().requires_grad_(True)
        arrays=native_jacobians(model,key,leaf,flags,mask,scene['target'],horizon=scene['horizon'],
            seed=origin['sampling']['seed'],num_samples=origin['sampling']['num_samples'],
            fixed_index=origin['fixed_index'],sampling_steps=origin['sampling']['sampling_steps'],
            progress=lambda s,n:print(f'{key}: {s}/{n}',flush=True))
        difference=np.abs(arrays['a_predicted'][0]-results[key]['predictions'])
        maximum=float(difference.max())
        if maximum>1e-5:
            raise ValueError(f'{key}: native path differs from stored edge baseline by {maximum:g} m')
        arrays.update(past=clean,past_valid=valid,context=scene['context'],future=scene['future'],
                      future_valid=scene['future_valid'],agent_ids=scene['agent_ids'],modes=np.array([0]))
        target=scene['target']
        replay=arrays.pop('_replay')
        checks=finite_checks(model,key,leaf,flags,mask,scene['target'],arrays,replay,
                             sampling_steps=origin['sampling']['sampling_steps'])
        invalid_max=0.
        # Check masked slots explicitly rather than flattening person/time axes.
        for agent,slot in np.argwhere(~valid):
            invalid_max=max(invalid_max,float(np.abs(arrays['a_jacobian_movement'][:,:,:,agent,slot]).max()))
        if invalid_max!=0:
            raise ValueError(f'{key}: invalid input has nonzero gradient {invalid_max:g}')
        later_max=0.
        for step in range(scene['horizon']):
            later=arrays['a_jacobian_movement'][:,step,:,:,clean.shape[1]+step:]
            if later.size:later_max=max(later_max,float(np.abs(later).max()))
        info={'variants':['a'],'split':origin['split'],'scene_index':origin['scene_index'],
              'recording_name':origin['recording'],'start_frame':origin['start_frame'],
              'target_index':target,'target_agent_id':origin['target_agent_id'],
              'dt':scene['dt'],'past_frames':clean.shape[1],'future_frames':scene['horizon'],
              'seed':origin['seed'],'scene_seed':origin['sampling']['seed'],'fixed_index':0,'modes':[0],
              'checkpoint':str(path),'checkpoint_sha256':digest(path),'model_key':key,
              'model_label':'Social-GRU' if key=='gru' else 'SPDiff',
              'checkpoint_update':int(payload['update']),'checkpoint_epoch':int(payload['epoch']),
              'sampling_steps':50 if key=='spdiff' else None,'noise_bank_samples':20 if key=='spdiff' else None,
              'correction_label':'Korrektur gegenüber Konstantgeschwindigkeit (CV-Referenz)',
              'gradient_aggregation':'fixed sample 0 only; raw-position 2x2 Jacobians',
              'protocol':'native rollout; independent predicted coordinate inputs; hidden/anchor intent retained',
              'checks':{'native_path_max_abs_difference_m':maximum,
                        'target_path_max_abs_difference_m':float(difference[target].max()),
                        'invalid_input_gradient_max_abs':invalid_max,'later_input_gradient_max_abs':later_max,
                        'fixed_sample_finite_difference_checks':checks},
              'compute_seconds':time.perf_counter()-start,
              'limitations':['The CV reference is not claimed to be an internal learned-component decomposition.',
                 'Local gradients hold other coordinate points fixed; they are not human causality.',
                 'The existing edge source has historical training-split hash overrides; exact native scene/path parity was verified.']}
        save_bundle(folder/'gradient_window.npz',arrays,info)
        manifest['models'][key]=info
        (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        print(f'{key}: saved, path difference {maximum:g} m',flush=True)
        del model,arrays
    manifest['status']='complete'
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--edge-dir',default='outputs/model_comparison/schritt_einfluss_test420_id166')
    p.add_argument('--output-dir',default='outputs/model_comparison/korridor_revision_20261105/baselines')
    p.add_argument('--device',default='cpu');p.add_argument('--num-threads',type=int,default=4)
    a=p.parse_args();compute(a.edge_dir,a.output_dir,a.device,a.num_threads)
