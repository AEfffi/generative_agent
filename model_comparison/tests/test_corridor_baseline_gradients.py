import numpy as np
import pytest
import torch

from model_comparison.corridor_baseline_gradients import native_jacobians, shifted_response
from simple_social_step.model import SocialGRU, SocialGRUConfig
from spdiff_baseline.model import SPDiff, SPDiffConfig


def fixture(kind):
    torch.manual_seed(11)
    norm={'position_min':[-10.,-10.],'position_max':[10.,10.],
          'velocity_min':[-3.,-3.],'velocity_max':[3.,3.]}
    if kind=='gru':
        model=SocialGRU(SocialGRUConfig(hidden_dim=5,pair_hidden_dim=5,message_dim=4,pair_gate=True),norm)
        torch.nn.init.normal_(model.head[-1].weight,std=.1)
    else:
        model=SPDiff(SPDiffConfig(hidden_dim=5,history_dim=5,egnn_layers=1,diffusion_steps=2,
                                  train_sampling_steps=1,gradient_checkpointing=False),norm)
    model=model.double().eval().requires_grad_(False)
    pos=torch.tensor([[[[0.,0.],[.2,.01],[.4,.03],[.6,.03]],
                       [[1.,.6],[.9,.6],[.8,.6],[.7,.6]],
                       [[0.,0.],[0.,0.],[1.4,1.],[1.2,1.]]]],dtype=torch.float64,requires_grad=True)
    valid=torch.tensor([[[1,1,1,1],[1,1,1,1],[0,0,1,1]]],dtype=torch.bool)
    mask=torch.ones((1,3),dtype=torch.bool)
    return model,pos,valid,mask


@pytest.mark.parametrize('kind',['gru','spdiff'])
def test_native_hook_preserves_rollout_masks_and_causality(kind):
    model,pos,valid,mask=fixture(kind)
    a=native_jacobians(model,kind,pos,valid,mask,0,horizon=3,seed=13,num_samples=3,sampling_steps=2)
    with torch.no_grad():
        ordinary=(model.rollout(pos,valid,mask,horizon=3).positions[0] if kind=='gru' else
                  model.sample(pos,valid,mask,horizon=3,num_samples=3,seed=13,sampling_steps=2)[:,0][0])
    np.testing.assert_allclose(a['a_predicted'][0],ordinary.numpy(),atol=1e-6,rtol=0)
    assert np.max(np.abs(a['a_jacobian_movement'][:,:,:,2,:2]))==0
    assert np.max(np.abs(a['a_jacobian_movement'][:,0,:,:,4:]))==0
    assert np.max(np.abs(a['a_jacobian_movement'][:,1,:,:,5:]))==0


@pytest.mark.parametrize('kind',['gru','spdiff'])
def test_local_predicted_point_jacobian_matches_frozen_point_difference(kind):
    model,pos,valid,mask=fixture(kind)
    a=native_jacobians(model,kind,pos,valid,mask,0,horizon=3,seed=13,num_samples=3,sampling_steps=2)
    # X2 of sender1 is the latest input to movement step3. All other
    # predicted points are fixed on the original trajectory in both probes.
    step,agent,slot,coord=2,1,5,0
    eps=1e-4
    response=[shifted_response(model,kind,pos.detach(),valid,mask,0,a['_replay'],step=step,
       agent=agent,time_index=slot,coordinate=coord,offset=sign*eps,sampling_steps=2) for sign in (1,-1)]
    finite=(response[0]-response[1])/(2*eps)
    expected=a['a_jacobian_movement'][0,step,:,agent,slot,coord]
    np.testing.assert_allclose(expected,finite,atol=2e-6,rtol=2e-4)
