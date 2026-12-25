import copy
import hashlib

import numpy as np
import pytest

from model_comparison.corridor_presentation_render import fixed_native_view, validate_sources


def example(tmp_path):
    agents, past, future = 3, 2, 2
    arrays = {'past': np.zeros((agents, past, 2)), 'past_valid': np.ones((agents, past), bool),
              'future': np.ones((agents, future, 2)), 'future_valid': np.ones((agents, future), bool),
              'context': np.ones(agents, bool), 'agent_ids': np.array([10, 20, 30]), 'modes': np.array([0, 1]),
              'a_jacobian_movement': np.ones((2, future, 2, agents, past+future-1, 2)),
              'a_jacobian_inertia': np.zeros((2, future, 2, agents, past+future-1, 2)),
              'a_predicted': np.ones((2, agents, future, 2))}
    arrays['past_valid'][2, 0] = False
    arrays['a_jacobian_movement'][1] *= 10
    cp = tmp_path / 'checkpoint.pt'; cp.write_bytes(b'fixed checkpoint')
    meta = {'past_frames': past, 'future_frames': future, 'fixed_index': 1, 'target_index': 0,
            'split': 'test', 'scene_index': 2, 'target_agent_id': 10, 'start_frame': 3,
            'recording_name': 'corridor', 'scene_seed': 8, 'checkpoint': str(cp),
            'checkpoint_sha256': hashlib.sha256(cp.read_bytes()).hexdigest(), 'dt': .4, 'checks': {}}
    scene = {key: arrays[key].copy() for key in ('past', 'future', 'future_valid', 'agent_ids', 'context')}
    scene.update(target=0, dt=.4)
    scene['past'][~arrays['past_valid']] = np.nan
    results = {'moflow': {'predictions': arrays['a_predicted'][1].copy()}}
    edge = {k: meta[k] for k in ('split', 'scene_index', 'target_agent_id', 'start_frame', 'fixed_index')}
    edge.update(recording='corridor', sampling={'seed': 8}, checkpoints={'moflow': str(cp)},
                moflow_source='recomputed, fixed sample index')
    return arrays, meta, scene, results, edge


def test_fixed_sample_weight_is_not_twenty_sample_average(tmp_path):
    arrays, meta, *_ = example(tmp_path)
    _, fixed_meta, view = fixed_native_view(arrays, meta)
    # Four entries of the 2x2 Jacobian are each ten: JtJ point weight = 400.
    np.testing.assert_allclose(view.summary['correction']['weights'], 400)
    assert not view.checks
    assert fixed_meta['modes'] == [1]


def test_native_trajectory_identity_allows_masked_padding_but_rejects_another_path(tmp_path):
    args = example(tmp_path)
    audit = validate_sources(*args)
    assert audit['maximum_all_agent_path_difference_m'] == 0
    wrong = copy.deepcopy(args)
    wrong[3]['moflow']['predictions'][0, 0, 0] += .1
    with pytest.raises(ValueError, match='Native gradient trajectory differs'):
        validate_sources(*wrong)


def test_fixed_seed_and_history_masks_must_match(tmp_path):
    args = example(tmp_path)
    args[-1]['sampling']['seed'] += 1
    with pytest.raises(ValueError, match='seeds'):
        validate_sources(*args)
    args = example(tmp_path)
    args[2]['past'][2, 0] = 0
    with pytest.raises(ValueError, match='validity masks'):
        validate_sources(*args)
