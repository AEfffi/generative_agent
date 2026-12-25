from types import SimpleNamespace

import pytest

from model_comparison.direct_run import require_direct_decoder, validate_reference


def test_reference_reuse_requires_identical_full_cohort():
    reference = {'num_scenes': 373, 'subset_evaluation': False,
                 'cohort_and_data_sha256': 'same-scenes'}
    validate_reference(reference, 'same-scenes', 373)
    with pytest.raises(ValueError, match='fingerprint differs'):
        validate_reference(reference, 'different-targets', 373)
    with pytest.raises(ValueError, match='same full split'):
        validate_reference(reference, 'same-scenes', 372)
    with pytest.raises(ValueError, match='same full split'):
        validate_reference({**reference, 'subset_evaluation': True}, 'same-scenes', 373)


def test_step_decoder_cannot_be_labelled_direct():
    def cfg(name):
        return SimpleNamespace(MODEL=SimpleNamespace(MOTION_DECODER={'NAME': name}))
    require_direct_decoder(cfg('MTRDecoder'))
    with pytest.raises(ValueError, match='trained direct'):
        require_direct_decoder(cfg('JointAutoregressiveDecoder'))
