from .mtr_decoder import MTRDecoder
from .joint_autoregressive_decoder import JointAutoregressiveDecoder


def build_decoder(config, use_pre_norm, **kwargs):
    """Build the configured decoder without changing the legacy default."""
    name = str(config.get('NAME', 'MTRDecoder'))
    if name == 'MTRDecoder':
        # Runtime geometry belongs only to the autoregressive decoder.
        return MTRDecoder(
            config=config,
            use_pre_norm=use_pre_norm,
            use_adaln=kwargs.get('use_adaln', True),
        )
    if name in {
        'JointAutoregressiveDecoder',
        'AutoregressiveSocialDecoder',  # descriptive backwards-compatible alias
    }:
        return JointAutoregressiveDecoder(
            config=config,
            use_pre_norm=use_pre_norm,
            **kwargs,
        )
    raise ValueError(
        f"Unknown MOTION_DECODER.NAME {name!r}; expected MTRDecoder or "
        "JointAutoregressiveDecoder"
    )


__all__ = [
    'MTRDecoder',
    'JointAutoregressiveDecoder',
    'build_decoder',
]
