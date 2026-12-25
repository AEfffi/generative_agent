from .juelich_encoder import JuelichEncoder


def build_context_encoder(config, use_pre_norm):
    return JuelichEncoder(config=config, use_pre_norm=use_pre_norm)
