
import torch
import torch.nn as nn
from .context_encoder import build_context_encoder
from .motion_decoder import build_decoder
from .utils.common_layers import build_mlps
from einops import repeat, rearrange
from models.context_encoder.juelich_encoder import SinusoidalPosEmb


def _past_from_batch(x_data, normalize_context=False):
    """Select context scale without changing legacy checkpoint behavior."""
    if normalize_context and 'past_traj' in x_data:
        return x_data['past_traj']
    if 'past_traj_original_scale' in x_data:
        return x_data['past_traj_original_scale']
    if 'past_traj' in x_data:
        return x_data['past_traj']
    raise KeyError("x_data must contain 'past_traj' or 'past_traj_original_scale'")


def _as_valid_mask(mask, batch_size, num_agents, device, name):
    if mask is None:
        return torch.ones((batch_size, num_agents), dtype=torch.bool, device=device)
    if tuple(mask.shape) != (batch_size, num_agents):
        raise ValueError(
            f"{name} must have shape {(batch_size, num_agents)}, got {tuple(mask.shape)}"
        )
    return mask.to(device=device, dtype=torch.bool)


def _batch_masks(x_data, batch_size, num_agents, device):
    context_value = x_data.get('context_mask')
    context_mask = _as_valid_mask(
        context_value, batch_size, num_agents, device, 'context_mask'
    )

    # ``prediction_mask`` defines the agent slots for which the generative
    # model owns a future state.  It intentionally does *not* fall back to
    # ``target_mask``: targets are supervision/evaluation metadata and must
    # never change the forward graph.  With no explicit prediction mask all
    # visible context agents are predicted, preserving legacy all-agent
    # batches.
    prediction_value = x_data.get('prediction_mask')
    if prediction_value is None:
        prediction_value = context_mask
    prediction_mask = _as_valid_mask(
        prediction_value, batch_size, num_agents, device, 'prediction_mask'
    )
    if (prediction_mask & ~context_mask).any():
        raise ValueError("prediction_mask must be a subset of context_mask")

    # Validate strict-target metadata when present, but do not return or use it
    # below.  Consequently changing a valid target subset cannot alter model
    # outputs.
    target_value = x_data.get('target_mask')
    if target_value is not None:
        target_mask = _as_valid_mask(
            target_value, batch_size, num_agents, device, 'target_mask'
        )
        if (target_mask & ~context_mask).any():
            raise ValueError("target_mask must be a subset of context_mask")
        if (target_mask & ~prediction_mask).any():
            raise ValueError("target_mask must be a subset of prediction_mask")

    agent_ids = x_data.get('agent_ids')
    if agent_ids is not None and tuple(agent_ids.shape) != (batch_size, num_agents):
        raise ValueError(
            f"agent_ids must have shape {(batch_size, num_agents)}, "
            f"got {tuple(agent_ids.shape)}"
        )
    return context_mask, prediction_mask, agent_ids


def _safe_key_padding_mask(valid_mask):
    key_padding_mask = ~valid_mask
    all_masked = key_padding_mask.all(dim=-1)
    if all_masked.any():
        key_padding_mask = key_padding_mask.clone()
        key_padding_mask[all_masked, 0] = False
    return key_padding_mask


def _decoder_runtime_kwargs(config, model_config):
    """Geometry needed only by the step-wise decoder.

    The legacy MTR builder discards these keywords, keeping old configs and
    checkpoints on their existing path.
    """
    return {
        'future_frames': int(
            config.get(
                'future_frames',
                int(model_config.MODEL_OUT_DIM) // 2,
            )
        ),
        'target_dt': float(config.get('target_dt', config.get('dt', 1.0))),
        'data_norm': config.get('data_norm', 'original'),
        'fut_traj_min': config.get('fut_traj_min', None),
        'fut_traj_max': config.get('fut_traj_max', None),
        # Read only by MOTION_DECODER.USE_SCENE_CENTER: false (MoFlow v2).
        'past_traj_min': config.get('past_traj_min', None),
        'past_traj_max': config.get('past_traj_max', None),
    }


def _metric_initial_state(x_data, batch_size, num_agents, device, dtype):
    """Read the last valid metric anchor and velocity from the causal past."""
    past = x_data.get('past_traj_original_scale')
    if past is None:
        raise KeyError(
            "JointAutoregressiveDecoder requires "
            "x_data['past_traj_original_scale'] for metric rollout"
        )
    if past.ndim != 4 or tuple(past.shape[:2]) != (batch_size, num_agents):
        raise ValueError(
            "past_traj_original_scale must have shape [B,A,P,6], got "
            f"{tuple(past.shape)}"
        )
    if past.shape[-1] < 6:
        raise ValueError(
            "past_traj_original_scale must contain absolute xy, relative xy, "
            "and velocity xy"
        )
    past = torch.nan_to_num(past.to(device=device, dtype=dtype))
    past_steps = past.shape[2]
    valid = x_data.get('past_valid_mask')
    if valid is None:
        last_index = torch.full(
            (batch_size, num_agents),
            past_steps - 1,
            dtype=torch.long,
            device=device,
        )
        has_valid = torch.ones(
            (batch_size, num_agents), dtype=torch.bool, device=device
        )
    else:
        valid = torch.as_tensor(valid, dtype=torch.bool, device=device)
        expected = (batch_size, num_agents, past_steps)
        if tuple(valid.shape) != expected:
            raise ValueError(
                f"past_valid_mask must have shape {expected}, got "
                f"{tuple(valid.shape)}"
            )
        indices = torch.arange(past_steps, device=device).view(1, 1, -1)
        last_index = torch.where(valid, indices, -1).amax(dim=-1)
        has_valid = last_index >= 0
        last_index = last_index.clamp_min(0)

    gather_index = last_index[..., None, None].expand(
        batch_size, num_agents, 1, past.shape[-1]
    )
    last_state = past.gather(2, gather_index).squeeze(2)
    last_state = last_state.masked_fill(~has_valid[..., None], 0)
    return last_state[..., :2], last_state[..., 4:6]


class JuelichMotionTransformer(nn.Module):
    def __init__(self, model_config, logger, config):
        super().__init__()
        self.model_cfg = model_config
        self.dim = self.model_cfg.CONTEXT_ENCODER.D_MODEL
        self.config = config

        use_pre_norm = self.model_cfg.get('USE_PRE_NORM', False)

        assert not use_pre_norm, "Pre-norm is not supported in this model"

        self.context_encoder = build_context_encoder(self.model_cfg.CONTEXT_ENCODER, use_pre_norm)

        ### serves the purpose of positional encoding
        self.motion_query_embedding = nn.Embedding(self.model_cfg.NUM_PROPOSED_QUERY, self.dim)
        self.use_agent_order_embedding = bool(
            self.model_cfg.get(
                'USE_AGENT_ORDER_EMBEDDING',
                self.model_cfg.CONTEXT_ENCODER.get(
                    'USE_AGENT_ORDER_EMBEDDING', False
                ),
            )
        )
        # Retained for legacy checkpoints, but disabled by default because
        # padded list order is not a semantic agent identity.
        self.agent_order_embedding = nn.Embedding(
            max(1, int(self.model_cfg.CONTEXT_ENCODER.get('AGENTS', 1))),
            self.dim,
        )
        self.post_pe_cat_mlp = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.LayerNorm(self.dim),
            nn.ReLU(),
            nn.Linear(self.dim, self.dim),
        )

        time_dim = self.dim * 1
        sinu_pos_emb = SinusoidalPosEmb(self.dim, theta = 10000)

        self.time_mlp = nn.Sequential(
            sinu_pos_emb,
            nn.Linear(self.dim, time_dim),
            nn.ReLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.noisy_y_mlp = nn.Sequential(
            nn.Linear(self.model_cfg.MODEL_OUT_DIM, self.dim),
            nn.ReLU(),
            nn.Linear(self.dim, self.dim),
            nn.ReLU(),
            nn.Linear(self.dim, self.dim),
        )

        dropout_ = self.model_cfg.MOTION_DECODER.DROPOUT_OF_ATTN
        self.noisy_y_attn_k = nn.TransformerEncoderLayer(d_model=self.dim, nhead=4, dim_feedforward=self.dim * 4, dropout=dropout_, batch_first=True)
        self.noisy_y_attn_a = nn.TransformerEncoderLayer(d_model=self.dim, nhead=4, dim_feedforward=self.dim * 4, dropout=dropout_, batch_first=True)

        dim_decoder = self.model_cfg.MOTION_DECODER.D_MODEL
        self.init_emb_fusion_mlp = nn.Sequential(
            nn.Linear(self.dim + time_dim + self.dim, self.dim),
            nn.LayerNorm(self.dim),
            nn.ReLU(),
            nn.Linear(self.dim, dim_decoder),
        )
        
        self.readout_mlp = nn.Sequential(
            nn.Linear(dim_decoder, dim_decoder),
            nn.ReLU(),
            nn.Linear(dim_decoder, self.model_cfg.MODEL_OUT_DIM),
        )

        self.motion_decoder = build_decoder(
            self.model_cfg.MOTION_DECODER,
            use_pre_norm,
            **_decoder_runtime_kwargs(self.config, self.model_cfg),
        )

        self.reg_head = build_mlps(c_in=self.dim, mlp_channels=self.model_cfg.REGRESSION_MLPS, ret_before_act=True, without_norm=True)
        self.cls_head = build_mlps(c_in=dim_decoder, mlp_channels=self.model_cfg.CLASSIFICATION_MLPS, ret_before_act=True, without_norm=True)

        # print out the number of parameters
        params_encoder = sum(p.numel() for p in self.context_encoder.parameters())
        params_decoder = sum(p.numel() for p in self.motion_decoder.parameters())
        params_total = sum(p.numel() for p in self.parameters())
        params_other = params_total - params_encoder - params_decoder
        logger.info("Total parameters: {:,}, Encoder: {:,}, Decoder: {:,}, Other: {:,}".format(params_total, params_encoder, params_decoder, params_other))

    def forward(self, y, time, x_data):
        """
        y: noisy vector
        time: denoising time step
        x_data: data dict 
        """
        assert y.shape[-1] == self.model_cfg.MODEL_OUT_DIM, 'y shape is not correct'
        device = y.device
        B, K, A, _ = y.shape

        ### context encoder
        normalize_context = bool(
            self.config.get(
                'normalize_context',
                self.config.get('NORMALIZE_CONTEXT', False),
            )
        )
        past_traj = _past_from_batch(
            x_data, normalize_context=normalize_context
        )
        if tuple(past_traj.shape[:2]) != (B, A):
            raise ValueError(
                "past trajectory and noisy future must agree on [B, A], got "
                f"{tuple(past_traj.shape[:2])} and {(B, A)}"
            )
        context_mask, prediction_mask, agent_ids = _batch_masks(
            x_data, B, A, device
        )
        prediction_mask_4d = prediction_mask[:, None, :, None]

        encoder_out = self.context_encoder(
            past_traj,
            context_mask=context_mask,
            agent_ids=agent_ids,
            past_valid_mask=x_data.get('past_valid_mask'),
        )  # [B, A, D]
        encoder_out_batch = repeat(
            encoder_out, 'b a d -> b k a d', k=K
        )  # [B, K, A, D]
        encoder_out_batch = encoder_out_batch.masked_fill(
            ~prediction_mask_4d, 0
        )

        ### init embeddings
        y = y.masked_fill(~prediction_mask_4d, 0)
        y_emb = self.noisy_y_mlp(y)  # [B, K, A, D]
        y_emb = y_emb.masked_fill(~prediction_mask_4d, 0)

        time_ = time
        if self.config.denoising_method == 'fm':
            time = time * 1000.0  # flow matching time upscaling

        t_emb = self.time_mlp(time)  # [B, D]
        t_emb_batch = repeat(
            t_emb, 'b d -> b k a d', k=K, a=A
        )  # [B, K, A, D]

        k_pe = self.motion_query_embedding(
            torch.arange(K, device=device)
        )  # [K, D]
        k_pe_batch = repeat(
            k_pe, 'k d -> b k a d', b=B, a=A
        )  # [B, K, A, D]

        a_pe = torch.zeros((A, self.dim), device=device, dtype=y_emb.dtype)
        if self.use_agent_order_embedding:
            learned_count = min(A, self.agent_order_embedding.num_embeddings)
            a_pe[:learned_count] = self.agent_order_embedding(
                torch.arange(learned_count, device=device)
            )
        a_pe_batch = repeat(
            a_pe, 'a d -> b k a d', b=B, k=K
        )  # [B, K, A, D]

        y_emb = y_emb + k_pe_batch + a_pe_batch
        y_emb = y_emb.masked_fill(~prediction_mask_4d, 0)
        y_emb_k = rearrange(y_emb, 'b k a d -> (b a) k d')
        y_emb_k = self.noisy_y_attn_k(y_emb_k)
        y_emb = rearrange(y_emb_k, '(b a) k d -> b k a d', b=B, a=A)
        y_emb = y_emb.masked_fill(~prediction_mask_4d, 0)

        y_emb_a = rearrange(y_emb, 'b k a d -> (b k) a d')
        prediction_valid_bk = (
            prediction_mask[:, None, :].expand(B, K, A).reshape(B * K, A)
        )
        y_emb_a = self.noisy_y_attn_a(
            y_emb_a,
            src_key_padding_mask=_safe_key_padding_mask(prediction_valid_bk),
        )
        y_emb = rearrange(y_emb_a, '(b k) a d -> b k a d', b=B, k=K)
        y_emb = y_emb.masked_fill(~prediction_mask_4d, 0)

        if self.training and self.config.get('drop_method', None) == 'emb':
            assert self.config.get('drop_logi_k', None) is not None and self.config.get('drop_logi_m', None) is not None
            m, k = self.config.drop_logi_m, self.config.drop_logi_k
            p_m = 1 / (1 + torch.exp(-k * (time_ - m)))
            p_m = p_m[:, None, None, None]	
            y_emb = y_emb.masked_fill(torch.rand_like(p_m) < p_m, 0.)


        ### send to motion decoder
        emb_fusion = self.init_emb_fusion_mlp(
            torch.cat((encoder_out_batch, y_emb, t_emb_batch), dim=-1)
        )  # [B, K, A, D]
        query_token = self.post_pe_cat_mlp(
            emb_fusion + k_pe_batch + a_pe_batch
        )  # [B, K, A, D]
        query_token = query_token.masked_fill(~prediction_mask_4d, 0)
        if getattr(self.motion_decoder, 'is_autoregressive', False):
            anchor_abs, initial_velocity = _metric_initial_state(
                x_data, B, A, device, query_token.dtype
            )
            trajectory, readout_token = self.motion_decoder(
                query_token,
                t_emb,
                prediction_mask=prediction_mask,
                anchor_abs=anchor_abs,
                initial_velocity=initial_velocity,
                social_edge_mask=x_data.get('social_edge_mask'),
            )
            denoiser_x = rearrange(
                trajectory, 'b k a f d -> b k a (f d)'
            )
        else:
            readout_token = self.motion_decoder(
                query_token, t_emb, prediction_mask=prediction_mask
            )  # [B, K, A, D]
            denoiser_x = self.reg_head(readout_token)  # [B,K,A,F*D]

        ### readout layers
        denoiser_cls = self.cls_head(readout_token).squeeze(-1)  # [B, K, A]
        denoiser_x = denoiser_x.masked_fill(~prediction_mask_4d, 0)
        denoiser_cls = denoiser_cls.masked_fill(
            ~prediction_mask[:, None, :], 0
        )

        return denoiser_x, denoiser_cls


class JuelichIMLETransformer(nn.Module):
    def __init__(self, model_config, logger, config):
        super().__init__()
        self.model_cfg = model_config
        self.dim = self.model_cfg.CONTEXT_ENCODER.D_MODEL
        self.cfg = config

        self.objective = self.cfg.objective
        # Opt-in (Student v2): an own noise vector for each of the K futures
        # of a candidate. Default: one vector shared by all K, as before.
        # No new parameters, so the state_dict keys stay the same.
        self.per_mode_noise = bool(self.model_cfg.get('PER_MODE_NOISE', False))

        use_pre_norm = self.model_cfg.get('USE_PRE_NORM', False)

        assert not use_pre_norm, "Pre-norm is not supported in this model"

        self.context_encoder = build_context_encoder(self.model_cfg.CONTEXT_ENCODER, use_pre_norm)

        ### serves the purpose of positional encoding
        if self.objective == 'set':
            self.motion_query_embedding = nn.Embedding(self.model_cfg.NUM_PROPOSED_QUERY, self.dim)

        # Kept only so legacy checkpoints still load. IMLE generation is
        # permutation-equivariant and never consumes padded list order.
        self.agent_order_embedding = nn.Embedding(
            max(1, int(self.model_cfg.CONTEXT_ENCODER.get('AGENTS', 1))),
            self.dim,
        )
        
        self.noisy_vec_mlp = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.ReLU(),
            nn.Linear(self.dim, self.dim)
        )

        self.pe_mlp = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.ReLU(),
            nn.Linear(self.dim, self.dim),
        )

        dim_decoder = self.model_cfg.MOTION_DECODER.D_MODEL
        self.init_emb_fusion_mlp = nn.Sequential(
            nn.Linear(self.dim + self.dim, self.dim),
            nn.LayerNorm(self.dim),
            nn.ReLU(),
            nn.Linear(self.dim, dim_decoder),
        )
        
        self.readout_mlp = nn.Sequential(
            nn.Linear(dim_decoder, dim_decoder),
            nn.ReLU(),
            nn.Linear(dim_decoder, self.model_cfg.MODEL_OUT_DIM),
        )

        self.motion_decoder = build_decoder(
            self.model_cfg.MOTION_DECODER,
            use_pre_norm,
            use_adaln=False,
            **_decoder_runtime_kwargs(self.cfg, self.model_cfg),
        )

        self.reg_head = build_mlps(c_in=self.dim, mlp_channels=self.model_cfg.REGRESSION_MLPS, ret_before_act=True, without_norm=True)

        # print out the number of parameters
        params_encoder = sum(p.numel() for p in self.context_encoder.parameters())
        params_decoder = sum(p.numel() for p in self.motion_decoder.parameters())
        params_total = sum(p.numel() for p in self.parameters())
        params_other = params_total - params_encoder - params_decoder
        logger.info("Total parameters: {:,}, Encoder: {:,}, Decoder: {:,}, Other: {:,}".format(params_total, params_encoder, params_decoder, params_other))


    def forward(self, x_data, num_to_gen=None):
        normalize_context = bool(
            self.cfg.get(
                'normalize_context',
                self.cfg.get('NORMALIZE_CONTEXT', False),
            )
        )
        past_traj = _past_from_batch(
            x_data, normalize_context=normalize_context
        )
        device = past_traj.device
        B, A, T, _ = past_traj.shape
        context_mask, prediction_mask, agent_ids = _batch_masks(
            x_data, B, A, device
        )
        prediction_mask_5d = prediction_mask[:, None, None, :, None]
        K = self.cfg.denoising_head_preds
        D = self.dim

        if self.training:
            M = self.cfg.num_to_gen
        else:
            M = num_to_gen

        # context encoder
        encoder_out = self.context_encoder(
            past_traj,
            context_mask=context_mask,
            agent_ids=agent_ids,
            past_valid_mask=x_data.get('past_valid_mask'),
        )  # [B, A, D]

        # init noise embeddings
        if self.per_mode_noise:
            # Exactly one randn call: explain runs replace torch.randn and
            # expect one draw per prediction. Independent across the K futures.
            noise = torch.randn((B, M, K * D), device=device).view(B, M, K, D)  # [B, M, K, D]
        else:
            noise = torch.randn((B, M, D), device=device)       # [B, M, D]
        noise_emb = self.noisy_vec_mlp(noise)  	            # [B, M, D] or [B, M, K, D]


        if self.cfg.objective == 'set':
            encoder_out_batch = repeat(
                encoder_out, 'b a d -> b m k a d', m=M, k=K
            )  # [B, M, K, A, D]
            encoder_out_batch = encoder_out_batch.masked_fill(
                ~prediction_mask_5d, 0
            )

            k_pe = self.motion_query_embedding(torch.arange(K, device=device))	            # [K, D]
            k_pe_batch = repeat(k_pe, 'k d -> b m k a d', b=B, m=M, a=A)	                # [B, M, K, A, D]

            a_pe = torch.zeros(
                (A, self.dim), device=device, dtype=encoder_out.dtype
            )
            a_pe_batch = repeat(a_pe, 'a d -> b m k a d', b=B, m=M, k=K)	                # [B, M, K, A, D]

            if self.per_mode_noise:
                noise_emb_batch = repeat(noise_emb, 'b m k d -> b m k a d', a=A)	        # [B, M, K, A, D]
            else:
                noise_emb_batch = repeat(noise_emb, 'b m d -> b m k a d', k=K, a=A)	        # [B, M, K, A, D]
            noise_emb_batch = noise_emb_batch.masked_fill(
                ~prediction_mask_5d, 0
            )
        elif self.cfg.objective == 'single':
            raise NotImplementedError
        else:
            raise NotImplementedError

        # send to motion decoder
        emb_fusion = self.init_emb_fusion_mlp(torch.cat((encoder_out_batch, noise_emb_batch), dim=-1))	 	# [B, M, K, A, D]
        query_token = self.pe_mlp(emb_fusion + k_pe_batch + a_pe_batch) 					                # [B, M, K, A, D]
        query_token = query_token.masked_fill(~prediction_mask_5d, 0)

        if self.cfg.objective == 'set':
            query_token = rearrange(query_token, 'b m k a d -> (b m) k a d')
            decoder_prediction_mask = repeat(
                prediction_mask, 'b a -> (b m) a', m=M
            )
            if getattr(self.motion_decoder, 'is_autoregressive', False):
                anchor_abs, initial_velocity = _metric_initial_state(
                    x_data, B, A, device, query_token.dtype
                )
                decoder_anchor_abs = repeat(
                    anchor_abs, 'b a d -> (b m) a d', m=M
                )
                decoder_initial_velocity = repeat(
                    initial_velocity, 'b a d -> (b m) a d', m=M
                )
                social_edge_mask = x_data.get('social_edge_mask')
                decoder_social_edge_mask = (
                    None
                    if social_edge_mask is None
                    else social_edge_mask.to(
                        device=device, dtype=torch.bool
                    ).repeat_interleave(
                        M,
                        dim=0,
                    )
                )
                trajectory, readout_token = self.motion_decoder(
                    query_token,
                    prediction_mask=decoder_prediction_mask,
                    anchor_abs=decoder_anchor_abs,
                    initial_velocity=decoder_initial_velocity,
                    social_edge_mask=decoder_social_edge_mask,
                )
                trajectory = rearrange(
                    trajectory,
                    '(b m) k a f d -> b m k a f d',
                    b=B,
                    m=M,
                )
                denoiser_x = rearrange(
                    trajectory, 'b m k a f d -> b m k a (f d)'
                )
            else:
                readout_token = self.motion_decoder(
                    query_token, prediction_mask=decoder_prediction_mask
                )
                readout_token = rearrange(
                    readout_token,
                    '(b m) k a d -> b m k a d',
                    b=B,
                    m=M,
                )
                denoiser_x = self.reg_head(readout_token)
        elif self.cfg.objective == 'single':
            raise NotImplementedError
        else:
            raise NotImplementedError

        # Preserve the public [B,M,K,A,F*D] contract for IMLE trainers/cache.
        denoiser_x = denoiser_x.masked_fill(~prediction_mask_5d, 0)

        return denoiser_x
