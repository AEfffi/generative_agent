import torch
import torch.nn as nn


from models.utils import polyline_encoder
from einops import rearrange
import math


def _as_valid_mask(mask, batch_size, num_agents, device, name):
    """Return a boolean ``True = valid`` mask with a checked shape."""
    if mask is None:
        return torch.ones((batch_size, num_agents), dtype=torch.bool, device=device)
    if tuple(mask.shape) != (batch_size, num_agents):
        raise ValueError(
            f"{name} must have shape {(batch_size, num_agents)}, got {tuple(mask.shape)}"
        )
    return mask.to(device=device, dtype=torch.bool)


def _safe_key_padding_mask(valid_mask):
    """Convert a validity mask for PyTorch attention without all-masked rows."""
    key_padding_mask = ~valid_mask
    all_masked = key_padding_mask.all(dim=-1)
    if all_masked.any():
        key_padding_mask = key_padding_mask.clone()
        key_padding_mask[all_masked, 0] = False
    return key_padding_mask


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim, theta = 10000):
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(self.theta) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class SocialTransformer(nn.Module):
    def __init__(self, in_dim=48, hidden_dim=256, out_dim=128):
        super(SocialTransformer, self).__init__()
        self.in_dim = int(in_dim)
        self.missing_value = -2.0
        self.encode_past = nn.Linear(self.in_dim, hidden_dim, bias=False)
        self.layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=2, dim_feedforward=hidden_dim, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(self.layer, num_layers=2)
        self.mlp_out = nn.Linear(hidden_dim, out_dim)

    def forward(
        self,
        past_traj,
        context_mask=None,
        past_valid_mask=None,
    ):
        """
        @param past_traj: [B, A, P, D]
        @param context_mask: [B, A], True for a real context token, or None
        @param past_valid_mask: [B, A, P], True for an observed past step.
            Missing steps are represented explicitly by a fixed sentinel after
            their input values have been cleared. None means every past step.
        """
        B, A, P, D = past_traj.shape
        if A == 0:
            raise ValueError("past_traj must contain at least one padded agent slot")
        if P * D != self.in_dim:
            raise ValueError(
                "past_traj feature shape does not match the configured "
                f"PAST_FRAMES * NUM_INPUT_CONTEXT = {self.in_dim}; "
                f"got P={P}, D={D} ({P * D})"
            )
        context_mask = _as_valid_mask(
            context_mask, B, A, past_traj.device, "context_mask"
        )
        has_past_mask = past_valid_mask is not None
        if past_valid_mask is None:
            past_valid_mask = torch.ones(
                (B, A, P), dtype=torch.bool, device=past_traj.device
            )
        elif tuple(past_valid_mask.shape) != (B, A, P):
            raise ValueError(
                "past_valid_mask must have shape "
                f"{(B, A, P)}, got {tuple(past_valid_mask.shape)}"
            )
        else:
            past_valid_mask = past_valid_mask.to(
                device=past_traj.device, dtype=torch.bool
            )
        past_valid_mask = past_valid_mask & context_mask.unsqueeze(-1)

        # First eliminate arbitrary/NaN values from unobserved timesteps.
        past_traj = past_traj.masked_fill(
            ~past_valid_mask.unsqueeze(-1), 0
        )
        if has_past_mask:
            # The new normalized interface keeps valid features in [-1, 1].
            # -2 is therefore an explicit, parameter-free missingness signal.
            # Padded agents stay zero because they are not context tokens.
            missing_steps = (
                context_mask.unsqueeze(-1) & ~past_valid_mask
            )
            past_traj = past_traj.masked_fill(
                missing_steps.unsqueeze(-1), self.missing_value
            )

        past_traj = rearrange(past_traj, 'b a p d -> b a (p d)')
        h_feat = self.encode_past(past_traj)    # [B, A, D]
        h_feat = h_feat.masked_fill(~context_mask.unsqueeze(-1), 0)

        h_feat_ = self.transformer_encoder(
            h_feat,
            src_key_padding_mask=_safe_key_padding_mask(context_mask),
        )

        h_feat = h_feat + h_feat_
        h_feat = self.mlp_out(h_feat)           # [B, A, D]
        h_feat = h_feat.masked_fill(~context_mask.unsqueeze(-1), 0)

        return h_feat
    

class JuelichEncoder(nn.Module):
    def __init__(self, config, use_pre_norm):
        super().__init__()
        self.model_cfg = config
        dim = self.model_cfg.D_MODEL
        
        ### build social encoder
        past_frames = int(self.model_cfg.get('PAST_FRAMES', 8))
        num_input_context = int(
            self.model_cfg.get('NUM_INPUT_CONTEXT', 6)
        )
        self.agent_social_encoder = SocialTransformer(
            in_dim=past_frames * num_input_context,
            hidden_dim=256,
            out_dim=dim,
        )
        
        # Positional encoding
        self.pos_encoding = nn.Sequential(
                SinusoidalPosEmb(dim, theta = 10000),
                nn.Linear(dim, dim),
                nn.ReLU(),
                nn.Linear(dim, dim)
            )
        # Kept in the state dict for old checkpoints, but disabled by default:
        # agent order is not a semantic property and prevents permutation
        # equivariance. Dynamic batches therefore do not depend on AGENTS.
        self.use_agent_order_embedding = bool(
            self.model_cfg.get('USE_AGENT_ORDER_EMBEDDING', False)
        )
        self.agent_query_embedding = nn.Embedding(
            max(1, int(self.model_cfg.get('AGENTS', 1))), dim
        )
        self.mlp_pe = nn.Sequential(
            nn.Linear(2*dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )
        # build transformer encoder layers
        self.layer = nn.TransformerEncoderLayer(d_model=dim, 
                                                dropout=self.model_cfg.get('DROPOUT_OF_ATTN', 0.1),
                                                nhead=self.model_cfg.NUM_ATTN_HEAD, 
                                                dim_feedforward=dim * 4, 
                                                norm_first=use_pre_norm,
                                                batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(self.layer, num_layers=self.model_cfg.NUM_ATTN_LAYERS)
        self.num_out_channels = dim
        
    ### polyline encoder MLP PointNet [B, A, D]
    def build_polyline_encoder(self, in_channels, hidden_dim, num_layers, num_pre_layers=1, out_channels=None):
        ret_polyline_encoder = polyline_encoder.PointNetPolylineEncoder(
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_pre_layers=num_pre_layers,
            out_channels=out_channels
        )
        return ret_polyline_encoder
    

    def forward(
        self,
        past_traj,
        context_mask=None,
        agent_ids=None,
        past_valid_mask=None,
    ):
        """
        Args:
            past_traj: [Batch size, Number of agents, Number of time frames, 6]
            context_mask: [B, A], True for real context agents. None means all.
            agent_ids: accepted as metadata, but deliberately not embedded.
            past_valid_mask: [B, A, P], True for observed past timesteps.
        """
        
        B, A, P, D = past_traj.shape
        context_mask = _as_valid_mask(
            context_mask, B, A, past_traj.device, "context_mask"
        )
        if agent_ids is not None and tuple(agent_ids.shape) != (B, A):
            raise ValueError(
                f"agent_ids must have shape {(B, A)}, got {tuple(agent_ids.shape)}"
            )
        agent_feature = self.agent_social_encoder(
            past_traj,
            context_mask=context_mask,
            past_valid_mask=past_valid_mask,
        )  # [B, A, D]

        if self.use_agent_order_embedding:
            order = torch.arange(A, device=past_traj.device)
            pos_encoding = self.pos_encoding(order)  # [A, D]
            # Legacy learned embeddings only exist for the configured number
            # of agents. Extra dynamic slots still receive sinusoidal order
            # features instead of imposing a hard A <= AGENTS limit.
            agent_query = torch.zeros_like(pos_encoding)
            learned_count = min(A, self.agent_query_embedding.num_embeddings)
            agent_query[:learned_count] = self.agent_query_embedding(
                order[:learned_count]
            )
            pos_encoding = self.mlp_pe(
                torch.cat([agent_query, pos_encoding], dim=-1)
            )
            agent_feature = agent_feature + pos_encoding.unsqueeze(0)

        agent_feature = agent_feature.masked_fill(
            ~context_mask.unsqueeze(-1), 0
        )
        encoder_out = self.transformer_encoder(
            agent_feature,
            src_key_padding_mask=_safe_key_padding_mask(context_mask),
        )
        encoder_out = encoder_out.masked_fill(~context_mask.unsqueeze(-1), 0)
        
        return encoder_out
