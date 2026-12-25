import copy
import torch
import torch.nn as nn
from einops import rearrange


def _as_prediction_mask(mask, batch_size, num_agents, device):
    if mask is None:
        return torch.ones((batch_size, num_agents), dtype=torch.bool, device=device)
    if tuple(mask.shape) != (batch_size, num_agents):
        raise ValueError(
            f"prediction_mask must have shape {(batch_size, num_agents)}, "
            f"got {tuple(mask.shape)}"
        )
    return mask.to(device=device, dtype=torch.bool)


def _safe_key_padding_mask(valid_mask):
    key_padding_mask = ~valid_mask
    all_masked = key_padding_mask.all(dim=-1)
    if all_masked.any():
        key_padding_mask = key_padding_mask.clone()
        key_padding_mask[all_masked, 0] = False
    return key_padding_mask



def modulate(x, shift, scale):
    if len(x.shape) == 3 and len(shift.shape) == 2:
        # [B, K, D] + [B, D]
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
    elif len(x.shape) == len(shift.shape) == 3:
        # [B, K, D] + [B, K, D]
        return x * (1 + scale) + shift
    elif len(x.shape) == 4 and len(shift.shape) == 2:
        # [B, K, A, D] + [B, D]
        return x * (1 + scale.unsqueeze(1).unsqueeze(1)) + shift.unsqueeze(1).unsqueeze(1)
    elif len(x.shape) == len(shift.shape) == 4:
        # [B, K, A, D] + [B, K, A, D]
        return x * (1 + scale) + shift
    else:
        raise ValueError("Invalid shapes to modulate")
    

class MTRDecoder(nn.Module):
    def __init__(self, config, use_pre_norm, use_adaln=True):
        super().__init__()
        self.num_blocks = config.get('NUM_DECODER_BLOCKS', 2)
        self.self_attn_K = nn.ModuleList([])
        self.self_attn_A = nn.ModuleList([])
        template_encoder = nn.TransformerEncoderLayer(d_model=config.D_MODEL, 
                                                      dropout=config.get('DROPOUT_OF_ATTN', 0.1),
                                                      nhead=config.NUM_ATTN_HEAD, 
                                                      dim_feedforward=config.D_MODEL * 4, 
                                                      norm_first=use_pre_norm,
                                                      batch_first=True)
        self.use_adaln = use_adaln

        if use_adaln:
            template_adaln = nn.Sequential(nn.SiLU(),
                                        nn.Linear(config.D_MODEL, 2 * config.D_MODEL, bias=True))
            
            self.t_adaLN = nn.ModuleList([])

        for _ in range(self.num_blocks):
            self.self_attn_K.append(copy.deepcopy(template_encoder))
            self.self_attn_A.append(copy.deepcopy(template_encoder))

            if use_adaln:
                self.t_adaLN.append(copy.deepcopy(template_adaln))

                # zero initialization parameters of adaln
                nn.init.constant_(self.t_adaLN[-1][-1].weight, 0)
                nn.init.constant_(self.t_adaLN[-1][-1].bias, 0)

        
    def forward(
        self,
        query_token,
        time_emb=None,
        prediction_mask=None,
    ):
        """
        @param query_token: [B, K, A, D]
        @param time_emb: [B, D]
        @param prediction_mask: [B, A], True for generated agent slots
        """
        B, K, A = query_token.shape[:3]
        if A == 0:
            raise ValueError("query_token must contain at least one padded agent slot")
        prediction_mask = _as_prediction_mask(
            prediction_mask, B, A, query_token.device
        )
        prediction_mask_4d = prediction_mask[:, None, :, None]
        prediction_valid_bk = (
            prediction_mask[:, None, :].expand(B, K, A).reshape(B * K, A)
        )
        prediction_padding_bk = _safe_key_padding_mask(prediction_valid_bk)
        cur_query = query_token
        
        for i in range(self.num_blocks):
            if self.use_adaln:
                # time modulation
                shift, scale = self.t_adaLN[i](time_emb).chunk(2, dim=-1)
                cur_query = modulate(cur_query, shift, scale)       # [B, K, A, D]
            cur_query = cur_query.masked_fill(~prediction_mask_4d, 0)

            # K-to-K self-attention
            # Use the previous block's output. The old implementation reset to
            # query_token here, silently discarding all earlier decoder blocks
            # (and the AdaLN modulation above).
            cur_query = rearrange(cur_query, 'b k a d -> (b a) k d')
            cur_query = self.self_attn_K[i](cur_query)

            # A-to-A self-attention
            cur_query = rearrange(cur_query, '(b a) k d -> (b k) a d', b=B)
            cur_query = self.self_attn_A[i](
                cur_query,
                src_key_padding_mask=prediction_padding_bk,
            )

            # reshape
            cur_query = rearrange(cur_query, '(b k) a d -> b k a d', b=B)
            cur_query = cur_query.masked_fill(~prediction_mask_4d, 0)

        return cur_query
    
