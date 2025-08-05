import torch
from torch import nn
import torch.nn.functional as F
from diffusers.models.attention_processor import AttnProcessor2_0, Attention
from typing import Callable, List, Optional, Tuple, Union
import math

_original_layer_norm_forward = nn.LayerNorm.forward

def _new_layer_norm_forward(self, hidden_states: torch.Tensor):
    if (
        hidden_states.device.type == 'xpu' and 
        hidden_states.dtype in (torch.float, torch.half) and
        self.weight is not None
    ):
        try:
            import bigdl_core
            hidden_size = math.prod(self.normalized_shape)
            x_2d = hidden_states.reshape(-1, hidden_size).contiguous()
            output = bigdl_core.layer_norm(x_2d, self.weight, self.bias, self.eps)
            return output.reshape(hidden_states.shape)

        except ImportError:
            return _original_layer_norm_forward(self, hidden_states)
    else:
        print(hidden_states.dtype)
        return _original_layer_norm_forward(self, hidden_states)


_original_F_sdpa = F.scaled_dot_product_attention
def chunk_scaled_dot_product_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    chunk_size=1024,
):
    if chunk_size is None or query.size(2) <= chunk_size:
        return _original_F_sdpa(
            query, key, value, attn_mask, dropout_p, is_causal, scale=scale
        )

    if scale is not None:
        return _original_F_sdpa(
            query, key, value, attn_mask, dropout_p, is_causal, scale=scale
        )
    
    if is_causal:
        warnings.warn("Chunked computation may not work correctly with causal attention. "
                      "Consider setting chunk_size=None for causal attention.")
    
    if dropout_p > 0:
        warnings.warn("Dropout is applied independently to each chunk, which may "
                      "result in slightly different behavior compared to non-chunked version.")
    
    Lq = query.size(2)
    query_chunks = torch.split(query, chunk_size, dim=2)
    
    mask_chunks = None
    if attn_mask is not None:
        split_dim = -2 if attn_mask.dim() >= 2 else 0
        if attn_mask.size(split_dim) == 1:
            mask_chunks = [attn_mask] * len(query_chunks)
        elif attn_mask.size(split_dim) == Lq:
            mask_chunks = torch.split(attn_mask, chunk_size, dim=split_dim)
        else:
            raise ValueError(f"Attention mask size {attn_mask.size()} is incompatible "
                             f"with query size {query.size()} for chunked computation")
    else:
        mask_chunks = [None] * len(query_chunks)
    
    output_chunks = []
    
    for q_chunk, m_chunk in zip(query_chunks, mask_chunks):
        chunk_output = F.scaled_dot_product_attention(
            q_chunk, key, value, 
            attn_mask=m_chunk,
            dropout_p=dropout_p,
            is_causal=is_causal
        )
        output_chunks.append(chunk_output)
    
    return torch.cat(output_chunks, dim=2)


def convert_to_xpu():
    nn.LayerNorm.forward = _new_layer_norm_forward
    F.scaled_dot_product_attention = chunk_scaled_dot_product_attention

    print("Converted to XPU compatible functions.")