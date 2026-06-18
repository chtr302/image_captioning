import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """
    Scaled Dot-Product Multi-Head Attention.
    Used for both self-attention and cross-attention in the Transformer decoder.

    Args:
        d_model:  model dimensionality
        n_heads:  number of parallel attention heads (d_model must be divisible by n_heads)
        dropout:  attention weight dropout probability

    Forward:
        q, k, v:  (B, T, d_model)
        mask:     (T, T) causal mask — True positions are masked to -inf
    Returns:
        (B, T, d_model)
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.d_k = n_heads, d_model // n_heads
        self.W_q     = nn.Linear(d_model, d_model, bias=False)
        self.W_k     = nn.Linear(d_model, d_model, bias=False)
        self.W_v     = nn.Linear(d_model, d_model, bias=False)
        self.W_o     = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask=None,
    ) -> torch.Tensor:
        B = q.size(0)
        q = self.W_q(q).view(B, -1, self.h, self.d_k).transpose(1, 2)
        k = self.W_k(k).view(B, -1, self.h, self.d_k).transpose(1, 2)
        v = self.W_v(v).view(B, -1, self.h, self.d_k).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        attn = self.dropout(F.softmax(scores.float(), dim=-1).to(q.dtype))
        out  = (attn @ v).transpose(1, 2).contiguous().view(B, -1, self.h * self.d_k)
        return self.W_o(out)
