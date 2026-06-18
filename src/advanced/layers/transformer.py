import torch
import torch.nn as nn
from .attention import MultiHeadAttention


class TransformerBlock(nn.Module):
    """
    Transformer Decoder Block with Pre-LayerNorm.
    
    Sub-layers (in order):
        1. LayerNorm → Self-Attention (causal) → Residual
        2. LayerNorm → Cross-Attention (decoder → encoder memory) → Residual
        3. LayerNorm → FFN (Linear → GELU → Dropout → Linear) → Residual

    Using Pre-LN (norm before sub-layer) for improved gradient stability.
    BatchNorm is intentionally excluded — LayerNorm only.

    Forward:
        x:    (B, T, d_model)  — token sequence
        mem:  (B, N, d_model)  — projected encoder features
        mask: (T, T) bool      — causal mask (True = masked)
    Returns:
        (B, T, d_model)
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.n1      = nn.LayerNorm(d_model)
        self.sa      = MultiHeadAttention(d_model, n_heads, dropout)
        self.n2      = nn.LayerNorm(d_model)
        self.ca      = MultiHeadAttention(d_model, n_heads, dropout)
        self.n3      = nn.LayerNorm(d_model)
        self.ff      = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mem: torch.Tensor, mask) -> torch.Tensor:
        x = x + self.dropout(self.sa(self.n1(x), self.n1(x), self.n1(x), mask))
        x = x + self.dropout(self.ca(self.n2(x), mem, mem, None))
        x = x + self.dropout(self.ff(self.n3(x)))
        return x
