import torch
import torch.nn as nn
from .layers.transformer import TransformerBlock


class Model(nn.Module):
    """
    Advanced Image Captioning Model — V13 (ConvNeXt-Base + Transformer Decoder).
    
    Pipeline:
        Image (224×224) → ConvNeXt-Base (external, ONNX) → grid_feat (B, 49, 1024)
        → Linear proj (1024→512)
        → Transformer Decoder (6 layers, Multi-Head Attention)
        → FC → logits (B, T, vocab_size)
    
    This module covers only the Language Brain (Transformer Decoder).
    The Vision Brain (ConvNeXt encoder) is a separate ONNX model at inference time.
    During training, timm.create_model("convnext_base") is called externally and
    its features are passed as grid_feat.
    
    Training usage:
        logits = model(grid_feat, cap_ids)           # (B, T, vocab_size)
    
    Inference usage:
        caption_str = model.caption_image(grid_feat, tokenizer)
    """
    def __init__(
        self,
        vocab_size:  int,
        encoder_dim: int   = 1024,
        d_model:     int   = 512,
        n_heads:     int   = 8,
        n_layers:    int   = 6,
        d_ff:        int   = 2048,
        dropout:     float = 0.1,
    ):
        super().__init__()
        self.proj    = nn.Linear(encoder_dim, d_model)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(128, d_model)
        self.blocks  = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.fc      = nn.Linear(d_model, vocab_size)
        self.norm    = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, grid_feat: torch.Tensor, cap_ids: torch.Tensor) -> torch.Tensor:
        mem  = self.proj(grid_feat)                            # (B, N, d_model)
        if self.training:
            mem = mem + torch.randn_like(mem) * 0.01          # feature noise regularization
        B, T  = cap_ids.shape
        pos   = torch.arange(T, device=cap_ids.device).unsqueeze(0)
        x     = self.dropout(self.tok_emb(cap_ids) + self.pos_emb(pos))
        mask  = torch.triu(torch.ones(T, T, dtype=torch.bool, device=cap_ids.device), diagonal=1)
        for blk in self.blocks:
            x = blk(x, mem, mask)
        return self.fc(self.norm(x))                           # (B, T, vocab_size)

    @torch.no_grad()
    def caption_image(self, grid_feat: torch.Tensor, tokenizer, max_length: int = 30) -> str:
        """
        Greedy-decode a caption from pre-extracted grid features.
        
        Args:
            grid_feat:  (1, N, 1024) or (N, 1024) — ConvNeXt features
            tokenizer:  HuggingFace tokenizers.Tokenizer instance
        Returns:
            decoded caption string
        """
        self.eval()
        device    = next(self.parameters()).device
        grid_feat = grid_feat.to(device)
        if grid_feat.dim() == 2:
            grid_feat = grid_feat.unsqueeze(0)

        sos_idx = tokenizer.token_to_id("<SOS>")
        eos_idx = tokenizer.token_to_id("<EOS>")
        ids     = [sos_idx]

        for _ in range(max_length):
            cap_ids = torch.tensor([ids], device=device)
            logits  = self.forward(grid_feat, cap_ids)
            nxt     = logits[0, -1].argmax().item()
            if nxt == eos_idx:
                break
            ids.append(nxt)

        return tokenizer.decode(ids[1:]).strip()
