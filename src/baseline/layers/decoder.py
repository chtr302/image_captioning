import torch
import torch.nn as nn
from .x_linear_attn import XLinearAttention


class Decoder(nn.Module):
    """
    Dual-LSTM Decoder with X-Linear Attention — Baseline (V3).
    
    Architecture:
        LSTM₁ (language model): takes [h2, avg_img, embedding] → h1, c1
        X-Linear Attention:     uses h1 as query over encoder features → context
        LSTM₂ (visual model):   takes [context, h1] → h2, c2
        FC:                     projects h2 → vocab_size logits
    
    Input:
        encoder_out:       (B, N, 512)   N = 196 (14×14 flattened)
        encoded_captions:  (B, max_T)    token ids
        caption_lengths:   (B,)          actual lengths per sample
    Output (training):
        predictions:   (B, max_T-1, vocab_size)
        sorted_captions, decode_lengths, sort_ind
    """
    def __init__(
        self,
        vocab_size:   int,
        embed_size:   int = 256,
        encoder_dim:  int = 512,
        decoder_dim:  int = 512,
        dropout:      float = 0.5,
    ):
        super().__init__()
        self.vocab_size  = vocab_size
        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim

        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.dropout   = nn.Dropout(dropout)

        self.lstm1     = nn.LSTMCell(decoder_dim + encoder_dim + embed_size, decoder_dim)
        self.attention = XLinearAttention(decoder_dim, encoder_dim)
        self.lstm2     = nn.LSTMCell(encoder_dim + decoder_dim, decoder_dim)
        self.fc        = nn.Linear(decoder_dim, vocab_size)

        self.init_h1   = nn.Linear(encoder_dim, decoder_dim)
        self.init_c1   = nn.Linear(encoder_dim, decoder_dim)
        self.init_h2   = nn.Linear(encoder_dim, decoder_dim)
        self.init_c2   = nn.Linear(encoder_dim, decoder_dim)

    def init_hidden_state(self, encoder_out: torch.Tensor):
        avg_img = encoder_out.mean(dim=1)
        return (
            self.init_h1(avg_img), self.init_c1(avg_img),
            self.init_h2(avg_img), self.init_c2(avg_img),
        )

    def forward(self, encoder_out, encoded_captions, caption_lengths):
        batch_size = encoder_out.size(0)
        if caption_lengths.dim() > 1:
            caption_lengths = caption_lengths.squeeze(1)

        caption_lengths, sort_ind = caption_lengths.sort(dim=0, descending=True)
        encoder_out      = encoder_out[sort_ind].view(batch_size, -1, 512)
        encoded_captions = encoded_captions[sort_ind]
        embeddings       = self.embedding(encoded_captions)

        h1, c1, h2, c2  = self.init_hidden_state(encoder_out)
        decode_lengths   = (caption_lengths - 1).tolist()
        predictions      = torch.zeros(
            batch_size, max(decode_lengths), self.vocab_size, device=encoder_out.device
        )
        avg_img = encoder_out.mean(dim=1)

        for t in range(max(decode_lengths)):
            bsz_t  = sum(l > t for l in decode_lengths)
            input1 = torch.cat([h2[:bsz_t], avg_img[:bsz_t], embeddings[:bsz_t, t, :]], dim=1)
            h1, c1 = self.lstm1(input1, (h1[:bsz_t], c1[:bsz_t]))
            context = self.attention(h1, encoder_out[:bsz_t])
            h2, c2 = self.lstm2(torch.cat([context, h1], dim=1), (h2[:bsz_t], c2[:bsz_t]))
            predictions[:bsz_t, t, :] = self.fc(self.dropout(h2))

        return predictions, encoded_captions, decode_lengths, sort_ind
