import torch
import torch.nn as nn
from .layers.encoder import Encoder
from .layers.decoder import Decoder


class Model(nn.Module):
    """
    Baseline Image Captioning Model — V3.
    
    Pipeline:
        Image (224×224) → Encoder (CNN + CoordAtt) → (B, 196, 512)
        → Decoder (Dual-LSTM + X-Linear Attention) → logits (B, T, vocab_size)
    
    Training usage:
        preds, sorted_caps, decode_lens, sort_ind = model(images, captions, lengths)
    
    Inference usage:
        caption_str = model.caption_image(image_tensor, tokenizer)
    """
    def __init__(
        self,
        vocab_size:  int,
        embed_size:  int   = 256,
        encoder_dim: int   = 512,
        decoder_dim: int   = 512,
        dropout:     float = 0.5,
    ):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder(vocab_size, embed_size, encoder_dim, decoder_dim, dropout)

    def forward(self, images, captions, lengths):
        features   = self.encoder(images)
        batch_size = features.size(0)
        return self.decoder(features.view(batch_size, -1, 512), captions, lengths)

    @torch.no_grad()
    def caption_image(self, image: torch.Tensor, tokenizer, max_length: int = 20) -> str:
        """Greedy-decode a single image (3, 224, 224) tensor."""
        self.eval()
        device      = next(self.parameters()).device
        encoder_out = self.encoder(image.unsqueeze(0).to(device)).view(1, -1, 512)

        sos_idx = tokenizer.token_to_id("<SOS>")
        eos_idx = tokenizer.token_to_id("<EOS>")
        h1, c1, h2, c2 = self.decoder.init_hidden_state(encoder_out)
        avg_img = encoder_out.mean(dim=1)

        ids = [sos_idx]
        for _ in range(max_length):
            word_idx  = torch.tensor([ids[-1]], device=device)
            embeddings = self.decoder.embedding(word_idx)
            input1     = torch.cat([h2, avg_img, embeddings], dim=1)
            h1, c1     = self.decoder.lstm1(input1, (h1, c1))
            context    = self.decoder.attention(h1, encoder_out)
            h2, c2     = self.decoder.lstm2(torch.cat([context, h1], dim=1), (h2, c2))
            nxt        = self.decoder.fc(h2).argmax().item()
            if nxt == eos_idx:
                break
            ids.append(nxt)

        return tokenizer.decode(ids[1:]).strip()
