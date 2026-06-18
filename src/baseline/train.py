"""
baseline/train.py — Training V3 baseline model (CNN + LSTM + X-Linear Attention)
==================================================================================
Target platform: Kaggle Dual T4 (DDP)
Run command:
    torchrun --nproc_per_node=2 -m src.baseline.train

Dataset: MS-COCO 50k images + Flickr30k 30k images (raw pixels, no pre-extracted features)
"""

import os
import sys
import random
import json
import pandas as pd
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torch.nn.utils.rnn import pad_sequence
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from datetime import timedelta
from tokenizers import Tokenizer
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.bleu.bleu import Bleu

from .model import Model

# ══════════════════════════════════════════════════════════════════════
#  Configuration
# ══════════════════════════════════════════════════════════════════════

class Config:
    # --- Model Dimensions ---
    vocab_size  = 8000
    embed_size  = 256
    encoder_dim = 512
    decoder_dim = 512
    dropout     = 0.5
    max_length  = 50

    # --- Training Hyperparameters ---
    batch_size    = 64
    num_workers   = 4
    learning_rate = 4e-4
    num_epochs    = 30
    warmup_epochs = 3
    grad_clip     = 5.0

    # --- Paths (Kaggle) ---
    coco_image_dir      = "/kaggle/input/coco-2017-dataset/coco2017/train2017"
    coco_caption_path   = "/kaggle/input/coco-captions/coco_captions.csv"
    flickr_image_dir    = "/kaggle/input/flickr30k/flickr30k_images"
    flickr_caption_path = "/kaggle/input/flickr30k/dataset.json"
    tokenizer_path      = "captioner/v3_tokenizer.json"
    best_model_path     = "captioner/best_model_v3_trained.pth"

# ══════════════════════════════════════════════════════════════════════
#  Dataset
# ══════════════════════════════════════════════════════════════════════

class RawImageCaptionDataset(Dataset):
    def __init__(
        self,
        coco_img_dir, coco_csv, flickr_img_dir, flickr_json,
        tokenizer, transform, max_coco=50000, max_flickr=30000, max_token_len=52,
    ):
        self.tokenizer    = tokenizer
        self.transform    = transform
        self.max_token_len = max_token_len
        self.pad_idx      = tokenizer.token_to_id("<PAD>")
        self.sos_idx      = tokenizer.token_to_id("<SOS>")
        self.eos_idx      = tokenizer.token_to_id("<EOS>")
        self.samples      = []
        self.img_to_caps  = {}

        # COCO
        if os.path.exists(coco_csv) and os.path.exists(coco_img_dir):
            df       = pd.read_csv(coco_csv)
            df.columns = [c.strip() for c in df.columns]
            img_col  = next(c for c in ["image", "image_id", "filename"] if c in df.columns)
            cap_col  = next(c for c in ["caption", "comment"]            if c in df.columns)
            coco_dict = df.groupby(img_col)[cap_col].apply(list).to_dict()
            count = 0
            for img_name, caps in coco_dict.items():
                if count >= max_coco:
                    break
                img_path = os.path.join(coco_img_dir, img_name)
                if not os.path.exists(img_path):
                    try:
                        img_path = os.path.join(coco_img_dir, f"{int(img_name):012d}.jpg")
                    except Exception:
                        pass
                if os.path.exists(img_path):
                    resolved = os.path.basename(img_path)
                    self.samples.append((img_path, resolved))
                    self.img_to_caps[resolved] = caps
                    count += 1

        # Flickr30k
        if os.path.exists(flickr_json) and os.path.exists(flickr_img_dir):
            with open(flickr_json) as f:
                flickr_dict = json.load(f)
            count = 0
            for img_name, v in flickr_dict.items():
                if count >= max_flickr:
                    break
                img_path = os.path.join(flickr_img_dir, img_name)
                if os.path.exists(img_path):
                    resolved = os.path.basename(img_path)
                    self.samples.append((img_path, resolved))
                    self.img_to_caps[resolved] = v["comments"]
                    count += 1

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, name = self.samples[idx]
        try:
            pil_img    = Image.open(img_path).convert("RGB")
            img_tensor = self.transform(pil_img)
        except Exception:
            return None
        caption = random.choice(self.img_to_caps[name])
        raw_ids = self.tokenizer.encode(str(caption).lower()).ids[: (self.max_token_len - 2)]
        tokens  = [self.sos_idx] + raw_ids + [self.eos_idx]
        return img_tensor, torch.tensor(tokens), name


class CollateRaw:
    def __init__(self, pad_idx):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        batch = [b for b in batch if b is not None]
        if not batch:
            return None
        batch.sort(key=lambda x: len(x[1]), reverse=True)
        imgs, caps, names = zip(*batch)
        lens = torch.tensor([len(c) for c in caps])
        return torch.stack(imgs), pad_sequence(caps, batch_first=True, padding_value=self.pad_idx), lens, names


# ══════════════════════════════════════════════════════════════════════
#  Evaluation
# ══════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(model_module, ds, tok, device, n_eval: int = 300):
    model_module.eval()
    sample_indices = random.sample(range(len(ds)), min(n_eval, len(ds)))
    gts, res = {}, {}
    for idx in sample_indices:
        item = ds[idx]
        if item is None:
            continue
        img_tensor, _, name = item
        gen         = model_module.caption_image(img_tensor, tok, max_length=Config.max_length)
        gts[name]   = [str(c).lower() for c in ds.img_to_caps[name]]
        res[name]   = [gen]
    if not gts:
        return 0.0, 0.0
    cider_score, _ = Cider().compute_score(gts, res)
    bleu_scores, _ = Bleu(4).compute_score(gts, res)
    return float(cider_score), float(bleu_scores[3])


# ══════════════════════════════════════════════════════════════════════
#  Training Loop
# ══════════════════════════════════════════════════════════════════════

def train():
    rank   = int(os.environ.get("RANK",       0))
    l_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(l_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=60))

    if not os.path.exists(Config.tokenizer_path):
        sys.exit(f"[ERROR] Tokenizer not found: {Config.tokenizer_path}")
    tok    = Tokenizer.from_file(Config.tokenizer_path)
    pad_id = tok.token_to_id("<PAD>")

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    ds     = RawImageCaptionDataset(
        Config.coco_image_dir, Config.coco_caption_path,
        Config.flickr_image_dir, Config.flickr_caption_path,
        tok, tf, max_token_len=Config.max_length,
    )
    loader = DataLoader(
        ds, batch_size=Config.batch_size,
        sampler=DistributedSampler(ds),
        collate_fn=CollateRaw(pad_id),
        num_workers=Config.num_workers,
        pin_memory=True,
    )

    model = DDP(
        Model(
            vocab_size=tok.get_vocab_size(),
            embed_size=Config.embed_size,
            encoder_dim=Config.encoder_dim,
            decoder_dim=Config.decoder_dim,
            dropout=Config.dropout,
        ).to(l_rank),
        device_ids=[l_rank],
    )

    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    opt       = torch.optim.AdamW(model.parameters(), lr=Config.learning_rate, weight_decay=0.01)
    sch       = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=Config.num_epochs - Config.warmup_epochs
    )
    scaler    = torch.amp.GradScaler("cuda")

    best_cider = 0.0
    for e in range(Config.num_epochs):
        loader.sampler.set_epoch(e)
        model.train()

        # Linear warmup
        if e < Config.warmup_epochs:
            lr = Config.learning_rate * (e + 1) / Config.warmup_epochs
            for pg in opt.param_groups:
                pg["lr"] = lr

        pbar        = tqdm(loader, disable=(rank != 0), desc=f"Epoch {e:02d}")
        epoch_loss, n_steps = 0.0, 0

        for b in pbar:
            if b is None:
                continue
            imgs, caps, lens, _ = b
            imgs, caps = imgs.to(l_rank), caps.to(l_rank)

            opt.zero_grad()
            with torch.amp.autocast(device_type="cuda"):
                preds, sorted_caps, d_lens, _ = model(imgs, caps, lens)
                targets       = sorted_caps[:, 1:]
                packed_preds  = nn.utils.rnn.pack_padded_sequence(preds,  d_lens, batch_first=True).data
                packed_tgts   = nn.utils.rnn.pack_padded_sequence(targets, d_lens, batch_first=True).data
                loss          = criterion(packed_preds, packed_tgts)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), Config.grad_clip)
            scaler.step(opt)
            scaler.update()
            epoch_loss += loss.item()
            n_steps    += 1
            if rank == 0:
                pbar.set_postfix(L=f"{loss.item():.3f}", lr=f"{opt.param_groups[0]['lr']:.1e}")

        if e >= Config.warmup_epochs:
            sch.step()

        if rank == 0:
            avg_loss = epoch_loss / max(1, n_steps)
            cider, b4 = evaluate(model.module, ds, tok, device=l_rank, n_eval=300)
            print(f"[Epoch {e:02d}] loss={avg_loss:.4f}  CIDEr={cider:.4f}  BLEU-4={b4:.4f}  lr={opt.param_groups[0]['lr']:.1e}")
            if cider > best_cider:
                best_cider = cider
                torch.save(model.module.state_dict(), Config.best_model_path)
                print(f"  → Best saved (CIDEr={best_cider:.4f})")

    dist.destroy_process_group()


if __name__ == "__main__":
    train()
