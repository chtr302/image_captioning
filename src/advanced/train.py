"""
advanced/train.py — Training V13 Advanced model (ConvNeXt-Base + Transformer Decoder)
=======================================================================================
Target platform: Kaggle Dual T4 (DDP)
Run command:
    torchrun --nproc_per_node=2 -m src.advanced.train

Dataset: MS-COCO 50k (pre-extracted ConvNeXt features, .pt files)
Features must be pre-extracted with src/extract_features.py before training.
"""

import os
import random
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from datetime import timedelta
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.bleu.bleu import Bleu

from ..config import Config
from ..dataset_utils import CaptionDataset, CollateV13, build_tokenizer
from .model import Model


# ══════════════════════════════════════════════════════════════════════
#  Evaluation
# ══════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(model_module, ds, tok, device, n_eval: int = 300):
    """Sample n_eval images, greedy-decode, return (CIDEr, BLEU-4)."""
    model_module.eval()
    sample_ids = random.sample(ds.ids, min(n_eval, len(ds.ids)))
    gts, res   = {}, {}

    for img_name in sample_ids:
        feat_path = os.path.join(ds.feat_dir, f"{img_name}.pt")
        if not os.path.exists(feat_path):
            continue
        cap_key = img_name
        if cap_key not in ds.img_to_caps:
            try:
                cap_key = int(img_name.split(".")[0])
            except Exception:
                pass
        if cap_key not in ds.img_to_caps:
            continue
        grid      = torch.load(feat_path, map_location="cpu", weights_only=True).float()
        gen       = model_module.caption_image(grid, tok, max_length=Config.max_length)
        refs      = [str(c).lower() for c in ds.img_to_caps[cap_key]]
        gts[img_name] = refs
        res[img_name] = [gen]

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

    tok    = build_tokenizer(
        Config.tokenizer_path,
        Config.coco_caption_path,
        Config.flickr_caption_path,
    )
    pad_id = tok.token_to_id("<PAD>")

    ds     = CaptionDataset(
        Config.feat_dir,
        Config.coco_caption_path,
        Config.flickr_caption_path,
        tok,
    )
    loader = DataLoader(
        ds,
        batch_size=Config.batch_size,
        sampler=DistributedSampler(ds),
        collate_fn=CollateV13(pad_id),
        num_workers=Config.num_workers,
        pin_memory=True,
    )

    model  = DDP(
        Model(tok.get_vocab_size(), encoder_dim=Config.encoder_dim).to(l_rank),
        device_ids=[l_rank],
    )
    crit   = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=0.1)
    opt    = torch.optim.AdamW(model.parameters(), lr=Config.learning_rate, weight_decay=0.01)
    sch    = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=Config.num_epochs - Config.warmup_epochs
    )
    scaler = torch.amp.GradScaler("cuda")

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
            grid, caps, _ = b
            grid, caps    = grid.to(l_rank), caps.to(l_rank)

            opt.zero_grad()
            with torch.amp.autocast(device_type="cuda"):
                preds = model(grid, caps[:, :-1])
                loss  = crit(
                    preds.reshape(-1, preds.size(-1)),
                    caps[:, 1:].reshape(-1),
                )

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
            print(
                f"[Epoch {e:02d}] loss={avg_loss:.4f}  CIDEr={cider:.4f}  "
                f"BLEU-4={b4:.4f}  lr={opt.param_groups[0]['lr']:.1e}"
            )
            if cider > best_cider:
                best_cider = cider
                torch.save(model.module.state_dict(), Config.best_model_path)
                print(f"  → Best saved (CIDEr={best_cider:.4f})")

    dist.destroy_process_group()


if __name__ == "__main__":
    train()
