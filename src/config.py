import torch

class Config:
    vocab_size   = 10000
    d_model      = 512
    encoder_dim  = 1024
    n_heads      = 8
    n_layers     = 2
    d_ff         = 2048
    max_length   = 52
    dropout      = 0.1

    # --- Training Stages ---
    scst_start_epoch = 15     # Bắt đầu Reinforcement Learning sau 15 epoch
    
    max_coco_images   = 50000
    max_flickr_images = 30000

    # --- Hyperparameters ---
    batch_size    = 64
    num_workers   = 4
    learning_rate = 2e-4
    num_epochs    = 30
    grad_clip     = 1.0
    warmup_epochs = 3
    
    # --- Device ---
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

    # --- Paths (Kaggle defaults; override for local runs) ---
    feat_dir            = "/kaggle/working/features"
    coco_caption_path   = "/kaggle/input/coco-captions/coco_captions.csv"
    flickr_caption_path = "/kaggle/input/flickr30k/dataset.json"
    tokenizer_path      = "captioner/v13_tokenizer.json"
    best_model_path     = "captioner/best_model_v13.pth"

