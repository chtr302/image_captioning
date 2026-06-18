import torch, os, json, pandas as pd, numpy as np, random
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from .config import Config

class CaptionDataset(Dataset):
    def __init__(self, feat_dir, coco_path, flickr_path, tokenizer, max_token_len=52):
        self.feat_dir = feat_dir
        self.tokenizer = tokenizer
        self.max_token_len = max_token_len
        self.img_to_caps = {}
        
        # Load COCO
        if os.path.exists(coco_path):
            df = pd.read_csv(coco_path)
            df.columns = [c.strip() for c in df.columns]
            img_col = next(c for c in ["image","image_id","filename"] if c in df.columns)
            cap_col = next(c for c in ["caption","comment"]           if c in df.columns)
            self.img_to_caps.update(df.groupby(img_col)[cap_col].apply(list).to_dict())
        
        # Load Flickr
        if os.path.exists(flickr_path):
            with open(flickr_path) as f: annots = json.load(f)
            self.img_to_caps.update({k: v["comments"] for k, v in annots.items()})
            
        self.ids = [f[:-3] for f in os.listdir(feat_dir) if f.endswith(".pt")]
        self.sos_idx = tokenizer.token_to_id("<SOS>")
        self.eos_idx = tokenizer.token_to_id("<EOS>")
        self.pad_idx = tokenizer.token_to_id("<PAD>")

    def __len__(self): return len(self.ids)
    
    def __getitem__(self, idx):
        img_name = self.ids[idx]
        # Key lookup (handles variations in naming)
        cap_key = img_name
        if cap_key not in self.img_to_caps: # Try numeric for COCO
            try: cap_key = int(img_name.split(".")[0])
            except: pass
            
        if cap_key not in self.img_to_caps: return None
        
        grid = torch.load(os.path.join(self.feat_dir, f"{img_name}.pt"), map_location="cpu").float()
        caption = random.choice(self.img_to_caps[cap_key])
        tokens = [self.sos_idx] + self.tokenizer.encode(str(caption).lower()).ids[:(self.max_token_len-2)] + [self.eos_idx]
        return grid, torch.tensor(tokens), img_name

class CollateV13:
    def __init__(self, pad_idx): self.pad_idx = pad_idx
    def __call__(self, batch):
        batch = [b for b in batch if b is not None]
        if not batch: return None
        grids, caps, ids = zip(*batch)
        return torch.stack(grids), pad_sequence(caps, batch_first=True, padding_value=self.pad_idx), ids

def build_tokenizer(path, coco_path, flickr_path):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers
    if os.path.exists(path): return Tokenizer.from_file(path)
    captions = []
    if os.path.exists(coco_path):
        df = pd.read_csv(coco_path)
        df.columns = [c.strip() for c in df.columns]
        cap_col = next(c for c in ["caption","comment"] if c in df.columns)
        captions += df[cap_col].astype(str).tolist()
    if os.path.exists(flickr_path):
        with open(flickr_path) as f: annots = json.load(f)
        for v in annots.values(): captions += [str(c) for c in v["comments"]]
    tok = Tokenizer(models.BPE(unk_token="<UNK>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(captions, trainer=trainers.BpeTrainer(vocab_size=Config.vocab_size, special_tokens=["<PAD>","<SOS>","<EOS>","<UNK>"]))
    os.makedirs(os.path.dirname(path), exist_ok=True); tok.save(path)
    return tok
