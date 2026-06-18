import os, time, io, sys, base64, json, gc

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

import numpy as np
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse
from PIL import Image
import onnxruntime as ort
from tokenizers import Tokenizer

# ══════════════════════════════════════════════════════════════════════
# 1. Định cấu hình đường dẫn dự án & Thiết lập sys.path
# ══════════════════════════════════════════════════════════════════════

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_curr = BASE_DIR
while _curr != "/" and not os.path.exists(os.path.join(_curr, "captioner", "v13_tokenizer.json")):
    _curr = os.path.dirname(_curr)

if os.path.exists(os.path.join(_curr, "captioner", "v13_tokenizer.json")):
    PROJECT_ROOT = _curr
else:
    PROJECT_ROOT = os.getcwd()

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Khởi tạo FastAPI
app = FastAPI(title="Dual-Model Image Captioning Comparison")

# ══════════════════════════════════════════════════════════════════════
# 2. Khởi tạo cấu hình suy diễn tối ưu hóa luồng
# ══════════════════════════════════════════════════════════════════════

providers = ['CPUExecutionProvider']
if 'CUDAExecutionProvider' in ort.get_available_providers():
    providers.insert(0, 'CUDAExecutionProvider')

# Cấu hình khống chế số luồng của từng ONNX Session để tránh tranh chấp lõi CPU
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
opts.inter_op_num_threads = 1
opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

# ══════════════════════════════════════════════════════════════════════
# 3. Định nghĩa đường dẫn file trọng số
# ══════════════════════════════════════════════════════════════════════

TOK_PATH_V13 = os.path.join(PROJECT_ROOT, "captioner/v13_tokenizer.json")
ENCODER_PATH_V13 = os.path.join(PROJECT_ROOT, "captioner/convnext_encoder.onnx")
DECODER_PATH_V13 = os.path.join(PROJECT_ROOT, "captioner/transformer_decoder.onnx")

TOK_PATH_BASE = os.path.join(PROJECT_ROOT, "captioner/v3_tokenizer.json")
ENCODER_PATH_BASE = os.path.join(PROJECT_ROOT, "captioner/baseline_encoder.onnx")
INIT_PATH_BASE = os.path.join(PROJECT_ROOT, "captioner/baseline_decoder_init.onnx")
STEP_PATH_BASE = os.path.join(PROJECT_ROOT, "captioner/baseline_decoder_step.onnx")

# ══════════════════════════════════════════════════════════════════════
# 4. Quản lý Mô hình Động (Dynamic Model Manager)
# ══════════════════════════════════════════════════════════════════════

class ModelManager:
    def __init__(self):
        self.encoder_session = None
        self.decoder_session = None
        self.tok_v13 = None
        self.sos_idx_v13 = 1
        self.eos_idx_v13 = 2
        
        self.base_encoder_session = None
        self.base_init_session = None
        self.base_step_session = None
        self.tok_base = None

    def get_config(self):
        CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.json")
        enable_base = True
        enable_advanced = True
        
        if os.path.exists(CONFIG_PATH):
            try:
                with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                    enable_base = cfg.get("ENABLE_BASE", True)
                    enable_advanced = cfg.get("ENABLE_ADVANCED", True)
            except Exception as e:
                print(f"[Config] Error reading config.json: {e}")
        else:
            enable_base = os.getenv("ENABLE_BASE", "True").lower() in ("true", "1", "yes")
            enable_advanced = os.getenv("ENABLE_ADVANCED", "True").lower() in ("true", "1", "yes")
        return enable_base, enable_advanced

    def load_advanced(self):
        if self.encoder_session is None:
            try:
                print(f"[Advanced] Loading ONNX Models on {providers[0]} dynamically...")
                self.tok_v13 = Tokenizer.from_file(TOK_PATH_V13)
                self.sos_idx_v13 = self.tok_v13.token_to_id("<SOS>")
                self.eos_idx_v13 = self.tok_v13.token_to_id("<EOS>")
                self.encoder_session = ort.InferenceSession(ENCODER_PATH_V13, sess_options=opts, providers=providers)
                self.decoder_session = ort.InferenceSession(DECODER_PATH_V13, sess_options=opts, providers=providers)
            except Exception as e:
                print(f"[Advanced] Failed to load dynamically: {e}")

    def unload_advanced(self):
        if self.encoder_session is not None:
            print("[Advanced] Unloading ONNX Models from memory...")
            self.encoder_session = None
            self.decoder_session = None
            self.tok_v13 = None
            gc.collect()

    def load_base(self):
        if self.base_encoder_session is None:
            try:
                print(f"[Baseline] Loading ONNX Models on {providers[0]} dynamically...")
                self.tok_base = Tokenizer.from_file(TOK_PATH_BASE)
                self.base_encoder_session = ort.InferenceSession(ENCODER_PATH_BASE, sess_options=opts, providers=providers)
                self.base_init_session = ort.InferenceSession(INIT_PATH_BASE, sess_options=opts, providers=providers)
                self.base_step_session = ort.InferenceSession(STEP_PATH_BASE, sess_options=opts, providers=providers)
            except Exception as e:
                print(f"[Baseline] Failed to load dynamically: {e}")

    def unload_base(self):
        if self.base_encoder_session is not None:
            print("[Baseline] Unloading ONNX Models from memory...")
            self.base_encoder_session = None
            self.base_init_session = None
            self.base_step_session = None
            self.tok_base = None
            gc.collect()

manager = ModelManager()

# Khởi chạy nạp mô hình lần đầu dựa vào tệp cấu hình/env
enable_base, enable_advanced = manager.get_config()
if enable_advanced:
    manager.load_advanced()
if enable_base:
    manager.load_base()

# ══════════════════════════════════════════════════════════════════════
# 5. Tiền xử lý Ảnh
# ══════════════════════════════════════════════════════════════════════

def preprocess_image_onnx(pil_img):
    img = pil_img.resize((224, 224), Image.BILINEAR)
    img_arr = np.array(img).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_arr = (img_arr - mean) / std
    img_arr = np.transpose(img_arr, (2, 0, 1))
    return np.expand_dims(img_arr, axis=0).astype(np.float32)

# ══════════════════════════════════════════════════════════════════════
# 6. API Endpoints
# ══════════════════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
async def read_caption():
    with open(os.path.join(BASE_DIR, "caption.html"), "r", encoding="utf-8") as f:
        return f.read()

@app.get("/test7.jpeg")
async def serve_demo_image():
    from fastapi.responses import FileResponse
    return FileResponse(os.path.join(BASE_DIR, "test7.jpeg"), media_type="image/jpeg")

@app.get("/logo.png")
async def serve_logo():
    from fastapi.responses import FileResponse
    logo = os.path.join(BASE_DIR, "logo.png")
    if os.path.exists(logo):
        return FileResponse(logo, media_type="image/png")
    return HTMLResponse("", status_code=404)

import requests
from typing import Optional
from fastapi import HTTPException

@app.post("/api/predict")
async def predict_caption(
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    beam: int = Form(3),
    model: str = Form("both")  # "both", "base", or "advanced"
):
    if not file and not url:
        raise HTTPException(status_code=400, detail="Không tìm thấy file ảnh hoặc link URL.")
        
    try:
        if url:
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            resp = requests.get(url, headers=headers, timeout=10)
            resp.raise_for_status()
            content = resp.content
        else:
            content = await file.read()
            
        pil_img = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Không thể tải hoặc xử lý ảnh: {e}")

    # Đọc lại cấu hình động trên mỗi request
    enable_base, enable_advanced = manager.get_config()

    # Quản lý nạp/giải phóng bộ nhớ tự động
    if enable_base:
        manager.load_base()
    else:
        manager.unload_base()

    if enable_advanced:
        manager.load_advanced()
    else:
        manager.unload_advanced()

    # ══════════════════════════════════════════════════════════════════
    # A. CHẠY SUY DIỄN BASE MODEL (ONNX Runtime)
    # ══════════════════════════════════════════════════════════════════
    caption_v3 = ""
    v3_latency = 0
    
    if model in ("both", "base"):
        if not enable_base or manager.base_encoder_session is None:
            caption_v3 = "Mô hình Baseline đã bị tắt trên máy chủ để tối ưu hóa tài nguyên."
            v3_latency = 0
        else:
            v3_start_time = time.time()
            caption_v3 = "Model Base chưa nạp được trọng số"
            try:
                img_np_base = preprocess_image_onnx(pil_img)
                encoder_out = manager.base_encoder_session.run(None, {"image": img_np_base})[0]
                h1, c1, h2, c2 = manager.base_init_session.run(None, {"encoder_out": encoder_out})
                
                sos_idx = manager.tok_base.token_to_id("<SOS>")
                eos_idx = manager.tok_base.token_to_id("<EOS>")
                
                sequences = [[0.0, [sos_idx], (h1, c1, h2, c2)]]
                
                for _ in range(30):
                    all_candidates = []
                    for score, seq, states in sequences:
                        if seq[-1] == eos_idx:
                            all_candidates.append([score, seq, states])
                            continue
                        
                        h1_s, c1_s, h2_s, c2_s = states
                        word_idx_np = np.array([seq[-1]], dtype=np.int64)
                        
                        logits, h1_next, c1_next, h2_next, c2_next = manager.base_step_session.run(
                            None,
                            {
                                "word_idx": word_idx_np,
                                "h1": h1_s,
                                "c1": c1_s,
                                "h2": h2_s,
                                "c2": c2_s,
                                "encoder_out": encoder_out
                            }
                        )
                        
                        logits_val = logits[0]
                        exp_logits = np.exp(logits_val - np.max(logits_val))
                        log_probs = np.log(exp_logits / np.sum(exp_logits))
                        
                        top_indices = np.argsort(log_probs)[-beam:][::-1]
                        for idx in top_indices:
                            all_candidates.append([
                                score + log_probs[idx],
                                seq + [int(idx)],
                                (h1_next, c1_next, h2_next, c2_next)
                            ])
                    
                    sequences = sorted(all_candidates, key=lambda x: x[0], reverse=True)[:beam]
                    if all(s[1][-1] == eos_idx for s in sequences):
                        break
                        
                best_seq = sequences[0][1]
                words = []
                for idx in best_seq:
                    if idx not in (sos_idx, eos_idx):
                        word = manager.tok_base.decode([idx]).strip()
                        if word:
                            words.append(word)
                caption_v3 = " ".join(words)
                
            except Exception as e:
                caption_v3 = f"Lỗi suy diễn Base ONNX: {e}"
                
            v3_latency = int((time.time() - v3_start_time) * 1000)

    # ══════════════════════════════════════════════════════════════════
    # B. CHẠY SUY DIỄN ADVANCED MODEL (ONNX Runtime)
    # ══════════════════════════════════════════════════════════════════
    caption_v13 = ""
    attentions = []
    v13_latency = 0
    
    if model in ("both", "advanced"):
        if not enable_advanced or manager.encoder_session is None:
            caption_v13 = "Mô hình Advanced đã bị tắt trên máy chủ để tối ưu hóa tài nguyên."
            v13_latency = 0
        else:
            v13_start_time = time.time()
            try:
                img_np = preprocess_image_onnx(pil_img)
                grid_feat = manager.encoder_session.run(None, {"image": img_np})[0]
                
                ids = [manager.sos_idx_v13]
                words = []
                
                for step in range(30):
                    cap_ids_arr = np.array([ids], dtype=np.int64)
                    outputs = manager.decoder_session.run(None, {
                        "grid_feat": grid_feat,
                        "cap_ids": cap_ids_arr
                    })
                    
                    logits = outputs[0][0, -1, :]
                    for idx in set(ids):
                        logits[idx] -= 2.0
                        
                    nxt = np.argmax(logits)
                    attn_map = outputs[1][0, :, step, :].mean(axis=0)
                    
                    if nxt == manager.eos_idx_v13: break
                    ids.append(int(nxt))
                    
                    word = manager.tok_v13.decode([int(nxt)]).strip()
                    if not word: continue
                    
                    words.append(word)
                    attentions.append({
                        "word": word,
                        "weights": attn_map.tolist()
                    })
                    
                caption_v13 = " ".join(words)
            except Exception as e:
                caption_v13 = f"Lỗi suy diễn Advanced ONNX: {e}"
                
            v13_latency = int((time.time() - v13_start_time) * 1000)

    # ══════════════════════════════════════════════════════════════════
    # C. ĐÓNG GÓI KẾT QUẢ PHẢN HỒI
    # ══════════════════════════════════════════════════════════════════
    response_payload = {}
    if model in ("both", "base"):
        response_payload["base"] = {
            "caption": caption_v3,
            "latency": f"{v3_latency}ms",
            "score": "0.4005",
            "bleu4": "0.1609"
        }
    if model in ("both", "advanced"):
        response_payload["advanced"] = {
            "caption": caption_v13,
            "attentions": attentions,
            "latency": f"{v13_latency}ms",
            "score": "1.1512",
            "bleu4": "0.3614",
            "tags": ["[ CONVNEXT_ONNX ]", "[ XAI_INTERACTIVE ]", "[ ZERO_PYTORCH ]"]
        }
    return response_payload
