import os
from pathlib import Path
import torch

# ── Directories ───────────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).parent
MODELS_DIR = ROOT_DIR / "models_saved"
RESULTS_DIR = ROOT_DIR / "results"

for d in [MODELS_DIR, RESULTS_DIR]:
    d.mkdir(exist_ok=True)

# ── Dataset ───────────────────────────────────────────────────────────────────
KAGGLE_DATASET = "juice0lover/face-identification"
IMG_SIZE       = 224

# ── Model ─────────────────────────────────────────────────────────────────────
BACKBONE      = "efficientnet_b0"   # lightweight, accurate; alt: efficientnet_b3, resnet50
EMBEDDING_DIM = 256                 # L2-normalized embedding size
PRETRAINED    = True

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE   = 32
NUM_EPOCHS   = 30
LR_BACKBONE  = 5e-5   # low LR for pretrained backbone
LR_HEAD      = 5e-4   # higher LR for new classifier head
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING   = 0.1
CONTRASTIVE_ALPHA = 0.3   # weight of contrastive loss in combined loss
GRAD_CLIP         = 1.0
WARMUP_EPOCHS     = 2
EARLY_STOP_PATIENCE = 7

# ── Data split ────────────────────────────────────────────────────────────────
TEST_SIZE   = 0.20
VAL_SIZE    = 0.10   # fraction of train set
RANDOM_SEED = 42

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 0 if os.name == "nt" else 4   # 0 on Windows to avoid DataLoader issues
