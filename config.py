# config.py
import os
import torch


def _env_int(name, default):
    return int(os.environ.get(name, default))


def _env_float(name, default=None):
    v = os.environ.get(name)
    return float(v) if v else default


# -- Paths -------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))

# Which prepared dataset to train on. Build one with:
#     python data/prepare.py                  -> data/general/
#     python data/prepare.py --mix stories    -> data/stories/
DATASET  = os.environ.get("DATASET", "general")
DATA_DIR = os.path.join(ROOT, "data", DATASET)

TRAIN_BIN      = os.path.join(DATA_DIR, "train.bin")
VAL_BIN        = os.path.join(DATA_DIR, "val.bin")
META_PATH      = os.path.join(DATA_DIR, "meta.json")
TOKENIZER_PATH = os.path.join(DATA_DIR, "tokenizer.json")

# Checkpoints are written here first. Keep this on FAST LOCAL DISK.
CHECKPOINT_DIR = os.environ.get("CHECKPOINT_DIR", os.path.join(ROOT, "checkpoints"))

# Optional second location that checkpoints are copied to after every eval.
# On Colab set this to a Google Drive folder, so a disconnect costs you minutes
# instead of the whole run:
#     BACKUP_DIR=/content/drive/MyDrive/bigcats-lm/checkpoints python train.py
#
# Do NOT point CHECKPOINT_DIR itself at Drive, and do not keep train.bin there.
# Drive is a network filesystem: fine for the occasional big sequential write
# this does, bad at everything else. Training does thousands of small random
# reads per second, and over Drive those would dwarf the actual GPU work.
BACKUP_DIR = os.environ.get("BACKUP_DIR") or None

# -- Tokenizer ---------------------------------------------------------
# Informational only -- the real value is read from the dataset's meta.json,
# so the embedding table can never disagree with the tokenizer.
VOCAB_SIZE = 16384

# -- Model (~50M parameters) -------------------------------------------
# RoPE + RMSNorm + SwiGLU, no biases, tied embeddings. See model/transformer.py
# for why each of those replaced its GPT-2-era equivalent.
D_MODEL  = 640
N_HEADS  = 10          # head_dim = 640/10 = 64 (must be even for RoPE)
N_LAYERS = 8
D_FF     = 1728        # SwiGLU uses 3 matrices instead of 2, so d_ff is
                       # ~2/3 of the usual 4x to keep the parameter count level
MAX_SEQ  = 512
ROPE_BASE = 10000.0

# Dropout is 0 on purpose. It fights overfitting, and at ~20 tokens per
# parameter this model sees almost every token once -- there is nothing to
# overfit to. Raise it only if you train many passes over a small dataset.
DROPOUT  = 0.0

# -- Training ----------------------------------------------------------
# Sized for a free Colab T4. If you hit CUDA out-of-memory, halve BATCH_SIZE
# and double GRAD_ACCUM -- same effective batch, roughly half the memory.
BATCH_SIZE   = _env_int("BATCH_SIZE", 24)
GRAD_ACCUM   = _env_int("GRAD_ACCUM", 2)
MAX_STEPS    = _env_int("MAX_STEPS", 40000)

# Optional wall-clock stop. Saves a checkpoint and exits cleanly, so the next
# run resumes. Essential when a run spans several Colab sessions:
#     MAX_MINUTES=150 python train.py
MAX_MINUTES  = _env_float("MAX_MINUTES")

LR           = 6e-4
MIN_LR       = 6e-5
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.1
BETA1, BETA2 = 0.9, 0.95
GRAD_CLIP    = 1.0

EVAL_INTERVAL = _env_int("EVAL_INTERVAL", 1000)
EVAL_ITERS    = _env_int("EVAL_ITERS", 60)
LOG_INTERVAL  = _env_int("LOG_INTERVAL", 50)

RESUME = os.environ.get("RESUME", "1") != "0"
SEED   = _env_int("SEED", 1337)

# Tokens per optimizer step -- the number to reason about when changing any of
# BATCH_SIZE / GRAD_ACCUM / MAX_SEQ.
TOKENS_PER_STEP = BATCH_SIZE * GRAD_ACCUM * MAX_SEQ

# -- Device ------------------------------------------------------------
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

USE_AMP = DEVICE.type == "cuda"

# fp16 rather than bf16 on purpose: bf16 needs Ampere (A100/RTX 30xx) or newer,
# and Colab's free tier gives you a T4, which is Turing. Asking for bf16 there
# is silently slow. fp16 needs the GradScaler that train.py sets up.
AMP_DTYPE = torch.float16

# torch.compile can give a real speedup but costs a minute of warmup and is
# fragile on some Colab images. Off by default; try COMPILE=1 if you like.
COMPILE = os.environ.get("COMPILE", "0") == "1"

# How often to mirror last.pt (weights + optimizer, ~600 MB at 50M params) to
# BACKUP_DIR, counted in eval intervals. best_model.pt is weights-only and is
# always mirrored. Raise this if Drive writes are eating your training time;
# lower it if you would rather lose fewer steps to a disconnect.
BACKUP_EVERY = _env_int("BACKUP_EVERY", 3)
