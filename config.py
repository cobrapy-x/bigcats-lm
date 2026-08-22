# config.py
import os
import torch

# -- Paths -------------------------------------------------------------
# Paths are built from the repo root instead of the current directory, so
# train.py works no matter which folder you launch it from.
ROOT = os.path.dirname(os.path.abspath(__file__))

# Which prepared dataset to train on. Build one with:
#     python data/prepare.py                     -> data/tinystories/
#     python data/prepare.py --dataset bigcats   -> data/bigcats/
DATASET  = "tinystories"
DATA_DIR = os.path.join(ROOT, "data", DATASET)

TRAIN_BIN      = os.path.join(DATA_DIR, "train.bin")
VAL_BIN        = os.path.join(DATA_DIR, "val.bin")
META_PATH      = os.path.join(DATA_DIR, "meta.json")
TOKENIZER_PATH = os.path.join(DATA_DIR, "tokenizer.json")

# Checkpoints are written here first. Keep this on FAST LOCAL DISK.
CHECKPOINT_DIR = os.environ.get("CHECKPOINT_DIR",
                                os.path.join(ROOT, "checkpoints"))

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
# because the model's embedding table must match the tokenizer exactly.
VOCAB_SIZE = 4096

# -- Model (~12M parameters) -------------------------------------------
# The old 1M-param model was far too small to learn general English. This is
# still tiny by modern standards but comfortably trains on a free Colab T4.
D_MODEL  = 384
N_HEADS  = 6          # must divide D_MODEL evenly (384 / 6 = 64)
N_LAYERS = 6
D_FF     = 1536
MAX_SEQ  = 256
DROPOUT  = 0.1

# -- Training ----------------------------------------------------------
# Training is measured in STEPS, not epochs. With a large dataset you may
# never finish even one pass, and steps make the learning-rate schedule and
# mid-run checkpointing straightforward.
BATCH_SIZE    = 64
GRAD_ACCUM    = 1        # raise this (and lower BATCH_SIZE) if you hit OOM
MAX_STEPS     = int(os.environ.get("MAX_STEPS", 15000))

# Optional wall-clock stop. Training saves a checkpoint and exits cleanly when
# it is reached, so the next run resumes. Useful on free Colab, which can
# disconnect after a few hours:
#     MAX_MINUTES=90 python train.py
MAX_MINUTES   = float(os.environ["MAX_MINUTES"]) if os.environ.get("MAX_MINUTES") else None

LR            = 6e-4
MIN_LR        = 6e-5
WARMUP_STEPS  = 200
WEIGHT_DECAY  = 0.1
BETA1, BETA2  = 0.9, 0.95
GRAD_CLIP     = 1.0

EVAL_INTERVAL = 500      # steps between validation passes / checkpoints
EVAL_ITERS    = 100      # batches per validation pass
LOG_INTERVAL  = 50

RESUME = True            # continue from checkpoints/last.pt if it exists
SEED   = 1337

# Tokens per optimizer step -- handy sanity check when you change the above.
TOKENS_PER_STEP = BATCH_SIZE * GRAD_ACCUM * MAX_SEQ

# -- Device ------------------------------------------------------------
# CUDA is checked FIRST so a Colab GPU runtime is actually used. The original
# order only looked for MPS, so on Colab it silently fell back to CPU.
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

# Mixed precision (fp16) roughly halves memory and speeds up the matmuls.
USE_AMP = DEVICE.type == "cuda"

# torch.compile can give a solid speedup but costs a minute of warmup and is
# fragile on some Colab images. Off by default.
COMPILE = False
