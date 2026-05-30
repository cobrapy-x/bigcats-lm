# config.py
import torch

# Paths
CORPUS_PATH     = "data/raw/bigcats_corpus.txt"
TOKENIZER_PATH  = "tokenizer/bigcats_tokenizer.json"
TOKENS_PATH     = "data/processed/tokens.pt"
CHECKPOINT_DIR  = "checkpoints/"

# Tokenizer
VOCAB_SIZE = 2000

# Model
D_MODEL  = 128
N_HEADS  = 4
N_LAYERS = 4
D_FF     = 512
MAX_SEQ  = 256
DROPOUT  = 0.1

# Training
BATCH_SIZE = 32
EPOCHS     = 50
LR         = 3e-4
WEIGHT_DECAY = 0.01

# Device
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")