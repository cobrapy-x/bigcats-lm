# train.py
import os, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from config import *
from tokenizer.bpe_tokenizer import BPETokenizer
from model.transformer import TinyTransformer

# ── Dataset ───────────────────────────────────────────────
class TextDataset(Dataset):
    def __init__(self, token_ids, seq_len=MAX_SEQ):
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, i):
        x = self.data[i     : i + self.seq_len]
        y = self.data[i + 1 : i + self.seq_len + 1]
        return x, y

# ── Main ──────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    print(f"Device: {DEVICE}")

    # 1. Train or load tokenizer
    if os.path.exists(TOKENIZER_PATH):
        print("Loading existing tokenizer...")
        tok = BPETokenizer.load(TOKENIZER_PATH)
    else:
        print("Training tokenizer...")
        with open(CORPUS_PATH) as f:
            text = f.read()
        tok = BPETokenizer(vocab_size=VOCAB_SIZE)
        tok.train(text)
        tok.save(TOKENIZER_PATH)

    # 2. Encode corpus or load cached tokens
    if os.path.exists(TOKENS_PATH):
        print("Loading cached tokens...")
        token_ids = torch.load(TOKENS_PATH).tolist()
    else:
        print("Encoding corpus...")
        with open(CORPUS_PATH) as f:
            text = f.read()
        token_ids = tok.encode(text)
        torch.save(torch.tensor(token_ids), TOKENS_PATH)
    print(f"Total tokens: {len(token_ids):,}")

    # 3. Dataloader
    dataset = TextDataset(token_ids)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 4. Model
    model = TinyTransformer(
        vocab_size=VOCAB_SIZE, d_model=D_MODEL, n_heads=N_HEADS,
        n_layers=N_LAYERS, d_ff=D_FF, max_seq=MAX_SEQ, dropout=DROPOUT
    ).to(DEVICE)
    print(f"Parameters: {model.count_params():,}")

    # 5. Optimizer + scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    # 6. Training loop
    best_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)                               # (B, T, vocab)
            loss   = criterion(logits.view(-1, VOCAB_SIZE), y.view(-1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        scheduler.step()
        print(f"Epoch {epoch:>3}/{EPOCHS} | Loss: {avg_loss:.4f}")

        # Save best checkpoint
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "best_model.pt"))

        # Save every 10 epochs
        if epoch % 10 == 0:
            torch.save(model.state_dict(),
                       os.path.join(CHECKPOINT_DIR, f"epoch_{epoch}.pt"))

    print(f"\nDone. Best loss: {best_loss:.4f}")