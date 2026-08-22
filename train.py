# train.py
"""
Train the language model on a dataset prepared by data/prepare.py.

Run data/prepare.py first, then:

    python train.py

How this differs from the small-corpus version:

  * Data is read with np.memmap from train.bin / val.bin. Nothing is loaded
    into RAM, so the dataset size is limited by disk, not memory.
  * Batches are random windows sampled on the fly, rather than a materialised
    list of every possible window. With 60M tokens that list would have 60M
    entries and be pointless -- random sampling covers the same ground.
  * Training runs for MAX_STEPS optimizer steps, not epochs. Learning rate
    warms up then follows a cosine decay to MIN_LR.
  * Every EVAL_INTERVAL steps it validates and writes checkpoints/last.pt
    (weights + optimizer + step), so a Colab disconnect costs you minutes
    rather than the whole run. Set RESUME = True to pick up where it stopped.
"""

import os
import json
import shutil
import math
import time

import numpy as np
import torch
import torch.nn as nn

from config import *
from model.transformer import GPT


# -- Data --------------------------------------------------------------
def load_split(path):
    if not os.path.exists(path):
        raise SystemExit(
            f"Missing {path}\n\n"
            f"Build the dataset first:\n"
            f"    python data/prepare.py\n"
            f"then make sure DATASET in config.py matches the folder it wrote."
        )
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(data, batch_size, seq_len, device, generator=None):
    """Sample `batch_size` random windows of length seq_len (+1 for targets)."""
    high = len(data) - seq_len - 1
    idx  = torch.randint(high, (batch_size,), generator=generator)

    # np.memmap slices are copied into a real array here; astype(np.int64)
    # because embedding indices must be long.
    x = torch.from_numpy(np.stack([data[i     : i + seq_len]     for i in idx]).astype(np.int64))
    y = torch.from_numpy(np.stack([data[i + 1 : i + seq_len + 1] for i in idx]).astype(np.int64))

    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


# -- Learning rate schedule --------------------------------------------
def lr_at(step):
    """Linear warmup, then cosine decay from LR down to MIN_LR."""
    if step < WARMUP_STEPS:
        return LR * (step + 1) / WARMUP_STEPS
    if step >= MAX_STEPS:
        return MIN_LR
    progress = (step - WARMUP_STEPS) / max(1, MAX_STEPS - WARMUP_STEPS)
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def estimate_loss(model, splits, criterion, vocab_size):
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = get_batch(data, BATCH_SIZE, MAX_SEQ, DEVICE)
            with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                logits = model(x)
                loss   = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


# -- Main --------------------------------------------------------------
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print(f"Device: {DEVICE}  |  mixed precision: {USE_AMP}")
    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    elif DEVICE.type == "cpu":
        print("WARNING: running on CPU. On Colab pick Runtime > Change runtime "
              "type > T4 GPU, then restart and run again.")
        if BATCH_SIZE > 16:
            # On a GPU, attention uses a fused kernel that never builds the
            # full seq x seq score matrix. On CPU it does, so memory scales as
            # BATCH_SIZE * N_HEADS * MAX_SEQ^2 and a big batch gets the process
            # killed by the OS rather than raising a clean error.
            print(f"         BATCH_SIZE={BATCH_SIZE} will likely exhaust RAM on "
                  f"CPU. Try BATCH_SIZE=8 with GRAD_ACCUM={BATCH_SIZE // 8}.")

    # -- dataset
    with open(META_PATH) as f:
        meta = json.load(f)
    vocab_size = meta["vocab_size"]

    train_data = load_split(TRAIN_BIN)
    val_data   = load_split(VAL_BIN)
    splits = {"train": train_data, "val": val_data}

    print(f"Dataset '{meta['name']}': {len(train_data):,} train / "
          f"{len(val_data):,} val tokens | vocab {vocab_size:,}")
    seen = TOKENS_PER_STEP * MAX_STEPS
    print(f"{TOKENS_PER_STEP:,} tokens/step x {MAX_STEPS:,} steps = "
          f"{seen / 1e6:.1f}M tokens "
          f"({seen / max(len(train_data), 1):.1f} passes over the data)")
    # Rough guide: a transformer wants roughly 20 tokens per parameter. Well
    # under that and it stays undertrained; many passes over a small dataset
    # means it memorises instead of generalising.

    # -- model
    model = GPT(
        vocab_size=vocab_size, d_model=D_MODEL, n_heads=N_HEADS,
        n_layers=N_LAYERS, d_ff=D_FF, max_seq=MAX_SEQ, dropout=DROPOUT,
        rope_base=ROPE_BASE,
    ).to(DEVICE)
    print(f"Parameters: {model.count_params():,} "
          f"({model.count_params(non_embedding=True):,} excluding embeddings)")

    # Weight decay on matrices only. Biases and LayerNorm gains are 1-D and
    # decaying them just fights the normalisation.
    decay    = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay,    "weight_decay": WEIGHT_DECAY},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=LR, betas=(BETA1, BETA2),
    )
    criterion = nn.CrossEntropyLoss()
    scaler    = torch.amp.GradScaler(DEVICE.type, enabled=USE_AMP)

    # -- resume
    start_step, best_val = 0, float("inf")
    last_path = os.path.join(CHECKPOINT_DIR, "last.pt")

    def incompatibility(ckpt):
        """Return why this checkpoint cannot be resumed, or None if it can.

        Checking only vocab_size is not enough. A checkpoint from a different
        architecture can agree on vocab size and still blow up inside
        load_state_dict with a key or shape error -- which is a confusing way
        to find out you pointed at an old run's folder.
        """
        if ckpt.get("vocab_size") != vocab_size:
            return f"vocab size {ckpt.get('vocab_size')} != {vocab_size}"
        if ckpt.get("arch") != "rope-rmsnorm-swiglu":
            return f"architecture '{ckpt.get('arch', 'pre-RoPE (legacy)')}' != current"
        cfg  = ckpt.get("config", {})
        want = dict(d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                    d_ff=D_FF, max_seq=MAX_SEQ)
        for k, v in want.items():
            if cfg.get(k) != v:
                return f"{k}={cfg.get(k)} != {v}"
        if "optimizer" not in ckpt:
            return "no optimizer state (weights-only checkpoint)"
        return None

    def reject(where, why):
        print("\n" + "!" * 62)
        print(f"! Ignoring the checkpoint in {where}:")
        print(f"!   {why}")
        print("! This is almost always a checkpoint from an EARLIER model.")
        print("! Starting from scratch. To silence this, move the old run aside:")
        print(f"!   mv {where} {where.rstrip('/')}-old")
        print("!" * 62 + "\n")

    # A fresh Colab VM has an empty local checkpoints/ even though Drive still
    # holds the run. Pull it back before deciding there is nothing to resume.
    if RESUME and BACKUP_DIR and not os.path.exists(last_path):
        backup_last = os.path.join(BACKUP_DIR, "last.pt")
        if os.path.exists(backup_last):
            # Check before copying: these files are hundreds of MB and the
            # backup is usually on a slow network filesystem.
            probe = torch.load(backup_last, map_location="cpu", weights_only=False)
            why   = incompatibility(probe)
            del probe
            if why:
                reject(BACKUP_DIR, why)
            else:
                print(f"Restoring checkpoint from {BACKUP_DIR}")
                os.makedirs(CHECKPOINT_DIR, exist_ok=True)
                for name in ("last.pt", "best_model.pt"):
                    src = os.path.join(BACKUP_DIR, name)
                    if os.path.exists(src):
                        shutil.copy2(src, os.path.join(CHECKPOINT_DIR, name))

    if RESUME and os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=DEVICE, weights_only=False)
        why  = incompatibility(ckpt)
        if why:
            reject(CHECKPOINT_DIR, why)
        else:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scaler.load_state_dict(ckpt["scaler"])
            start_step = ckpt["step"]
            best_val   = ckpt.get("best_val", float("inf"))
            print(f"Resumed from step {start_step:,} (best val {best_val:.4f})")

    if COMPILE:
        print("Compiling model (this takes a minute)...")
        model = torch.compile(model)

    def _payload(step, val_loss, with_optimizer):
        data = {
            "model": getattr(model, "_orig_mod", model).state_dict(),
            "step": step,
            "best_val": best_val,
            "val_loss": val_loss,
            "vocab_size": vocab_size,
            "dataset": meta["name"],
            "config": dict(d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                           d_ff=D_FF, max_seq=MAX_SEQ, dropout=DROPOUT,
                           rope_base=ROPE_BASE),
            "arch": "rope-rmsnorm-swiglu",
        }
        if with_optimizer:
            data["optimizer"] = optimizer.state_dict()
            data["scaler"]    = scaler.state_dict()
        return data

    def backup(path):
        """Copy a checkpoint to BACKUP_DIR (typically Drive)."""
        if not BACKUP_DIR:
            return
        try:
            os.makedirs(BACKUP_DIR, exist_ok=True)
            t0 = time.time()
            shutil.copy2(path, os.path.join(BACKUP_DIR, os.path.basename(path)))
            dt = time.time() - t0
            if dt > 20:
                print(f"  (backup of {os.path.basename(path)} took {dt:.0f}s -- "
                      f"raise BACKUP_EVERY if this is eating your training time)")
        except OSError as e:
            # A Drive hiccup shouldn't kill an otherwise healthy run.
            print(f"  (backup to {BACKUP_DIR} failed: {e})")

    def save_resume(step, val_loss, do_backup):
        """last.pt: weights + optimizer, everything needed to continue.

        Adam keeps two extra tensors per parameter, so this file is ~3x the
        size of the weights alone (~600 MB at 50M params). It is written
        locally every eval, but only mirrored to Drive every BACKUP_EVERY
        evals -- copying that much over a network filesystem too often costs
        more training time than the extra safety is worth.
        """
        path = os.path.join(CHECKPOINT_DIR, "last.pt")
        torch.save(_payload(step, val_loss, with_optimizer=True), path)
        if do_backup:
            backup(path)

    def save_best(step, val_loss):
        """best_model.pt: weights only -- this is the artifact you keep.

        No optimizer state, so it is ~1/3 the size and cheap to mirror. It is
        all generate.py needs.
        """
        path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
        torch.save(_payload(step, val_loss, with_optimizer=False), path)
        backup(path)

    # -- training loop
    print(f"\nTraining from step {start_step:,} to {MAX_STEPS:,}\n")
    t_start   = time.time()
    t_log     = time.time()
    running   = 0.0
    deadline  = t_start + MAX_MINUTES * 60 if MAX_MINUTES else None
    step      = start_step
    n_evals   = 0

    while step < MAX_STEPS:
        lr = lr_at(step)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        for micro in range(GRAD_ACCUM):
            x, y = get_batch(train_data, BATCH_SIZE, MAX_SEQ, DEVICE)
            with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                logits = model(x)
                loss   = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
                loss   = loss / GRAD_ACCUM
            scaler.scale(loss).backward()
            running += loss.item()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        step += 1

        if step % LOG_INTERVAL == 0:
            dt   = time.time() - t_log
            tps  = LOG_INTERVAL * TOKENS_PER_STEP / max(dt, 1e-9)
            done = (step - start_step) / max(MAX_STEPS - start_step, 1)
            eta  = (time.time() - t_start) * (1 - done) / max(done, 1e-9)
            print(f"step {step:>6}/{MAX_STEPS} | loss {running / LOG_INTERVAL:.4f} | "
                  f"lr {lr:.2e} | {tps / 1e3:.0f}k tok/s | eta {eta / 60:.0f}m")
            running, t_log = 0.0, time.time()

        if step % EVAL_INTERVAL == 0 or step == MAX_STEPS:
            n_evals += 1
            losses = estimate_loss(model, splits, criterion, vocab_size)
            ppl    = math.exp(min(losses["val"], 20))
            marker = ""
            if losses["val"] < best_val:
                best_val = losses["val"]
                save_best(step, losses["val"])
                marker = "  <- best"
            save_resume(step, losses["val"],
                        do_backup=(n_evals % BACKUP_EVERY == 0 or step == MAX_STEPS))
            print(f"  eval @ {step}: train {losses['train']:.4f} | "
                  f"val {losses['val']:.4f} | ppl {ppl:.1f}{marker}")
            t_log = time.time()

        if deadline and time.time() > deadline:
            print(f"\nHit the {MAX_MINUTES}-minute budget at step {step:,}.")
            losses = estimate_loss(model, splits, criterion, vocab_size)
            if losses["val"] < best_val:
                best_val = losses["val"]
                save_best(step, losses["val"])
            # Always mirror on the way out -- this is exactly the moment the
            # session is about to end.
            save_resume(step, losses["val"], do_backup=True)
            print(f"Resume by running this again: {step:,}/{MAX_STEPS:,} steps done "
                  f"({100 * step / MAX_STEPS:.0f}%), val {losses['val']:.4f}")
            break

    mins = (time.time() - t_start) / 60
    print(f"\nDone. {step - start_step:,} steps in {mins:.1f} min.")
    if math.isfinite(best_val):
        print(f"Best val loss: {best_val:.4f} "
              f"(perplexity {math.exp(min(best_val, 20)):.1f})")
    else:
        print(f"Stopped before the first validation pass "
              f"(EVAL_INTERVAL is {EVAL_INTERVAL} steps).")
    print(f"Checkpoints in {CHECKPOINT_DIR}")


if __name__ == "__main__":
    main()
