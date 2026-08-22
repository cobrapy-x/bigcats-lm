#!/usr/bin/env python3
"""
Build a training-ready dataset: download text, train the BPE tokenizer on a
sample, and write the token ids to flat binary files.

    python data/prepare.py                          # TinyStories, 250 MB
    python data/prepare.py --mb 500                 # more data
    python data/prepare.py --dataset bigcats        # the original corpus
    python data/prepare.py --text-file my.txt --name mydata

Output lands in data/<name>/ :

    raw.txt        the text that was collected (so you can re-tokenize later
                   without downloading again)
    tokenizer.json the BPE tokenizer trained on this dataset
    train.bin      token ids, uint16, no header -- read with np.memmap
    val.bin        held-out token ids
    meta.json      vocab size, token counts, which dataset this came from

WHY .bin FILES INSTEAD OF tokens.pt

The old pipeline built a Python list of every token id and then torch.save'd
it. A Python int costs ~28 bytes plus 8 for the list slot, so 60M tokens would
need roughly 2 GB of RAM -- more than a free Colab VM has. Stored as uint16 the
same data is 120 MB on disk, and np.memmap lets training read random slices
straight from disk without loading any of it into RAM.

uint16 is safe as long as the vocabulary stays under 65,536 tokens.
"""

import os
import sys
import json
import time
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenizer.bpe_tokenizer import BPETokenizer, BOS_ID, EOS_ID  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

HF_DATASETS = {
    # name -> (hub id, split, text column)
    "tinystories": ("roneneldan/TinyStories", "train", "text"),
}


# -- Step 1: collect raw text -----------------------------------------
def stream_hf_dataset(hub_id, split, column, target_bytes, out_path):
    """Stream documents from a Hugging Face dataset until we have enough.

    Streaming matters here: the full TinyStories repo is several GB, but we
    only want a couple of hundred MB, and Colab disk is not free.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit(
            "The 'datasets' package is required to download this dataset.\n"
            "Install it with:  pip install datasets"
        )

    print(f"Streaming {hub_id} [{split}] until {target_bytes / 1e6:.0f} MB collected...")
    ds = load_dataset(hub_id, split=split, streaming=True)

    written, n_docs, t0 = 0, 0, time.time()
    with open(out_path, "w", encoding="utf-8") as f:
        for row in ds:
            text = (row[column] or "").strip()
            if not text:
                continue
            # A blank line between documents; prepare.py splits on it later.
            f.write(text + "\n\n")
            written += len(text) + 2
            n_docs  += 1
            if n_docs % 20000 == 0:
                rate = written / 1e6 / max(time.time() - t0, 1e-9)
                print(f"  {written / 1e6:7.1f} MB | {n_docs:,} documents | {rate:.1f} MB/s")
            if written >= target_bytes:
                break

    print(f"Collected {written / 1e6:.1f} MB in {n_docs:,} documents "
          f"({time.time() - t0:.0f}s) -> {out_path}")
    return out_path


def collect_raw(args, out_dir):
    raw_path = os.path.join(out_dir, "raw.txt")

    if args.text_file:
        src = os.path.abspath(args.text_file)
        if not os.path.exists(src):
            sys.exit(f"No such file: {src}")
        if os.path.abspath(raw_path) != src:
            print(f"Copying {src} -> {raw_path}")
            with open(src, encoding="utf-8") as fin, \
                 open(raw_path, "w", encoding="utf-8") as fout:
                for chunk in iter(lambda: fin.read(1 << 20), ""):
                    fout.write(chunk)
        return raw_path

    if os.path.exists(raw_path) and not args.force:
        size = os.path.getsize(raw_path)
        print(f"Reusing existing {raw_path} ({size / 1e6:.1f} MB). "
              f"Pass --force to re-download.")
        return raw_path

    hub_id, split, column = HF_DATASETS[args.dataset]
    return stream_hf_dataset(hub_id, split, column,
                             int(args.mb * 1e6), raw_path)


# -- Step 2: train the tokenizer --------------------------------------
def build_tokenizer(raw_path, out_dir, vocab_size, sample_mb, force):
    tok_path = os.path.join(out_dir, "tokenizer.json")

    if os.path.exists(tok_path) and not force:
        try:
            tok = BPETokenizer.load(tok_path)
            if len(tok) == vocab_size or tok.vocab_size == vocab_size:
                print(f"Reusing existing tokenizer ({len(tok)} tokens)")
                return tok, tok_path
            print("Vocab size changed; retraining tokenizer.")
        except Exception as e:
            print(f"Could not reuse tokenizer ({e}); retraining.")

    # BPE merges are learned from *statistics*, so a representative sample is
    # as good as the whole corpus and vastly faster. A few tens of MB is more
    # than enough to find several thousand merges.
    n = int(sample_mb * 1e6)
    with open(raw_path, encoding="utf-8") as f:
        sample = f.read(n)
    print(f"Training tokenizer on a {len(sample) / 1e6:.1f} MB sample, "
          f"target vocab {vocab_size}...")

    t0  = time.time()
    tok = BPETokenizer(vocab_size=vocab_size)
    tok.train(sample)
    print(f"  trained in {time.time() - t0:.1f}s")
    tok.save(tok_path)
    return tok, tok_path


# -- Step 3: encode to .bin -------------------------------------------
def encode_to_bin(raw_path, tok, out_dir, docs_per_chunk=5000):
    """Encode every document and stream the ids straight to disk."""
    if len(tok) > 65535:
        sys.exit(f"Vocab of {len(tok)} needs uint32; this script assumes uint16.")

    tmp_path = os.path.join(out_dir, "_all.bin")
    total, n_docs, t0 = 0, 0, time.time()
    size = os.path.getsize(raw_path)
    # Count characters as we go. fin.tell() is not allowed while iterating a
    # text file line by line, and for English text chars ~= bytes anyway.
    seen = 0

    with open(raw_path, encoding="utf-8") as fin, open(tmp_path, "wb") as fout:
        buf, ids = [], []

        def flush():
            nonlocal ids, total
            if ids:
                np.asarray(ids, dtype=np.uint16).tofile(fout)
                total += len(ids)
                ids = []

        for line in fin:
            seen += len(line)
            if line.strip():
                buf.append(line)
                continue
            if buf:
                doc = "".join(buf).strip()
                buf = []
                if doc:
                    # Each document is wrapped in <BOS> ... <EOS> so the model
                    # learns where a story starts and stops.
                    ids.append(BOS_ID)
                    ids.extend(tok.encode_ordinary(doc))
                    ids.append(EOS_ID)
                    n_docs += 1
                    if n_docs % docs_per_chunk == 0:
                        flush()
                        print(f"  {seen / 1e6:7.1f}/{size / 1e6:.0f} MB | "
                              f"{n_docs:,} docs | {total:,} tokens | "
                              f"{time.time() - t0:.0f}s")
        if buf:
            doc = "".join(buf).strip()
            if doc:
                ids.append(BOS_ID)
                ids.extend(tok.encode_ordinary(doc))
                ids.append(EOS_ID)
                n_docs += 1
        flush()

    print(f"Encoded {n_docs:,} documents -> {total:,} tokens "
          f"in {time.time() - t0:.0f}s")
    return tmp_path, total, n_docs


def split_train_val(tmp_path, out_dir, total):
    """Hold out a tail slice for validation."""
    frac  = 0.05 if total < 2_000_000 else 0.01
    n_val = min(int(total * frac), 2_000_000)
    n_val = max(n_val, 1)
    n_train = total - n_val

    all_ids = np.memmap(tmp_path, dtype=np.uint16, mode="r", shape=(total,))
    all_ids[:n_train].tofile(os.path.join(out_dir, "train.bin"))
    all_ids[n_train:].tofile(os.path.join(out_dir, "val.bin"))
    del all_ids
    os.remove(tmp_path)
    return n_train, n_val


# -- Main --------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="tinystories", choices=sorted(HF_DATASETS),
                   help="which Hugging Face dataset to stream")
    p.add_argument("--text-file", default=None,
                   help="use a local .txt file instead of downloading "
                        "(documents separated by blank lines)")
    p.add_argument("--name", default=None,
                   help="output folder name under data/ (default: dataset name)")
    p.add_argument("--mb", type=float, default=250,
                   help="how many MB of text to collect (default: 250, "
                        "which is roughly 60M tokens)")
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--tokenizer-sample-mb", type=float, default=20,
                   help="how much text to learn the merges from (default: 20)")
    p.add_argument("--force", action="store_true",
                   help="re-download and re-train even if outputs exist")
    args = p.parse_args()

    name    = args.name or (os.path.splitext(os.path.basename(args.text_file))[0]
                            if args.text_file else args.dataset)
    out_dir = os.path.join(HERE, name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output directory: {out_dir}\n")

    raw_path      = collect_raw(args, out_dir)
    tok, tok_path = build_tokenizer(raw_path, out_dir, args.vocab_size,
                                    args.tokenizer_sample_mb, args.force)

    print("\nEncoding corpus...")
    tmp_path, total, n_docs = encode_to_bin(raw_path, tok, out_dir)
    n_train, n_val = split_train_val(tmp_path, out_dir, total)

    raw_bytes = os.path.getsize(raw_path)
    meta = {
        "name": name,
        "source": args.text_file or HF_DATASETS[args.dataset][0],
        "vocab_size": len(tok),
        "train_tokens": int(n_train),
        "val_tokens": int(n_val),
        "documents": int(n_docs),
        "raw_bytes": int(raw_bytes),
        "chars_per_token": round(raw_bytes / max(total, 1), 3),
        "dtype": "uint16",
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 58)
    print(f"  dataset        {name}")
    print(f"  vocab          {meta['vocab_size']:,}")
    print(f"  train tokens   {n_train:,}")
    print(f"  val tokens     {n_val:,}")
    print(f"  compression    {meta['chars_per_token']} chars/token")
    print("=" * 58)
    print(f"\nSet DATASET = \"{name}\" in config.py, then run: python train.py")


if __name__ == "__main__":
    main()
