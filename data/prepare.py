#!/usr/bin/env python3
"""
Build a training-ready dataset: stream text from one or more sources, train a
byte-level BPE tokenizer on a sample, and write token ids to flat binary files.

    python data/prepare.py                              # default mix, 1B tokens
    python data/prepare.py --tokens 300                 # smaller/faster
    python data/prepare.py --mix stories                # TinyStories only
    python data/prepare.py --text-file my.txt --name mydata

Output lands in data/<name>/ :

    tokenizer.json  byte-level BPE trained on this mix
    train.bin       token ids, uint16, no header -- read with np.memmap
    val.bin         held-out token ids
    meta.json       vocab size, token counts, and the exact mix used

DESIGN NOTES

Data is streamed, encoded and written in one pass. Nothing stages a multi-GB
raw.txt to disk, and encoding runs in a worker pool that consumes documents as
they arrive -- so the download and the tokenization overlap instead of running
back to back.

Token ids are uint16 (valid while the vocabulary is under 65,536). A Python
list of 1B ints would need ~28 GB of RAM; as uint16 on disk it is 2 GB, and
np.memmap lets training read random slices without loading any of it.
"""

import os
import sys
import json
import time
import random
import argparse
import multiprocessing as mp

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenizer.bpe_tokenizer import BPETokenizer, BOS_ID, EOS_ID  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# -- Dataset mixes -----------------------------------------------------
# Each source is (hub_id, config, split, text_column, weight).
#
# Why this mix: Hugging Face's SmolLM work found that small models learn far
# more per token from clean, well-structured prose than from raw web scrape.
# Cosmopedia-v2 is synthetic textbooks and stories; FineWeb-Edu-Dedup is real
# web text filtered by an educational-quality classifier. TinyStories is kept
# as a small fluency component -- it is what taught the first model to write
# grammatical sentences at all.
MIXES = {
    "general": [
        ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "train", "text", 0.50),
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2",     "train", "text", 0.40),
        ("roneneldan/TinyStories",       None,               "train", "text", 0.10),
    ],
    "web": [
        ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "train", "text", 1.0),
    ],
    "stories": [
        ("roneneldan/TinyStories", None, "train", "text", 1.0),
    ],
}


# -- Streaming ---------------------------------------------------------
def open_sources(sources):
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("The 'datasets' package is required.\n"
                 "Install it with:  pip install datasets")

    streams, weights, labels = [], [], []
    for hub_id, config, split, column, weight in sources:
        label = f"{hub_id}" + (f"/{config}" if config else "")
        print(f"  opening {label} (weight {weight})")
        ds = load_dataset(hub_id, config, split=split, streaming=True)
        streams.append((iter(ds), column))
        weights.append(weight)
        labels.append(label)
    return streams, weights, labels


def weighted_documents(sources, seed=1234):
    """Yield documents from several streams, sampled by weight.

    Written by hand rather than with datasets.interleave_datasets so it works
    across library versions and so the mixing logic is visible. A source that
    runs dry is dropped and the remaining weights renormalise themselves.
    """
    streams, weights, labels = open_sources(sources)
    rng    = random.Random(seed)
    counts = [0] * len(streams)

    while streams:
        i = rng.choices(range(len(streams)), weights=weights)[0]
        it, column = streams[i]
        try:
            row = next(it)
        except StopIteration:
            print(f"  source exhausted: {labels[i]} ({counts[i]:,} documents)")
            del streams[i], weights[i], labels[i], counts[i]
            continue
        text = (row.get(column) or "").strip()
        if text:
            counts[i] += 1
            yield text

    print("  all sources exhausted")


def local_documents(path):
    """Yield blank-line-separated documents from a local text file."""
    buf = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                buf.append(line)
            elif buf:
                doc = "".join(buf).strip()
                buf = []
                if doc:
                    yield doc
    if buf:
        doc = "".join(buf).strip()
        if doc:
            yield doc


def document_source(args):
    if args.text_file:
        return lambda: local_documents(args.text_file)
    sources = MIXES[args.mix]
    return lambda: weighted_documents(sources, seed=args.seed)


# -- Step 1: tokenizer -------------------------------------------------
def build_tokenizer(make_stream, out_dir, vocab_size, sample_mb, min_freq, force):
    tok_path = os.path.join(out_dir, "tokenizer.json")

    if os.path.exists(tok_path) and not force:
        try:
            tok = BPETokenizer.load(tok_path)
            if len(tok) == vocab_size:
                print(f"Reusing existing tokenizer ({len(tok):,} tokens)")
                return tok, tok_path
            print(f"Existing tokenizer has {len(tok):,} tokens, want {vocab_size:,}; retraining.")
        except Exception as e:
            print(f"Could not reuse tokenizer ({e}); retraining.")

    target = int(sample_mb * 1e6)
    print(f"\nCollecting a {sample_mb:.0f} MB sample to learn merges from...")
    parts, total = [], 0
    for doc in make_stream():
        parts.append(doc)
        total += len(doc)
        if total >= target:
            break
    sample = "\n\n".join(parts)
    del parts
    print(f"  sample: {len(sample) / 1e6:.1f} MB, {total // 1000:,}k characters")

    print(f"Training byte-level BPE to {vocab_size:,} tokens...")
    t0  = time.time()
    tok = BPETokenizer(vocab_size=vocab_size)
    tok.train(sample, min_freq=min_freq)
    print(f"  trained in {time.time() - t0:.0f}s")
    del sample

    tok.save(tok_path)
    return tok, tok_path


# -- Step 2: encode ----------------------------------------------------
_WORKER_TOK = None


def _init_worker(tok_path):
    global _WORKER_TOK
    _WORKER_TOK = BPETokenizer.load(tok_path)


def _encode_batch(docs):
    """Encode a batch of documents, each wrapped in <|bos|> ... <|eos|>."""
    out = []
    for doc in docs:
        out.append(BOS_ID)
        out.extend(_WORKER_TOK.encode_ordinary(doc))
        out.append(EOS_ID)
    return np.asarray(out, dtype=np.uint16)


def batched(iterable, n):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= n:
            yield batch
            batch = []
    if batch:
        yield batch


def encode_to_bins(make_stream, tok_path, out_dir, target_tokens,
                   val_frac, workers, docs_per_batch=200):
    """Encode until target_tokens, writing train.bin then val.bin in one pass."""
    train_path = os.path.join(out_dir, "train.bin")
    val_path   = os.path.join(out_dir, "val.bin")

    n_val   = min(int(target_tokens * val_frac), 5_000_000)
    n_train = target_tokens - n_val

    written, n_docs, t0 = 0, 0, time.time()
    f_train = open(train_path, "wb")
    f_val   = open(val_path, "wb")

    def write(arr):
        """Route tokens into train.bin until it is full, then val.bin."""
        nonlocal written
        if written < n_train:
            head = arr[: n_train - written]
            head.tofile(f_train)
            arr = arr[len(head):]
            written += len(head)
        if len(arr):
            arr.tofile(f_val)
            written += len(arr)

    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    pool = ctx.Pool(workers, initializer=_init_worker, initargs=(tok_path,))
    try:
        stream = batched(make_stream(), docs_per_batch)
        for arr in pool.imap(_encode_batch, stream, chunksize=1):
            write(arr)
            n_docs += docs_per_batch
            if n_docs % (docs_per_batch * 50) == 0:
                rate = written / max(time.time() - t0, 1e-9)
                eta  = (target_tokens - written) / max(rate, 1)
                print(f"  {written / 1e6:8.1f}M / {target_tokens / 1e6:.0f}M tokens | "
                      f"{n_docs:,} docs | {rate / 1e3:.0f}k tok/s | eta {eta / 60:.0f}m")
            if written >= target_tokens:
                break
    finally:
        pool.terminate()
        pool.join()
        f_train.close()
        f_val.close()

    actual_train = os.path.getsize(train_path) // 2
    actual_val   = os.path.getsize(val_path) // 2
    print(f"Encoded {written:,} tokens from ~{n_docs:,} documents "
          f"in {(time.time() - t0) / 60:.1f} min")
    if written < target_tokens:
        print(f"NOTE: sources ran dry at {written:,} tokens, short of the "
              f"{target_tokens:,} requested.")
    return actual_train, actual_val, n_docs


# -- Main --------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mix", default="general", choices=sorted(MIXES),
                   help="which dataset mix to stream (default: general)")
    p.add_argument("--text-file", default=None,
                   help="use a local .txt file instead (documents separated by blank lines)")
    p.add_argument("--name", default=None, help="output folder under data/")
    p.add_argument("--tokens", type=float, default=1000,
                   help="how many MILLION tokens to build (default: 1000 = 1B)")
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--tokenizer-sample-mb", type=float, default=30,
                   help="how much text to learn the merges from (default: 30)")
    p.add_argument("--min-freq", type=int, default=2,
                   help="ignore pre-tokens rarer than this when learning merges")
    p.add_argument("--val-frac", type=float, default=0.005)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)),
                   help="encoding processes (default: number of CPUs)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--force", action="store_true", help="retrain the tokenizer")
    args = p.parse_args()

    name = args.name or (
        os.path.splitext(os.path.basename(args.text_file))[0]
        if args.text_file else args.mix
    )
    out_dir = os.path.join(HERE, name)
    os.makedirs(out_dir, exist_ok=True)
    target_tokens = int(args.tokens * 1e6)

    print(f"Output directory: {out_dir}")
    print(f"Target: {target_tokens:,} tokens | vocab {args.vocab_size:,} | "
          f"{args.workers} encoding workers")

    make_stream   = document_source(args)
    tok, tok_path = build_tokenizer(make_stream, out_dir, args.vocab_size,
                                    args.tokenizer_sample_mb, args.min_freq,
                                    args.force)

    print("\nEncoding (download and tokenization overlap)...")
    n_train, n_val, n_docs = encode_to_bins(
        make_stream, tok_path, out_dir, target_tokens,
        args.val_frac, args.workers)

    meta = {
        "name": name,
        "mix": args.text_file or args.mix,
        "sources": ([{"hub_id": s[0], "config": s[1], "weight": s[4]}
                     for s in MIXES[args.mix]] if not args.text_file else None),
        "vocab_size": len(tok),
        "byte_level": True,
        "train_tokens": int(n_train),
        "val_tokens": int(n_val),
        "documents": int(n_docs),
        "dtype": "uint16",
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 60)
    print(f"  dataset        {name}")
    print(f"  vocab          {meta['vocab_size']:,}")
    print(f"  train tokens   {n_train:,}")
    print(f"  val tokens     {n_val:,}")
    print(f"  on disk        {(n_train + n_val) * 2 / 1e9:.2f} GB")
    print("=" * 60)
    print(f'\nSet DATASET = "{name}" in config.py, then run: python train.py')


if __name__ == "__main__":
    main()
