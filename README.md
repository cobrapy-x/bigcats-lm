# bigcats-lm

A ~50M parameter language model trained from scratch. Custom byte-level BPE
tokenizer, custom transformer, no pretrained weights and no Hugging Face model
code — every component in this repo is implemented here.

> The name is historical: the first version trained on Wikipedia articles about
> big cats. It is now a general-purpose model.

| | |
|---|---|
| Parameters | ~50M (`d_model` 640, 8 layers, 10 heads, SwiGLU) |
| Context | 512 tokens |
| Vocabulary | 16,384 byte-level BPE |
| Architecture | RoPE, RMSNorm, SwiGLU, no biases, tied embeddings, KV-cache |
| Data | ~1B tokens — FineWeb-Edu + Cosmopedia-v2 + TinyStories |
| Training | ~5-6 hours on a free Colab T4, across 2-3 sessions |

## Quick start

**Colab** — open `bigcats_colab.ipynb`, set Runtime → T4 GPU, run the cells.
Training spans several sessions; re-run the train cell until it reports 100%.

**Local**

```bash
pip install -r requirements.txt
python data/prepare.py            # stream + tokenize ~1B tokens
python train.py                   # train
python generate.py --chat         # interactive
```

## Pipeline

```
data/prepare.py   streamed text  ->  tokenizer.json + train.bin + val.bin + meta.json
train.py          bins           ->  checkpoints/best_model.pt, checkpoints/last.pt
generate.py       checkpoint + tokenizer -> text
```

`config.py` holds every setting, and most accept an environment-variable
override so you can vary a run without editing the file:

```bash
BACKUP_DIR=/content/drive/MyDrive/bigcats-lm/checkpoints MAX_MINUTES=150 python train.py
BATCH_SIZE=12 GRAD_ACCUM=4 python train.py     # if you hit OOM
```

The model's vocabulary size is read from the dataset's `meta.json`, so the
embedding table can never silently disagree with the tokenizer.

## Architecture

Modern decoder-only transformer. What each choice replaced, and why:

| Component | Instead of | Why |
| --- | --- | --- |
| **RoPE** | learned position embeddings | Rotates queries/keys by an angle proportional to position, so attention depends on *relative* distance. Zero parameters, and it does not hard-stop at `max_seq`. |
| **RMSNorm** | LayerNorm | Drops the mean-centring, which turned out to do almost nothing. Faster, same quality. |
| **SwiGLU** | GELU MLP | A gate branch multiplies an up branch, letting the layer suppress features per-dimension. Three matrices instead of two, so `d_ff` is ~2/3 of the usual 4x. |
| **No biases** | biases everywhere | At this scale they add parameters and memory traffic and nothing else. |
| **KV-cache** | recompute every step | Generation goes from O(n²) to O(n). Measured ~7x faster on a 200-token sample. |

## Tokenizer

Byte-level BPE, in the style of GPT-2.

- **256 base symbols — one per byte.** Text is UTF-8 encoded first, so no input
  can ever be out-of-vocabulary. `encode` → `decode` is always lossless, on any
  Unicode, including text no character of which appeared in training.
- Bytes are mapped to printable stand-in characters (space → `Ġ`, newline →
  `Ċ`) so tokens stay ordinary strings and the vocab file stays readable.
- **Merge training keeps pair counts incrementally**, using a lazy max-heap and
  a pair→word index rather than recounting the corpus for every merge.
  A 16,384-token vocabulary trains on a 30 MB sample in about 10 seconds.
- **Encoding applies merges by rank with a per-word cache**, so cost scales with
  word length, not vocabulary size.
- Special tokens have fixed ids: `<|pad|>`=0, `<|unk|>`=1, `<|bos|>`=2, `<|eos|>`=3.

```bash
python -m tokenizer.bpe_tokenizer     # self-test
```

## Data

`data/prepare.py` streams several sources at weighted proportions, encoding as
documents arrive so download and tokenization overlap.

```bash
python data/prepare.py                      # default mix, 1B tokens
python data/prepare.py --tokens 300         # smaller
python data/prepare.py --mix web            # FineWeb-Edu only
python data/prepare.py --text-file my.txt --name mydata
```

The default mix is 50% FineWeb-Edu-Dedup, 40% Cosmopedia-v2, 10% TinyStories.
Hugging Face's SmolLM work found small models learn far more per token from
clean, well-structured prose than from raw web scrape, which is why synthetic
textbooks make up so much of it.

Token ids are stored as raw `uint16` and read with `np.memmap`. A Python list
of 1B ints would need ~28 GB of RAM; as uint16 on disk it is 2 GB, and training
reads random slices without loading any of it.

## Training

Step-based, not epoch-based — with a billion tokens you may never complete a
pass, and steps make the LR schedule and checkpointing straightforward.
Linear warmup then cosine decay to `MIN_LR`.

**Multi-session runs.** Set `MAX_MINUTES` and training stops cleanly at the
limit, having saved everything. Re-running continues from where it stopped:

- `last.pt` — weights + optimizer state, everything needed to resume (~574 MB)
- `best_model.pt` — weights only, the artifact you keep (~192 MB)

`BACKUP_DIR` mirrors both to Google Drive. `last.pt` is mirrored every
`BACKUP_EVERY` evals rather than every eval, because copying 574 MB over a
network filesystem too often costs more training time than it saves.

Keep `CHECKPOINT_DIR` and the `.bin` files on **local disk**, never on Drive.

## How much data does a model this size need?

Roughly **20 tokens per parameter**. 50M parameters wants ~1B tokens, which is
what the default config trains on. `train.py` prints how many passes your
settings imply, so you can see which side of that you are on.

If train and val loss track each other closely, the model is capacity-limited —
make it bigger. If val lags well behind train, it is memorising — get more data.

## Credits

- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) — Eldan & Li, [paper](https://arxiv.org/abs/2305.07759) (CDLA-Sharing-1.0)
- [SmolLM-Corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) — Hugging Face (ODC-BY), containing Cosmopedia-v2 and FineWeb-Edu-Dedup
- Architecture follows the LLaMA line of work; the training loop's structure owes a lot to nanoGPT.
