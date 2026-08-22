# bigcats-lm

A small GPT-style transformer language model trained from scratch. Custom BPE
tokenizer, custom transformer, no Hugging Face models, no pretrained weights.

Default setup: **~12M parameters** trained on **~60M tokens of TinyStories** —
2.1M synthetic children's stories written specifically so that models this
small can still produce coherent English. About **1–1.5 hours on a free
Colab T4**.

## Quick start (Colab)

Open `bigcats_colab.ipynb`, set **Runtime → Change runtime type → T4 GPU**,
and run the cells. It mounts Drive so the prepared dataset and checkpoints
survive disconnects.

## Quick start (local)

```bash
pip install -r requirements.txt

python data/prepare.py          # download + tokenize (~10-15 min, cached)
python train.py                 # train
python generate.py "Once upon a time"
```

## How the pipeline fits together

```
data/prepare.py   text  ->  tokenizer.json + train.bin + val.bin + meta.json
train.py          bins  ->  checkpoints/best_model.pt, checkpoints/last.pt
generate.py       checkpoint + tokenizer -> text
```

`config.py` holds every setting. `DATASET` picks which folder under `data/`
to train on, and the model's vocabulary size is read from that dataset's
`meta.json` — so the tokenizer and the embedding table can never disagree.

## Choosing a dataset

```bash
python data/prepare.py                     # TinyStories, 250 MB (default)
python data/prepare.py --mb 500            # more data
python data/prepare.py --text-file my.txt --name mydata   # your own corpus
```

Documents are separated by blank lines and each is wrapped in `<BOS> … <EOS>`.

The original Wikipedia big-cat articles are still in `data/raw/`. You can
train on them (`--text-file data/raw/bigcats_corpus.txt --name bigcats`), but
at ~69k tokens they are far too small for a model this size — useful mainly as
a fast smoke test.

### How much data do you actually need?

Rough guide: **~20 tokens per parameter**. A 12M-parameter model wants around
240M tokens to be well-trained. Far below that and it stays undertrained; many
repeated passes over a small corpus and it memorises instead of generalising.
`train.py` prints how many passes your settings imply, so you can see which
side you are on.

## Tuning

| Setting | What it does |
| --- | --- |
| `MAX_STEPS` | How long to train. Each step sees `BATCH_SIZE × MAX_SEQ` tokens. |
| `MAX_MINUTES` | Optional wall-clock stop. Handy on free Colab — it checkpoints and exits cleanly. |
| `BATCH_SIZE` / `GRAD_ACCUM` | Hitting out-of-memory? Halve `BATCH_SIZE` and double `GRAD_ACCUM` — same effective batch, less VRAM. |
| `D_MODEL` / `N_LAYERS` | Model size. `N_HEADS` must divide `D_MODEL` evenly. |
| `RESUME` | Continue from `checkpoints/last.pt`. On by default. |

## Storage format

Token ids are stored as raw `uint16` in `train.bin` / `val.bin` and read with
`np.memmap`. A Python list of 60M ints would need ~2 GB of RAM; the same data
as uint16 is 120 MB on disk and training reads random slices without loading
any of it. This is why the dataset size is limited by disk, not memory.

(`uint16` is valid while the vocabulary stays under 65,536 tokens.)

## Notes on the tokenizer

`tokenizer/bpe_tokenizer.py` is a from-scratch BPE implementation:

- **GPT-2-style pre-tokenization**, so punctuation, capitalisation and
  newlines survive. `encode` → `decode` is lossless.
- **Encoding uses merge ranks plus a per-word cache**, so cost depends on word
  length rather than vocabulary size.
- **Merge training keeps pair counts incrementally**, using a lazy max-heap
  and a pair→word index instead of recounting the whole corpus each merge.
  A 4096-token vocabulary trains on a 20 MB sample in a few seconds.
- **Whitespace is stored as visible markers** inside tokens (`Ġ` space,
  `Ċ` newline, `ĉ` tab), the same trick GPT-2 uses.
- **Special tokens have fixed ids**: `<PAD>`=0, `<UNK>`=1, `<BOS>`=2, `<EOS>`=3.
- Saved files carry a `format_version`; older files raise
  `TokenizerFormatError` rather than silently producing garbage.

Self-test:

```bash
python -m tokenizer.bpe_tokenizer
```

## Checkpoints

- `best_model.pt` — lowest validation loss so far
- `last.pt` — most recent, including optimizer state for resuming

Both store the model config and vocab size alongside the weights, so
`generate.py` rebuilds the right architecture without you keeping `config.py`
in sync by hand.

## Credits

TinyStories: Eldan & Li, *"TinyStories: How Small Can Language Models Be and
Still Speak Coherent English?"* (2023) —
[paper](https://arxiv.org/abs/2305.07759) ·
[dataset](https://huggingface.co/datasets/roneneldan/TinyStories) (CDLA-Sharing-1.0)
