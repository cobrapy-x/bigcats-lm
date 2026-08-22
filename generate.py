# generate.py
"""
Sample text from a trained checkpoint.

Generation uses the model's KV-cache: each new token attends over cached keys
and values instead of re-running the whole prompt, so producing n tokens costs
O(n) rather than O(n^2). On a long prompt that is the difference between a
noticeable pause and instant output -- and it is what will make an interactive
web demo feel responsive.
"""

import os
import sys

import torch
import torch.nn.functional as F

from config import *
from tokenizer.bpe_tokenizer import BPETokenizer, BOS_ID, EOS_ID
from model.transformer import GPT


def _filter_logits(logits, top_k=None, top_p=None):
    """Zero out implausible tokens before sampling.

    A model this size puts a small amount of probability on a great many silly
    tokens. Summed over thousands of options that tail is large enough to get
    picked regularly, and one bad token derails everything after it. top_k caps
    the number of candidates; top_p (nucleus) keeps only the smallest set whose
    probabilities sum to p.
    """
    if top_k:
        k   = min(top_k, logits.size(-1))
        kth = torch.topk(logits, k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))

    if top_p and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs  = torch.softmax(sorted_logits, dim=-1)
        cutoff = probs.cumsum(dim=-1) - probs > top_p
        sorted_logits = sorted_logits.masked_fill(cutoff, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)

    return logits


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=200, temperature=0.8,
             top_k=50, top_p=0.95, repetition_penalty=1.05,
             stop_at_eos=True, stream=False):
    """Continue `prompt`. Yields nothing; returns the full decoded string."""
    model.eval()
    ids = [BOS_ID] + tokenizer.encode_ordinary(prompt)
    x   = torch.tensor([ids], dtype=torch.long, device=DEVICE)

    # Feed the whole prompt once to build the cache, then one token at a time.
    logits, past = model(x[:, -MAX_SEQ:], use_cache=True)
    generated = []

    for _ in range(max_new_tokens):
        step_logits = logits[:, -1, :].float()

        if repetition_penalty and repetition_penalty != 1.0 and generated:
            # Discourage the model from looping on what it just said.
            recent = torch.tensor(sorted(set(generated[-64:])), device=DEVICE)
            vals   = step_logits[0, recent]
            step_logits[0, recent] = torch.where(
                vals > 0, vals / repetition_penalty, vals * repetition_penalty)

        step_logits = step_logits / max(temperature, 1e-5)
        step_logits = _filter_logits(step_logits, top_k, top_p)

        probs   = torch.softmax(step_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        tid     = int(next_id.item())

        if stop_at_eos and tid == EOS_ID:
            break

        generated.append(tid)
        if stream:
            sys.stdout.write(tokenizer.decode([tid]))
            sys.stdout.flush()

        # The cache holds every past key/value. Once it reaches the trained
        # context length, drop the oldest entries so it stays bounded.
        if past[0][0].size(2) >= MAX_SEQ:
            past = [(k[:, :, -MAX_SEQ + 1:], v[:, :, -MAX_SEQ + 1:]) for k, v in past]

        logits, past = model(next_id, past_kvs=past, use_cache=True)

    if stream:
        print()
    return prompt + tokenizer.decode(generated)


def load_model(tokenizer=None, path=None):
    path = path or os.path.join(CHECKPOINT_DIR, "best_model.pt")
    if not os.path.exists(path):
        raise SystemExit(f"No checkpoint at {path}. Train one first: python train.py")

    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    if not (isinstance(ckpt, dict) and "model" in ckpt):
        raise SystemExit(
            f"{path} is from an older version of this project and does not "
            f"match the current architecture. Retrain, or check out the older code."
        )

    cfg   = dict(ckpt.get("config", {}))
    model = GPT(vocab_size=ckpt["vocab_size"], **cfg).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded {os.path.basename(path)} | dataset {ckpt.get('dataset', '?')} "
          f"| step {ckpt.get('step', '?'):,} "
          f"| val loss {ckpt.get('val_loss', float('nan')):.4f} "
          f"| {model.count_params():,} params")
    return model


DEFAULT_PROMPTS = [
    "The best way to learn a new language is",
    "Photosynthesis is the process by which",
    "Once upon a time, in a small village by the sea,",
    "In 1969, the first humans landed on the Moon because",
]


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("prompt", nargs="*", help="prompt text (default: a few samples)")
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--chat", action="store_true",
                   help="interactive loop: type prompts until you quit")
    args = p.parse_args()

    tok   = BPETokenizer.load(TOKENIZER_PATH)
    model = load_model(tok, args.checkpoint)

    kw = dict(max_new_tokens=args.tokens, temperature=args.temperature,
              top_k=args.top_k or None, top_p=args.top_p or None,
              repetition_penalty=args.repetition_penalty)

    if args.chat:
        print("\nType a prompt and press Enter. Ctrl-C or an empty line to quit.\n")
        while True:
            try:
                text = input(">>> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                break
            print()
            generate(model, tok, text, stream=True, **kw)
            print()
    else:
        prompts = [" ".join(args.prompt)] if args.prompt else DEFAULT_PROMPTS
        for text in prompts:
            print(f"\n--- {text}")
            print(generate(model, tok, text, **kw))
