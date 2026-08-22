# generate.py
import os

import torch

from config import *
from tokenizer.bpe_tokenizer import BPETokenizer, BOS_ID, EOS_ID
from model.transformer import TinyTransformer


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=100,
             temperature=0.8, top_k=40, top_p=0.9, stop_at_eos=True):
    """Sample a continuation of `prompt`.

    top_k / top_p keep the model from picking absurd low-probability tokens,
    which a plain multinomial sample (the old behaviour) does constantly on a
    model this small. Set either to None to disable it.
    """
    model.eval()
    ids = [BOS_ID] + tokenizer.encode_ordinary(prompt)
    x   = torch.tensor([ids], dtype=torch.long, device=DEVICE)

    for _ in range(max_new_tokens):
        x_cond = x[:, -MAX_SEQ:]
        logits = model(x_cond)[:, -1, :] / max(temperature, 1e-5)

        if top_k:
            k = min(top_k, logits.size(-1))
            kth = torch.topk(logits, k).values[..., -1, None]
            logits = logits.masked_fill(logits < kth, float("-inf"))

        if top_p:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            probs = torch.softmax(sorted_logits, dim=-1)
            cutoff = probs.cumsum(dim=-1) - probs > top_p
            sorted_logits = sorted_logits.masked_fill(cutoff, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(
                -1, sorted_idx, sorted_logits)

        probs   = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)

        if stop_at_eos and next_id.item() == EOS_ID:
            break
        x = torch.cat([x, next_id], dim=1)

    # Only decode what was generated after the prompt, plus the prompt itself.
    return tokenizer.decode(x[0].tolist())


def load_model(tokenizer, path=None):
    path = path or os.path.join(CHECKPOINT_DIR, "best_model.pt")
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)

    # Checkpoints now carry their own config, so generate.py can never
    # silently build a model whose shape disagrees with the weights.
    if isinstance(ckpt, dict) and "model" in ckpt:
        cfg   = ckpt.get("config", {})
        model = TinyTransformer(vocab_size=ckpt["vocab_size"], **cfg).to(DEVICE)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded {os.path.basename(path)} | dataset {ckpt.get('dataset', '?')} "
              f"| step {ckpt.get('step', '?')} "
              f"| val loss {ckpt.get('val_loss', float('nan')):.4f}")
    else:  # a bare state_dict from an older run
        model = TinyTransformer(
            vocab_size=len(tokenizer), d_model=D_MODEL, n_heads=N_HEADS,
            n_layers=N_LAYERS, d_ff=D_FF, max_seq=MAX_SEQ,
        ).to(DEVICE)
        model.load_state_dict(ckpt)
    return model


DEFAULT_PROMPTS = {
    "tinystories": [
        "Once upon a time, there was a little girl named Lily.",
        "Tom and his dog went to the park. Suddenly,",
        "One day, a tiny cat found a big box.",
    ],
    "bigcats": [
        "The tiger is known for",
        "Lions live in",
        "The cheetah can run",
    ],
}


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("prompt", nargs="*", help="prompt text (default: a few samples)")
    p.add_argument("--tokens", type=int, default=150)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--checkpoint", default=None)
    args = p.parse_args()

    tok   = BPETokenizer.load(TOKENIZER_PATH)
    model = load_model(tok, args.checkpoint)

    prompts = ([" ".join(args.prompt)] if args.prompt
               else DEFAULT_PROMPTS.get(DATASET, ["Once upon a time,"]))

    for text in prompts:
        print(f"\n--- prompt: {text}")
        print(generate(model, tok, text, max_new_tokens=args.tokens,
                       temperature=args.temperature,
                       top_k=args.top_k or None, top_p=args.top_p or None))
