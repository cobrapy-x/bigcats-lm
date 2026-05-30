# generate.py
import torch
from config import *
from tokenizer.bpe_tokenizer import BPETokenizer
from model.transformer import TinyTransformer

def generate(model, tokenizer, prompt, max_new_tokens=100, temperature=0.8):
    model.eval()
    ids = tokenizer.encode(prompt)
    x   = torch.tensor([ids], dtype=torch.long).to(DEVICE)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            x_cond = x[:, -MAX_SEQ:]
            logits  = model(x_cond)
            logits  = logits[:, -1, :] / temperature
            probs   = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            x       = torch.cat([x, next_id], dim=1)

    return tokenizer.decode(x[0].tolist())

if __name__ == "__main__":
    tok = BPETokenizer.load(TOKENIZER_PATH)
    model = TinyTransformer(
        vocab_size=VOCAB_SIZE, d_model=D_MODEL, n_heads=N_HEADS,
        n_layers=N_LAYERS, d_ff=D_FF, max_seq=MAX_SEQ
    ).to(DEVICE)
    model.load_state_dict(torch.load(
        f"{CHECKPOINT_DIR}/best_model.pt", map_location=DEVICE
    ))

    prompts = [
        "The tiger is known for",
        "Lions live in",
        "The cheetah can run",
    ]
    for p in prompts:
        print(f"\nPrompt: {p}")
        print(generate(model, tok, p, max_new_tokens=80))