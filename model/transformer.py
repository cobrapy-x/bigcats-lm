# model/transformer.py
"""
A decoder-only transformer using the components modern LLMs actually use.

WHAT CHANGED FROM THE CLASSIC GPT-2 STYLE BLOCK, AND WHY

  Learned position embeddings  ->  RoPE (rotary position embeddings)
      GPT-2 adds a learned vector per position, so position 500 is a parameter
      the model has to learn separately from position 499, and nothing works
      past max_seq. RoPE instead *rotates* the query and key vectors by an
      angle proportional to position. Attention then depends on the relative
      distance between two tokens, which is what actually matters, costs zero
      parameters, and extrapolates past the trained length far more gracefully.

  LayerNorm  ->  RMSNorm
      LayerNorm subtracts the mean and divides by the standard deviation.
      RMSNorm skips the mean entirely and just divides by the root-mean-square.
      It turns out the re-centring was doing almost nothing, and dropping it is
      meaningfully faster with no measurable quality cost.

  GELU MLP  ->  SwiGLU
      Instead of one projection through an activation, SwiGLU uses two: a
      "gate" branch through SiLU that multiplies an "up" branch. The gate lets
      the layer suppress or pass features per-dimension. Three matrices instead
      of two, so d_ff is scaled to about 2/3 to keep the parameter count level.

  Biases  ->  removed
      Every Linear here is bias-free. At this scale they contribute nothing but
      parameters and memory traffic.

  KV-cache added
      Generating token N used to re-run attention over all N tokens from
      scratch, making sampling O(n^2) overall. The cache keeps each layer's
      past keys and values so each new token is O(n). This is what makes
      interactive generation feel instant.

Used by LLaMA, Mistral, Qwen, Gemma and most current open models.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# -- Normalisation -----------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps    = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Compute in float32: in fp16 the sum of squares can overflow.
        dtype = x.dtype
        x     = x.float()
        x     = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.to(dtype)) * self.weight


# -- Rotary position embeddings ----------------------------------------
def build_rope_cache(head_dim, max_seq, base=10000.0, device=None):
    """Precompute cos/sin tables of shape (max_seq, head_dim)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t        = torch.arange(max_seq, device=device).float()
    freqs    = torch.outer(t, inv_freq)              # (T, head_dim/2)
    emb      = torch.cat((freqs, freqs), dim=-1)     # (T, head_dim)
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, cos, sin):
    """x: (B, n_heads, T, head_dim); cos/sin: (T, head_dim)."""
    cos = cos[None, None, :, :].to(x.dtype)
    sin = sin[None, None, :, :].to(x.dtype)
    return x * cos + rotate_half(x) * sin


# -- Attention ---------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert self.head_dim % 2 == 0, "head_dim must be even for RoPE"

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x, cos, sin, past_kv=None, use_cache=False):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)              # (3, B, H, T, hd)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
        present = (k, v) if use_cache else None

        drop = self.dropout if self.training else 0.0
        if past_kv is None:
            # Training / first pass: ordinary causal attention.
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=True)
        elif T == 1:
            # One new token attending over the whole cache: no mask needed.
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        else:
            # Several new tokens on top of a cache: causal, but offset so each
            # new token can see the entire cache plus its own predecessors.
            Tk   = k.size(2)
            mask = torch.ones(T, Tk, dtype=torch.bool, device=q.device).tril(diagonal=Tk - T)
            out  = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)

        out = out.transpose(1, 2).reshape(B, T, C)
        return self.out(out), present


# -- Feed-forward ------------------------------------------------------
class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up   = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn  = Attention(d_model, n_heads, dropout)
        self.norm2 = RMSNorm(d_model)
        self.ff    = SwiGLU(d_model, d_ff)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x, cos, sin, past_kv=None, use_cache=False):
        h, present = self.attn(self.norm1(x), cos, sin, past_kv, use_cache)
        x = x + self.drop(h)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x, present


# -- Model -------------------------------------------------------------
class GPT(nn.Module):
    def __init__(self, vocab_size, d_model=640, n_heads=10, n_layers=8,
                 d_ff=1728, max_seq=512, dropout=0.0, rope_base=10000.0):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq    = max_seq
        self.n_layers   = n_layers

        self.embed  = nn.Embedding(vocab_size, d_model)
        self.drop   = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            Block(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.head   = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: the output projection reuses the embedding matrix.
        self.head.weight = self.embed.weight

        # RoPE tables. Built for 4x max_seq so the model can be prompted a bit
        # beyond its training length without rebuilding them. Non-persistent:
        # they are derived values, not learned, so they stay out of checkpoints.
        head_dim = d_model // n_heads
        cos, sin = build_rope_cache(head_dim, max_seq * 4, rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Residual projections are scaled down by depth, so that the variance
        # added by the residual stream does not grow with n_layers.
        scale = 0.02 / math.sqrt(2 * n_layers)
        for name, p in self.named_parameters():
            if name.endswith("out.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=scale)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, past_kvs=None, use_cache=False):
        B, T = idx.shape
        offset = past_kvs[0][0].size(2) if past_kvs is not None else 0
        assert offset + T <= self.rope_cos.size(0), (
            f"sequence length {offset + T} exceeds the RoPE table "
            f"({self.rope_cos.size(0)})"
        )
        cos = self.rope_cos[offset : offset + T]
        sin = self.rope_sin[offset : offset + T]

        x = self.drop(self.embed(idx))
        presents = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            past = past_kvs[i] if past_kvs is not None else None
            x, present = block(x, cos, sin, past, use_cache)
            if use_cache:
                presents.append(present)

        x = self.norm_f(x)
        logits = self.head(x)
        return (logits, presents) if use_cache else logits

    def count_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.embed.weight.numel()
        return n


# Backwards-compatible alias for the earlier class name.
TinyTransformer = GPT


if __name__ == "__main__":
    m = GPT(vocab_size=16384)
    print(f"Parameters: {m.count_params():,} "
          f"({m.count_params(non_embedding=True):,} excluding embeddings)")
