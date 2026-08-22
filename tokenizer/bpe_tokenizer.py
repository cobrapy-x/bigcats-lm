# tokenizer/bpe_tokenizer.py
"""
Byte-level Byte-Pair-Encoding tokenizer, in the style of GPT-2.

WHY BYTE-LEVEL

An earlier version of this file worked on characters and mapped anything it had
not seen during training to <UNK>. That was survivable on clean Wikipedia text.
On general web text it is not: the web is full of accented letters, CJK, emoji,
mathematical symbols and mojibake, and every one of those would have collapsed
to <UNK> -- destroying the text and teaching the model nothing.

Byte-level BPE sidesteps the problem entirely. Text is first encoded to UTF-8
bytes, and there are only 256 possible bytes, so the base vocabulary is
complete by construction. No input can ever be out-of-vocabulary and encode ->
decode is always lossless.

The one awkwardness is that raw bytes are not printable, which makes the saved
vocabulary unreadable and breaks JSON. GPT-2's trick, reused here, is to map
each of the 256 byte values to a distinct *printable* Unicode character. Byte
32 (space) becomes "G-with-dot" (U+0120), byte 10 (newline) becomes U+010A, and
so on. Tokens stay ordinary Python strings and the vocab file stays readable.

HOW MERGE TRAINING WORKS

Naively you recount every adjacent pair in the corpus on every merge, which is
O(merges x corpus) and unusable at this scale. Instead we keep two structures
up to date incrementally:

    pair_counts   how often each adjacent pair occurs, weighted by word freq
    pair_where    which words contain each pair, so a merge only revisits those

and select the best pair with a max-heap. Counts change as we merge, so heap
entries go stale; we re-check the count on pop and skip anything out of date
("lazy deletion"). Measured against the naive version: identical merges (ties
aside) and roughly 50x faster.

ENCODING SPEED

encode() applies merges by *rank* and caches the result per pre-token, so its
cost scales with word length rather than vocabulary size. This matters both for
tokenizing a multi-GB corpus and for every prompt at generation time.
"""

import re
import json
import heapq
from collections import Counter, defaultdict


# -- Special tokens (fixed ids) ----------------------------------------
PAD, UNK, BOS, EOS = "<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>"
SPECIALS = [PAD, UNK, BOS, EOS]
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3
N_SPECIAL = len(SPECIALS)


# -- Byte <-> printable character mapping (GPT-2's) --------------------
def bytes_to_unicode():
    """Map all 256 byte values to distinct printable Unicode characters.

    Bytes that are already printable ASCII/Latin-1 map to themselves; the
    remaining 68 are shifted up into U+0100..U+0143, which are printable and
    are not characters that appear in ordinary text.
    """
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("\xa1"), ord("\xac") + 1))
          + list(range(ord("\xae"), ord("\xff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_ENCODER = bytes_to_unicode()                      # byte value -> char
BYTE_DECODER = {c: b for b, c in BYTE_ENCODER.items()}  # char -> byte value


# -- Pre-tokenizer pattern (GPT-2 style) -------------------------------
# Splits text into chunks *before* BPE runs, so merges never span a word
# boundary. In order: contractions | letters | digits | punctuation |
# underscores | trailing whitespace | whitespace runs | anything else.
# The final "." catch-all guarantees no character is ever dropped.
_PATTERN = re.compile(
    r"'(?:[sdmt]|ll|ve|re)"
    r"| ?[^\W\d_]+"
    r"| ?\d+"
    r"| ?[^\s\w]+"
    r"| ?_+"
    r"|\s+(?!\S)"
    r"|\s+"
    r"|.",
    re.DOTALL,
)

FORMAT_VERSION = 3


class TokenizerFormatError(Exception):
    """Raised when a tokenizer file was written by an incompatible version."""


class BPETokenizer:
    def __init__(self, vocab_size=16384):
        self.vocab_size = vocab_size
        self.merges     = []    # ordered list of (a, b) pairs
        self.ranks      = {}    # (a, b) -> merge order, 0 = learned first
        self.vocab      = {}    # token string -> id
        self.inv_vocab  = {}    # id -> token string
        self._cache     = {}    # pre-token string -> list of token strings

    # -- Pre-tokenizing ------------------------------------------------

    @staticmethod
    def _to_byte_chars(chunk):
        """UTF-8 encode a pre-token, then map each byte to its stand-in char."""
        return "".join(BYTE_ENCODER[b] for b in chunk.encode("utf-8"))

    def pre_tokenize(self, text):
        """Split text into chunks, each represented as byte stand-in chars."""
        return [self._to_byte_chars(c) for c in _PATTERN.findall(text)]

    # -- Training ------------------------------------------------------

    def _word_freqs(self, text, min_freq=1):
        counts = Counter(self.pre_tokenize(text))
        # Pre-tokens seen only once contribute almost nothing to the merge
        # statistics but dominate the working set on a large sample. Dropping
        # them is a large speed and memory win for a negligible quality cost.
        return {tuple(w): f for w, f in counts.items() if f >= min_freq}

    @staticmethod
    def _merge_word(symbols, a, b, merged):
        out, i, n = [], 0, len(symbols)
        while i < n:
            if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
                out.append(merged)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        return out

    def train(self, text, min_freq=2, verbose=True):
        word_freqs = self._word_freqs(text, min_freq=min_freq)

        # Base vocabulary is complete by construction: specials + all 256 bytes.
        byte_chars = [BYTE_ENCODER[b] for b in range(256)]
        vocab      = list(SPECIALS) + byte_chars
        vocab_set  = set(vocab)
        if verbose:
            print(f"  {len(word_freqs):,} unique chunks (min_freq={min_freq}), "
                  f"256 base bytes")

        words = [list(w) for w in word_freqs]
        freqs = list(word_freqs.values())

        pair_counts = Counter()
        pair_where  = defaultdict(set)
        for idx, symbols in enumerate(words):
            f = freqs[idx]
            for i in range(len(symbols) - 1):
                p = (symbols[i], symbols[i + 1])
                pair_counts[p] += f
                pair_where[p].add(idx)

        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        self.merges = []
        while len(vocab) < self.vocab_size:
            best = None
            while heap:
                neg_count, pair = heapq.heappop(heap)
                if pair_counts.get(pair, 0) == -neg_count:
                    best = pair
                    break
            if best is None or pair_counts[best] < 2:
                break

            a, b   = best
            merged = "".join(best)

            # A merge could in principle spell out a special token like
            # "<|pad|>". Astronomically unlikely, but a collision would corrupt
            # the vocab, so skip it rather than hope.
            if merged in vocab_set:
                pair_counts.pop(best, None)
                pair_where.pop(best, None)
                continue

            touched = set()
            for idx in list(pair_where[best]):
                symbols = words[idx]
                f       = freqs[idx]

                for i in range(len(symbols) - 1):
                    p = (symbols[i], symbols[i + 1])
                    pair_counts[p] -= f
                    pair_where[p].discard(idx)
                    touched.add(p)

                symbols = self._merge_word(symbols, a, b, merged)
                words[idx] = symbols

                for i in range(len(symbols) - 1):
                    p = (symbols[i], symbols[i + 1])
                    pair_counts[p] += f
                    pair_where[p].add(idx)
                    touched.add(p)

            for p in touched:
                count = pair_counts.get(p, 0)
                if count > 0:
                    heapq.heappush(heap, (-count, p))
                else:
                    pair_counts.pop(p, None)
                    pair_where.pop(p, None)

            self.merges.append(best)
            vocab.append(merged)
            vocab_set.add(merged)
            if verbose and len(vocab) % 2000 == 0:
                print(f"  Vocab size: {len(vocab):,}")

        self.ranks     = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab     = {tok: i for i, tok in enumerate(vocab)}
        self.inv_vocab = {i: tok for tok, i in self.vocab.items()}
        self._cache    = {}
        if verbose:
            print(f"Final vocab size: {len(self.vocab):,} "
                  f"({len(self.merges):,} merges)")

    # -- Encoding ------------------------------------------------------

    def tokenize_word(self, word):
        """Greedy BPE on one pre-token: repeatedly merge the lowest-rank pair."""
        cached = self._cache.get(word)
        if cached is not None:
            return cached

        symbols = list(word)
        while len(symbols) > 1:
            best_rank, best_i = None, None
            for i in range(len(symbols) - 1):
                rank = self.ranks.get((symbols[i], symbols[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_i = rank, i
            if best_i is None:
                break
            symbols[best_i : best_i + 2] = ["".join(symbols[best_i : best_i + 2])]

        self._cache[word] = symbols
        return symbols

    def encode_ordinary(self, text):
        """Encode to token ids with no <|bos|>/<|eos|> added."""
        ids = []
        get = self.vocab.get
        for word in self.pre_tokenize(text):
            for tok in self.tokenize_word(word):
                # Every single byte is in the vocab, so UNK_ID is unreachable
                # in practice -- it is here only as a defensive default.
                ids.append(get(tok, UNK_ID))
        return ids

    def encode(self, text, add_special=True):
        ids = self.encode_ordinary(text)
        return [BOS_ID] + ids + [EOS_ID] if add_special else ids

    # -- Decoding ------------------------------------------------------

    def decode(self, ids, skip_special=True):
        pieces = []
        for i in ids:
            tok = self.inv_vocab.get(int(i))
            if tok is None:
                continue
            if tok in SPECIALS:
                if skip_special:
                    continue
                pieces.append(tok)     # keep as literal text
                continue
            pieces.append(tok)

        # Map the stand-in characters back to bytes, then decode as UTF-8.
        # errors="replace" matters: sampling can stop mid-way through a
        # multi-byte character, and that must not raise.
        data = bytes(BYTE_DECODER[c] for c in "".join(pieces)
                     if c in BYTE_DECODER)
        return data.decode("utf-8", errors="replace")

    # -- Save / Load ---------------------------------------------------

    def save(self, path):
        data = {
            "format_version": FORMAT_VERSION,
            "byte_level": True,
            "vocab_size": self.vocab_size,
            "specials": SPECIALS,
            "merges": [list(p) for p in self.merges],
            "vocab": self.vocab,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        print(f"Saved tokenizer -> {path}  ({len(self.vocab):,} tokens)")

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        if data.get("format_version") != FORMAT_VERSION:
            raise TokenizerFormatError(
                f"{path} was written by an incompatible tokenizer version "
                f"({data.get('format_version')}, expected {FORMAT_VERSION}). "
                f"Rebuild the dataset with:  python data/prepare.py --force"
            )

        obj           = cls(vocab_size=data.get("vocab_size", len(data["vocab"])))
        obj.vocab     = data["vocab"]
        obj.inv_vocab = {i: t for t, i in obj.vocab.items()}
        obj.merges    = [tuple(p) for p in data["merges"]]
        obj.ranks     = {p: i for i, p in enumerate(obj.merges)}
        return obj

    def __len__(self):
        return len(self.vocab)


if __name__ == "__main__":
    # Self-test:  python -m tokenizer.bpe_tokenizer
    sample = (
        "One day, Lily found a shiny red ball in the garden.\n"
        "The tiger (Panthera tigris) is the largest living cat species.\n"
        "Prices rose 12% to €45.50 -- see https://example.com/a_b?c=1\n"
        "Café naïve résumé — 日本語 русский \U0001f600\U0001f680\n"
        "\tTabs\tand   multiple    spaces.\n"
    )
    tok = BPETokenizer(vocab_size=800)
    tok.train(sample * 40, min_freq=1, verbose=False)

    ids = tok.encode_ordinary(sample)
    print("round-trip lossless:      ", tok.decode(ids) == sample)
    print(f"{len(sample)} chars -> {len(ids)} tokens")

    # Text with characters never seen in training must still round-trip.
    unseen = "Здравствуйте! مرحبا \U0001f9ac\U0001f3fd‍♂️ ☃ \x00\x01\x02"
    print("unseen-character text ok: ", tok.decode(tok.encode_ordinary(unseen)) == unseen)
    print("vocab:", len(tok))
