# tokenizer/bpe_tokenizer.py
"""
Byte-Pair-Encoding tokenizer for bigcats-lm.

What changed vs. the first version (and why it matters on Colab):

1. SPEED (the big one).
   The old `encode` looped over every learned merge (~2000 of them) for every
   single word, so its cost grew with the vocabulary. Measured on the bundled
   225 KB corpus: old ~15 s, new ~0.11 s (about 130x). This version uses merge
   *ranks* plus a per-word cache, so the cost depends on word length only.
   The speedup matters twice on Colab: once when encoding the corpus, and
   again every time you call generate(), which has to encode the prompt.

   Training the merges is still a one-off ~20 s and the result is cached to
   tokenizer/bigcats_tokenizer.json, so you only pay it once per session.

2. CORRECTNESS.
   The old `merge_pair` used `word.replace("a b", "ab")` on a space-joined
   string. That can match *across* symbol boundaries and silently corrupt the
   merge. Words are now kept as tuples of symbols, so a merge can only ever
   join two real neighbours.

3. PUNCTUATION AND CASE ARE KEPT.
   The old pre-tokenizer was `re.findall(r'\\b\\w+\\b', text.lower())`, which
   throws away every period, comma, newline and capital letter. The model then
   physically could not produce a sentence. This version uses a GPT-2-style
   split that keeps everything, so encode -> decode is lossless.

4. ROBUST SAVE / LOAD.
   Merges are saved as a proper list of pairs instead of `str(tuple)` that had
   to be parsed back with string surgery.

Note on the marker characters: spaces/newlines/tabs are swapped for the
visible stand-ins below so that a token can safely contain whitespace. This is
the same trick GPT-2 uses with its "G-with-dot" character.
"""

import re
import json
import heapq
from collections import Counter, defaultdict


# -- Special tokens (fixed ids, so <PAD> is always 0) ------------------
PAD, UNK, BOS, EOS = "<PAD>", "<UNK>", "<BOS>", "<EOS>"
SPECIALS = [PAD, UNK, BOS, EOS]
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3

# -- Whitespace stand-ins ---------------------------------------------
_WS_MAP  = {" ": "Ġ", "\n": "Ċ", "\t": "ĉ", "\r": "č"}
_WS_BACK = {v: k for k, v in _WS_MAP.items()}

# -- Pre-tokenizer pattern (GPT-2 style) ------------------------------
# Splits text into chunks *before* BPE runs. Each alternative, in order:
#   contractions | letters | digits | punctuation | underscores |
#   trailing whitespace | any whitespace run | anything else (catch-all)
# The final "." catch-all guarantees no character is ever silently dropped.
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

FORMAT_VERSION = 2


class TokenizerFormatError(Exception):
    """Raised when a tokenizer file was written by an older version."""


class BPETokenizer:
    def __init__(self, vocab_size=2000):
        self.vocab_size  = vocab_size
        self.merges      = []    # ordered list of (a, b) pairs
        self.ranks       = {}    # (a, b) -> merge order, 0 = learned first
        self.vocab       = {}    # token string -> id
        self.inv_vocab   = {}    # id -> token string
        self._cache      = {}    # pre-token string -> list of token strings

    # -- Pre-tokenizing ------------------------------------------------

    @staticmethod
    def _escape(text):
        for ch, marker in _WS_MAP.items():
            text = text.replace(ch, marker)
        return text

    @staticmethod
    def _unescape(text):
        for marker, ch in _WS_BACK.items():
            text = text.replace(marker, ch)
        return text

    def pre_tokenize(self, text):
        """Split raw text into chunks, whitespace replaced by markers."""
        return [self._escape(chunk) for chunk in _PATTERN.findall(text)]

    # -- Training ------------------------------------------------------

    def _word_freqs(self, text):
        """Count how often each pre-token appears, as a tuple of characters."""
        counts = Counter(self.pre_tokenize(text))
        return {tuple(word): freq for word, freq in counts.items()}

    @staticmethod
    def _merge_word(symbols, a, b, merged):
        """Join every occurrence of the pair (a, b) in one word."""
        out = []
        i   = 0
        n   = len(symbols)
        while i < n:
            if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
                out.append(merged)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        return out

    def train(self, text, verbose=True):
        """Learn merges until the vocabulary reaches `self.vocab_size`.

        The naive version of this recounts every pair in the whole corpus on
        every iteration, which is fine for a 225 KB file and unusable for a
        250 MB one. Instead we keep two structures up to date incrementally:

          pair_counts  how often each adjacent pair occurs (weighted by how
                       often its word occurs)
          pair_where   which words contain each pair, so a merge only has to
                       revisit those words instead of all of them

        Picking the most frequent pair uses a max-heap. Counts change as we
        merge, so heap entries go stale; we simply re-check the count when
        popping and skip anything out of date ("lazy deletion"). Pushing a
        fresh entry for every pair we touch guarantees the true maximum is
        always somewhere in the heap.
        """
        word_freqs = self._word_freqs(text)

        # Start the vocab with the specials, then every character seen.
        chars = sorted({ch for word in word_freqs for ch in word})
        vocab = list(SPECIALS) + chars
        if verbose:
            print(f"  {len(word_freqs):,} unique chunks, {len(chars):,} base characters")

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

        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)

        self.merges = []
        while len(vocab) < self.vocab_size:
            # Pop until we find an entry whose count is still current.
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
            touched = set()

            for idx in list(pair_where[best]):
                symbols = words[idx]
                f       = freqs[idx]

                # Withdraw this word's contribution...
                for i in range(len(symbols) - 1):
                    p = (symbols[i], symbols[i + 1])
                    pair_counts[p] -= f
                    pair_where[p].discard(idx)
                    touched.add(p)

                symbols = self._merge_word(symbols, a, b, merged)
                words[idx] = symbols

                # ...then add it back with the merge applied.
                for i in range(len(symbols) - 1):
                    p = (symbols[i], symbols[i + 1])
                    pair_counts[p] += f
                    pair_where[p].add(idx)
                    touched.add(p)

            for p in touched:
                count = pair_counts.get(p, 0)
                if count > 0:
                    heapq.heappush(heap, (-count, p))
                else:                       # gone entirely; drop it
                    pair_counts.pop(p, None)
                    pair_where.pop(p, None)

            self.merges.append(best)
            vocab.append(merged)
            if verbose and len(vocab) % 500 == 0:
                print(f"  Vocab size: {len(vocab)}")

        self.ranks     = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab     = {tok: i for i, tok in enumerate(vocab)}
        self.inv_vocab = {i: tok for tok, i in self.vocab.items()}
        self._cache    = {}
        if verbose:
            print(f"Final vocab size: {len(self.vocab)} ({len(self.merges)} merges)")

    # -- Encoding ------------------------------------------------------

    def tokenize_word(self, word):
        """Apply merges to one pre-token, always taking the lowest-rank pair.

        This is the greedy BPE algorithm. Unlike the old version it does NOT
        walk the whole merge list -- it only looks at the pairs actually
        present in this word, so the cost depends on the word's length, not on
        the size of the vocabulary.
        """
        cached = self._cache.get(word)
        if cached is not None:
            return cached

        symbols = list(word)
        while len(symbols) > 1:
            best_rank = None
            best_i    = None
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
        """Encode to ids with no <BOS>/<EOS> added."""
        ids = []
        get = self.vocab.get
        for word in self.pre_tokenize(text):
            for tok in self.tokenize_word(word):
                ids.append(get(tok, UNK_ID))
        return ids

    def encode(self, text, add_special=True):
        ids = self.encode_ordinary(text)
        if add_special:
            return [BOS_ID] + ids + [EOS_ID]
        return ids

    # -- Decoding ------------------------------------------------------

    def decode(self, ids, skip_special=True):
        pieces = []
        for i in ids:
            tok = self.inv_vocab.get(int(i))
            if tok is None:
                continue
            if skip_special and tok in SPECIALS:
                continue
            pieces.append(tok)
        return self._unescape("".join(pieces))

    # -- Save / Load ---------------------------------------------------

    def save(self, path):
        data = {
            "format_version": FORMAT_VERSION,
            "vocab_size": self.vocab_size,
            "specials": SPECIALS,
            "merges": [list(pair) for pair in self.merges],
            "vocab": self.vocab,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        print(f"Saved tokenizer -> {path}  ({len(self.vocab)} tokens)")

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        if data.get("format_version") != FORMAT_VERSION:
            raise TokenizerFormatError(
                f"{path} was written by an older tokenizer. Delete it (and "
                f"data/processed/tokens.pt) and run train.py again to rebuild."
            )

        obj           = cls(vocab_size=data.get("vocab_size", len(data["vocab"])))
        obj.vocab     = data["vocab"]
        obj.inv_vocab = {i: t for t, i in obj.vocab.items()}
        obj.merges    = [tuple(pair) for pair in data["merges"]]
        obj.ranks     = {pair: i for i, pair in enumerate(obj.merges)}
        return obj

    # -- Convenience ---------------------------------------------------

    def __len__(self):
        return len(self.vocab)


if __name__ == "__main__":
    # Quick self-test:  python -m tokenizer.bpe_tokenizer
    sample = (
        "The tiger (Panthera tigris) is the largest living cat species.\n"
        "Lions live in prides! Cheetahs can run at 100 km/h -- amazing.\n"
    )
    tok = BPETokenizer(vocab_size=300)
    tok.train(sample * 20, verbose=False)
    ids = tok.encode(sample, add_special=False)
    out = tok.decode(ids)
    print("round-trip lossless:", out == sample)
    print("tokens:", len(ids), "| vocab:", len(tok))
