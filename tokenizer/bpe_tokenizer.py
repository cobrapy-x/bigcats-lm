# tokenizer/bpe_tokenizer.py
import re
import json
from collections import Counter, defaultdict


class BPETokenizer:
    def __init__(self, vocab_size=2000):
        self.vocab_size  = vocab_size
        self.merges      = {}
        self.vocab       = {}
        self.inv_vocab   = {}

    # ── Training ──────────────────────────────────────────

    def get_word_freqs(self, text):
        words = re.findall(r'\b\w+\b', text.lower())
        freq  = Counter()
        for w in words:
            freq[" ".join(list(w)) + " </w>"] += 1
        return freq

    def get_pair_freqs(self, word_freqs):
        pairs = defaultdict(int)
        for word, freq in word_freqs.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += freq
        return pairs

    def merge_pair(self, pair, word_freqs):
        new_freqs = {}
        bigram    = " ".join(pair)
        replacement = "".join(pair)
        for word, freq in word_freqs.items():
            new_word = word.replace(bigram, replacement)
            new_freqs[new_word] = freq
        return new_freqs

    def train(self, text):
        word_freqs = self.get_word_freqs(text)

        chars = set()
        for word in word_freqs:
            chars.update(word.split())

        vocab = sorted(chars) + ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]

        while len(vocab) < self.vocab_size:
            pairs = self.get_pair_freqs(word_freqs)
            if not pairs:
                break
            best      = max(pairs, key=pairs.get)
            word_freqs = self.merge_pair(best, word_freqs)
            merged    = "".join(best)
            self.merges[best] = merged
            vocab.append(merged)
            if len(vocab) % 200 == 0:
                print(f"  Vocab size: {len(vocab)}")

        self.vocab     = {tok: i for i, tok in enumerate(vocab)}
        self.inv_vocab = {i: tok for tok, i in self.vocab.items()}
        print(f"Final vocab size: {len(self.vocab)}")

    # ── Encoding ──────────────────────────────────────────

    def tokenize_word(self, word):
        symbols = list(word) + ["</w>"]
        for pair, merged in self.merges.items():
            i = 0
            while i < len(symbols) - 1:
                if (symbols[i], symbols[i + 1]) == pair:
                    symbols = symbols[:i] + [merged] + symbols[i + 2:]
                else:
                    i += 1
        return symbols

    def encode(self, text):
        unk_id = self.vocab.get("<UNK>", 1)
        words  = re.findall(r'\b\w+\b', text.lower())
        ids    = [self.vocab.get("<BOS>", 2)]
        for word in words:
            tokens = self.tokenize_word(word)
            ids   += [self.vocab.get(t, unk_id) for t in tokens]
        ids.append(self.vocab.get("<EOS>", 3))
        return ids

    def decode(self, ids):
        tokens = [self.inv_vocab.get(i, "<UNK>") for i in ids]
        text   = "".join(tokens)
        text   = text.replace("</w>", " ").strip()
        return text

    # ── Save / Load ───────────────────────────────────────

    def save(self, path):
        data = {
            "merges": {str(k): v for k, v in self.merges.items()},
            "vocab":  self.vocab
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        print(f"Saved tokenizer → {path}")

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        obj            = cls()
        obj.vocab      = data["vocab"]
        obj.inv_vocab  = {int(i): t for t, i in obj.vocab.items()}
        obj.merges     = {
            tuple(k.strip("()").replace("'", "").split(", ")): v
            for k, v in data["merges"].items()
        }
        return obj