# scrape.py
import os
from config import CORPUS_PATH

RAW_DIR = "data/raw"

if __name__ == "__main__":
    corpus = []
    for fname in sorted(os.listdir(RAW_DIR)):
        if fname.endswith(".txt"):
            fpath = os.path.join(RAW_DIR, fname)
            with open(fpath, encoding="utf-8") as f:
                text = f.read().strip()
            if text:
                corpus.append(text)
                print(f"✓ {fname}: {len(text):,} chars")
            else:
                print(f"✗ {fname}: empty, skipping")

    if not corpus:
        print("No .txt files found in data/raw/")
    else:
        os.makedirs(os.path.dirname(CORPUS_PATH), exist_ok=True)
        with open(CORPUS_PATH, "w", encoding="utf-8") as f:
            f.write("\n\n".join(corpus))
        print(f"\nSaved → {CORPUS_PATH}")
        print(f"Articles : {len(corpus)}")
        print(f"Total size: {sum(len(t) for t in corpus):,} chars")