import json
from collections import Counter

import numpy as np

PAD, OOV = 0, 1


class SimpleTokenizer:
    def __init__(self, max_words=20000, min_freq=2):
        self.max_words = max_words
        self.min_freq = min_freq
        self.word2idx = {}

    def fit(self, texts):
        counter = Counter(w for t in texts for w in str(t).split())
        common = [w for w, c in counter.most_common(self.max_words - 2)
                  if c >= self.min_freq]
        self.word2idx = {w: i + 2 for i, w in enumerate(common)}
        return self

    @property
    def vocab_size(self):
        return len(self.word2idx) + 2

    def texts_to_sequences(self, texts):
        return [[self.word2idx.get(w, OOV) for w in str(t).split()] for t in texts]

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"max_words": self.max_words, "min_freq": self.min_freq,
                       "word2idx": self.word2idx}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        tok = cls(d["max_words"], d["min_freq"])
        tok.word2idx = d["word2idx"]
        return tok

def pad_sequences(sequences, maxlen, padding="post", truncating="post"):
    out = np.zeros((len(sequences), maxlen), dtype="int32")
    for i, seq in enumerate(sequences):
        seq = seq[:maxlen] if truncating == "post" else seq[-maxlen:]
        if padding == "post":
            out[i, :len(seq)] = seq
        else:
            out[i, maxlen - len(seq):] = seq
    return out