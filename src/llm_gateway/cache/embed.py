"""Text embedders for the semantic cache.

`HashingEmbedder` needs no model and no network: hashed word unigrams, word bigrams and
character 4-grams, with stop words removed. It catches reworded questions that share most of
their content words ("Is CPAP covered for sleep apnea?" vs "Does Medicare cover CPAP for sleep
apnoea"), not true synonyms. `SentenceTransformerEmbedder` catches more, at the cost of a model
download and ~10 ms per query on CPU.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import numpy as np

STOP_WORDS = frozenset(
    "a an the is are was were be been being am do does did of for to in on at by with from and or "
    "as it its this that these those i me my we our you your he she they them their what which who "
    "whom how can could would should will shall may might must please tell about there here".split()
)
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


class Embedder(Protocol):
    dims: int
    slow: bool

    def embed(self, text: str) -> np.ndarray: ...


def tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


_SUFFIXES = ("ations", "ation", "ages", "age", "ings", "ing", "edly", "ed", "ies", "es", "s", "ly")


def stem(word: str) -> str:
    """Crude suffix stripping so covered / covers / coverage meet at "cover". Digits are left alone."""
    if len(word) <= 4 or any(ch.isdigit() for ch in word) or "'" in word:
        return word
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            return word[: -len(suf)]
    return word


class HashingEmbedder:
    slow = False

    def __init__(self, dims: int = 1024):
        self.dims = dims

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        n = int.from_bytes(h, "little")
        return n % self.dims, (1.0 if (n >> 63) & 1 else -1.0)

    def embed(self, text: str) -> np.ndarray:
        words = [stem(w) for w in tokens(text) if w not in STOP_WORDS]
        feats: dict[str, float] = {}
        for w in words:
            feats["w:" + w] = feats.get("w:" + w, 0) + 1.0
            padded = f"#{w}#"
            for i in range(max(1, len(padded) - 3)):
                g = "c:" + padded[i : i + 4]
                feats[g] = feats.get(g, 0) + 0.25
        for a, b in zip(words, words[1:]):
            feats[f"b:{a} {b}"] = feats.get(f"b:{a} {b}", 0) + 0.5
        vec = np.zeros(self.dims, dtype=np.float32)
        for f, weight in feats.items():
            idx, sign = self._bucket(f)
            vec[idx] += sign * (1.0 + math.log(weight)) if weight >= 1 else sign * weight
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec


class SentenceTransformerEmbedder:
    slow = True

    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("install the `st` extra: uv sync --extra st") from e
        self._model = SentenceTransformer(model_name)
        dim = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dims = int(dim())

    def embed(self, text: str) -> np.ndarray:  # pragma: no cover - needs the model
        v = self._model.encode([text], normalize_embeddings=True)[0]
        return np.asarray(v, dtype=np.float32)
