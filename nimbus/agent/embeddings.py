from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache
from typing import Protocol

from openai import OpenAI

from nimbus.config import ROOT_DIR, get_settings

EMBEDDING_DIM = 384


class Embedder(Protocol):
    dim: int

    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return [1.0 / math.sqrt(len(vec))] * len(vec)
    return [v / norm for v in vec]


class LocalFastEmbedder:
    dim = EMBEDDING_DIM

    def __init__(self, model_name: str, cache_dir: str) -> None:
        from fastembed import TextEmbedding

        cache_path = str((ROOT_DIR / cache_dir).resolve())
        self._use_e5_prefix = "e5" in model_name.lower()
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_path)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        inputs = [f"passage: {t}" for t in texts] if self._use_e5_prefix else texts
        return [_l2_normalize(v.tolist()) for v in self._model.embed(inputs)]

    def embed_query(self, text: str) -> list[float]:
        inp = f"query: {text}" if self._use_e5_prefix else text
        vec = next(iter(self._model.embed([inp])))
        return _l2_normalize(vec.tolist())


class OpenAIEmbedder:
    dim = EMBEDDING_DIM

    def __init__(self, base_url: str, api_key: str, model_name: str) -> None:
        self._client = OpenAI(base_url=base_url or None, api_key=api_key or "none")
        self._model = model_name

    def _fit_dim(self, vec: list[float]) -> list[float]:
        if len(vec) > self.dim:
            vec = vec[: self.dim]
        elif len(vec) < self.dim:
            vec = vec + [0.0] * (self.dim - len(vec))
        return _l2_normalize(vec)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._client.embeddings.create(model=self._model, input=texts)
        return [self._fit_dim(list(item.embedding)) for item in resp.data]

    def embed_query(self, text: str) -> list[float]:
        resp = self._client.embeddings.create(model=self._model, input=[text])
        return self._fit_dim(list(resp.data[0].embedding))


class MockEmbedder:
    dim = EMBEDDING_DIM

    @staticmethod
    def _encode(text: str) -> list[float]:
        vec = [0.0] * EMBEDDING_DIM
        tokens = re.findall(r"[a-zа-яё0-9_]+", text.lower())
        features: list[str] = []
        for tok in tokens:
            features.append(f"w:{tok}")
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append(f"g:{tok[i:i+3]}")
        if not features:
            features = ["empty"]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % EMBEDDING_DIM
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 2.0 if feat.startswith("w:") else 1.0
            vec[idx] += sign * weight
        return _l2_normalize(vec)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


@lru_cache(maxsize=4)
def get_embedder(provider_override: str | None = None) -> Embedder:
    settings = get_settings()
    provider = (provider_override or settings.embedding_provider).lower()
    if provider == "mock":
        return MockEmbedder()
    if provider == "openai":
        return OpenAIEmbedder(
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key,
            model_name=settings.embedding_model,
        )
    return LocalFastEmbedder(
        model_name=settings.embedding_model,
        cache_dir=str(settings.hydra_cfg.runtime.fastembed_cache_dir),
    )
