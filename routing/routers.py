"""Routers and baselines (Project 03, M2-M3). Every router has the same interface:

    fit(prompts)                      prompts: {pid: {"text", "type", "models": {m: {"p_correct", "label", "cost"}}}}
    scores(text) -> {model: (p_correct, expected_cost)}
    route(text, lam) -> model         argmax_m  P(correct | x, m) - lam * E[cost | x, m]

Costs are per conversation in USD. lam is in "success-probability points per dollar".
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------- features
class TfidfFeaturizer:
    """Default featurizer: TF-IDF over the customer's first message (no model calls, ~0 ms)."""

    name = "tfidf"

    def fit(self, texts: list[str]) -> "TfidfFeaturizer":
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        self.vec.fit(texts)
        return self

    def transform(self, texts: list[str]):
        return self.vec.transform(texts)


class SentenceEmbeddingFeaturizer:
    """Optional: an open sentence-embedding model (pip install sentence-transformers)."""

    name = "st"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name

    def fit(self, texts):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.model_name)
        return self

    def transform(self, texts):
        return self.model.encode(texts, normalize_embeddings=True)


def cheap_features(texts: list[str]) -> np.ndarray:
    """Length, order-id count, digits, question marks, words hinting at multiple asks."""
    rows = []
    for t in texts:
        t = t or ""
        rows.append([len(t) / 500, len(re.findall(r"#W\d{7}", t)), sum(c.isdigit() for c in t) / 50,
                     t.count("?"), len(re.findall(r"\b(and|also|both|another|two)\b", t.lower()))])
    return np.array(rows, dtype=float)


TASK_TYPE_RULES = [
    ("cancel", r"\bcancel"),
    ("exchange", r"\bexchang|\bswap\b"),
    ("return", r"\breturn|\brefund"),
    ("modify_address", r"\baddress|\bship(ping)? to\b|\bmoved\b"),
    ("modify_items", r"\bchange\b.*\b(size|color|colour|option|item)|\bmodify|\bupgrade|\bdifferent (size|color)"),
    ("modify_payment", r"\bpayment|\bcard\b|\bpaypal|\bgift card"),
    ("info_only", r"\bhow much|\bstatus|\bwhere is|\btrack|\bwhat (is|are)\b"),
]


def classify_task_type(text: str) -> str:
    """Keyword task-type classifier for the static-table baseline (free at inference)."""
    t = (text or "").lower()
    hits = [name for name, pat in TASK_TYPE_RULES if re.search(pat, t)]
    if len(hits) > 1:
        return "multi_action"
    return hits[0] if hits else "other"


# ---------------------------------------------------------------- base
class Router:
    name = "router"

    def fit(self, prompts: dict) -> "Router":
        self.models = sorted({m for p in prompts.values() for m in p["models"]})
        self.mean_cost = {m: float(np.mean([p["models"][m]["cost"] for p in prompts.values() if m in p["models"]]))
                          for m in self.models}
        self.mean_p = {m: float(np.mean([p["models"][m]["p_correct"] for p in prompts.values() if m in p["models"]]))
                       for m in self.models}
        return self

    def scores(self, text: str) -> dict[str, tuple[float, float]]:
        raise NotImplementedError

    def route(self, text: str, lam: float = 0.0) -> str:
        s = self.scores(text)
        return max(s, key=lambda m: (s[m][0] - lam * s[m][1], -s[m][1]))

    def ranked(self, text: str, lam: float = 0.0) -> list[str]:
        s = self.scores(text)
        return sorted(s, key=lambda m: (-(s[m][0] - lam * s[m][1]), s[m][1]))


class FixedRouter(Router):
    """Always the same model (always-cheapest / always-best baselines)."""

    def __init__(self, model: str, name: str):
        self.model, self.name = model, name

    def scores(self, text):
        return {m: (1.0 if m == self.model else 0.0, self.mean_cost[m]) for m in self.models}


class StaticTableRouter(Router):
    """Best-value model per task type, chosen on train; task type from the keyword classifier."""

    name = "static_table"

    def fit(self, prompts, lam: float = 0.0):
        super().fit(prompts)
        by_type = defaultdict(list)
        for p in prompts.values():
            by_type[classify_task_type(p["text"])].append(p)
        self.table = {}
        for t, ps in by_type.items():
            row = {}
            for m in self.models:
                have = [p["models"][m] for p in ps if m in p["models"]]
                row[m] = ((float(np.mean([h["p_correct"] for h in have])), float(np.mean([h["cost"] for h in have])))
                          if have else (self.mean_p[m], self.mean_cost[m]))
            self.table[t] = row
        return self

    def scores(self, text):
        t = classify_task_type(text)
        return self.table.get(t) or {m: (self.mean_p[m], self.mean_cost[m]) for m in self.models}


class KNNRouter(Router):
    """P(correct | model) = distance-weighted mean over the k nearest training prompts."""

    name = "knn"

    def __init__(self, k: int = 10, featurizer=None, weighted: bool = True):
        self.k, self.weighted = k, weighted
        self.featurizer = featurizer or TfidfFeaturizer()

    def fit(self, prompts):
        super().fit(prompts)
        self.items = list(prompts.values())
        texts = [p["text"] for p in self.items]
        self.featurizer.fit(texts)
        self.X = self.featurizer.transform(texts)
        self.P = np.array([[p["models"].get(m, {}).get("p_correct", self.mean_p[m]) for m in self.models]
                           for p in self.items])
        self.C = np.array([[p["models"].get(m, {}).get("cost", self.mean_cost[m]) for m in self.models]
                           for p in self.items])
        return self

    def _neighbors(self, text):
        x = self.featurizer.transform([text])
        sims = (self.X @ x.T)
        sims = np.asarray(sims.todense() if hasattr(sims, "todense") else sims).ravel()
        k = min(self.k, len(sims))
        idx = np.argsort(-sims)[:k]
        w = np.clip(sims[idx], 0, None) + 1e-3 if self.weighted else np.ones(k)
        return idx, w / w.sum()

    def scores(self, text):
        idx, w = self._neighbors(text)
        p = w @ self.P[idx]
        c = w @ self.C[idx]
        return {m: (float(p[i]), float(c[i])) for i, m in enumerate(self.models)}

    def to_json(self) -> dict:
        """Serializable form for serving (training texts + outcomes; refit on load)."""
        return {"type": "knn", "k": self.k, "weighted": self.weighted, "featurizer": self.featurizer.name,
                "items": [{"text": p["text"], "models": p["models"]} for p in self.items]}

    @classmethod
    def from_json(cls, d: dict) -> "KNNRouter":
        feat = SentenceEmbeddingFeaturizer() if d.get("featurizer") == "st" else TfidfFeaturizer()
        r = cls(k=d["k"], featurizer=feat, weighted=d.get("weighted", True))
        return r.fit({str(i): {**it, "type": "", "split": ""} for i, it in enumerate(d["items"])})


class LogRegRouter(Router):
    """One logistic regression per model on TF-IDF + cheap features: P(correct | x, m)."""

    name = "logreg"

    def __init__(self, C: float = 1.0, featurizer=None):
        self.C = C
        self.featurizer = featurizer or TfidfFeaturizer()

    def _X(self, texts):
        from scipy.sparse import hstack, csr_matrix
        return hstack([self.featurizer.transform(texts), csr_matrix(cheap_features(texts))]).tocsr()

    def fit(self, prompts):
        from sklearn.linear_model import LogisticRegression
        super().fit(prompts)
        items = list(prompts.values())
        texts = [p["text"] for p in items]
        self.featurizer.fit(texts)
        X = self._X(texts)
        self.clf = {}
        for m in self.models:
            rows = [i for i, p in enumerate(items) if m in p["models"]]
            y = np.array([items[i]["models"][m]["label"] for i in rows])
            if len(set(y)) < 2:  # all right or all wrong on train: constant prediction
                self.clf[m] = float(y.mean()) if len(y) else self.mean_p[m]
            else:
                self.clf[m] = LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced").fit(X[rows], y)
        return self

    def scores(self, text):
        X = self._X([text])
        out = {}
        for m in self.models:
            c = self.clf[m]
            p = c if isinstance(c, float) else float(c.predict_proba(X)[0, 1])
            out[m] = (p, self.mean_cost[m])
        return out


class RandomAtCostRouter(Router):
    """Random routing that mixes the cheapest and best models to hit a target average cost."""

    name = "random_matched_cost"

    def __init__(self, cheap: str, best: str, target_cost: float, seed: int = 0):
        self.cheap, self.best, self.target, self.rng = cheap, best, target_cost, random.Random(seed)

    def fit(self, prompts):
        super().fit(prompts)
        lo, hi = self.mean_cost[self.cheap], self.mean_cost[self.best]
        self.p_best = 0.0 if hi <= lo else min(1.0, max(0.0, (self.target - lo) / (hi - lo)))
        return self

    def route(self, text, lam=0.0):
        return self.best if self.rng.random() < self.p_best else self.cheap


def save_router(router: KNNRouter, presets: dict[str, float], path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**router.to_json(), "presets": presets, "meta": meta}, indent=1))


def load_router(path: Path) -> tuple[KNNRouter, dict, dict]:
    d = json.loads(Path(path).read_text())
    return KNNRouter.from_json(d), d["presets"], d.get("meta", {})


__all__ = ["Router", "FixedRouter", "StaticTableRouter", "KNNRouter", "LogRegRouter", "RandomAtCostRouter",
           "classify_task_type", "save_router", "load_router"]
