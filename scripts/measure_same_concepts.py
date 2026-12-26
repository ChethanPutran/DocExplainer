"""Measures how well the local embedding model tells one idea from two when both documents use the same name (docs/design/d12, K1).

Uses the model that is configured for indexing, from the local cache; no network, no language model.
Run: .venv/bin/python scripts/measure_same_concepts.py
"""
from __future__ import annotations

import math
from pathlib import Path

from doc_explainer.config.backend import BackendConfig
from doc_explainer.core.indexing import SentenceTransformerEmbedder

DATA = Path(__file__).resolve().parent.parent / "tests" / "data_same_concepts.tsv"


def pairs():
    for line in DATA.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            yield line.split("\t")


def cosine(a, b) -> float:
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def main() -> None:
    config = BackendConfig.load().embeddings
    embedder = SentenceTransformerEmbedder(config.model, check_for_updates=False)
    rows = list(pairs())
    first, second = (embedder.embed([r[i] for r in rows]) for i in (2, 3))
    scored = sorted(((cosine(a, b), r[0] == "same", r[1]) for r, a, b in zip(rows, first, second)), reverse=True)
    same, different = sum(s for _, s, _ in scored), sum(not s for _, s, _ in scored)
    print(f"{config.model}: {same} same, {different} different")
    print("limit  same found  wrong matches")
    for limit in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        found, wrong = sum(s for v, s, _ in scored if v >= limit), sum(not s for v, s, _ in scored if v >= limit)
        print(f"{limit:.2f}   {found:3} ({found / same:4.0%})  {wrong:3} ({wrong / different:4.0%})")
    print("most alike of the different ones:", ", ".join(f"{n} {v:.2f}" for v, s, n in scored if not s)[:200])
    print("least alike of the same ones:", ", ".join(f"{n} {v:.2f}" for v, s, n in reversed(scored) if s)[:200])


if __name__ == "__main__":
    main()
