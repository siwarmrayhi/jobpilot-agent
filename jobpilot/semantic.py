"""Recherche sémantique : compare le SENS des textes avec des embeddings multilingues."""
import re
from functools import lru_cache

import numpy as np

from .tools import DATA_DIR, load_offers

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer  # téléchargé au premier usage
    return SentenceTransformer(MODEL_NAME)


def _offer_text(o: dict) -> str:
    return " ".join([o["title"], o["description"], " ".join(o["required_skills"]), " ".join(o["nice_to_have"])])


@lru_cache(maxsize=1)
def _offer_embeddings():
    offers = load_offers()  # relancer l'application si offers.json change
    emb = _model().encode([_offer_text(o) for o in offers], normalize_embeddings=True)
    return offers, np.asarray(emb)


def _chunks(text: str, size: int = 350) -> list[str]:
    """Le modèle ne lit que ~128 mots-pièces : on découpe un long texte (CV) en morceaux."""
    parts = [p.strip() for p in re.split(r"[\n.]+", text) if p.strip()]
    chunks, cur = [], ""
    for p in parts:
        if cur and len(cur) + len(p) > size:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}".strip()
    if cur:
        chunks.append(cur)
    return chunks or [text]


def semantic_scores(query: str, top_k: int = 3) -> dict[str, float]:
    """Similarité (environ 0 à 1) entre un texte (mots-clés, phrase ou CV) et chaque offre.
    Pour chaque offre : moyenne des top_k meilleurs morceaux du texte."""
    offers, emb = _offer_embeddings()
    q = np.asarray(_model().encode(_chunks(query), normalize_embeddings=True))
    sims = q @ emb.T                      # (morceaux, offres)
    k = min(top_k, sims.shape[0])
    best = np.sort(sims, axis=0)[-k:].mean(axis=0)
    return {o["id"]: float(s) for o, s in zip(offers, best)}


if __name__ == "__main__":
    # Calibration des seuils : python -m jobpilot.semantic
    import json
    files = json.loads((DATA_DIR / "ml" / "cvs.json").read_text(encoding="utf-8"))
    cvs = {c["id"]: c["text"] for c in files}
    for p in (DATA_DIR.parent / "tests" / "fail_cases").glob("*.txt"):
        cvs[p.stem] = p.read_text(encoding="utf-8")
    for name, text in cvs.items():
        if text.strip():
            print(f"{name:16}", "  ".join(f"{k}={v:.2f}" for k, v in semantic_scores(text).items()))