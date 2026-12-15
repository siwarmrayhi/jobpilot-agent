"""Partie machine learning : classifieur de compatibilité CV / offre."""
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .tools import _has_skill, load_offers

ROOT = Path(__file__).resolve().parent.parent
ML_DIR = ROOT / "data" / "ml"
MODEL_PATH = ROOT / "models" / "match_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

FEATURES = ["cos_word", "cos_char", "req_ratio", "nice_ratio", "n_matched", "n_missing"]


def offer_text(o: dict) -> str:
    return " ".join([o["title"], o["description"], " ".join(o["required_skills"]), " ".join(o["nice_to_have"])])


def fit_vectorizers(texts: list[str]) -> dict:
    """TF-IDF non supervisé : mots (1-2 grammes) et caractères (robuste aux variantes d'écriture)."""
    word = TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode", lowercase=True).fit(texts)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), strip_accents="unicode", lowercase=True).fit(texts)
    return {"word": word, "char": char}


def _cos(vec, a: str, b: str) -> float:
    m = vec.transform([a, b])
    return float(m[0].multiply(m[1]).sum())  # lignes normalisées L2 : produit = cosinus


def pair_features(vecs: dict, cv_text: str, offer: dict) -> np.ndarray:
    req, nice = offer["required_skills"], offer["nice_to_have"]
    matched = [s for s in req if _has_skill(cv_text, s)]
    nice_matched = [s for s in nice if _has_skill(cv_text, s)]
    return np.array([
        _cos(vecs["word"], cv_text, offer_text(offer)),
        _cos(vecs["char"], cv_text, offer_text(offer)),
        len(matched) / len(req) if req else 0.0,
        len(nice_matched) / len(nice) if nice else 0.0,
        len(matched),
        len(req) - len(matched),
    ])


def load_dataset():
    cvs = {c["id"]: c["text"] for c in json.loads((ML_DIR / "cvs.json").read_text(encoding="utf-8"))}
    offers = {o["id"]: o for o in load_offers()}
    rows = list(csv.DictReader((ML_DIR / "labels.csv").open(encoding="utf-8")))
    return cvs, offers, rows


def _metrics(y, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {"accuracy": round(accuracy_score(y, pred), 3), "precision": round(precision_score(y, pred, zero_division=0), 3),
            "recall": round(recall_score(y, pred), 3), "f1": round(f1_score(y, pred), 3),
            "roc_auc": round(roc_auc_score(y, proba), 3)}


def train(n_splits: int = 4) -> dict:
    cvs, offers, rows = load_dataset()
    vecs = fit_vectorizers(list(cvs.values()) + [offer_text(o) for o in offers.values()])
    X = np.array([pair_features(vecs, cvs[r["cv_id"]], offers[r["offer_id"]]) for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    groups = np.array([r["cv_id"] for r in rows])  # un même CV n'est jamais à la fois en train et en test

    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    oof = cross_val_predict(model, X, y, groups=groups, cv=GroupKFold(n_splits=n_splits), method="predict_proba")[:, 1]

    rule_score = 100 * (0.8 * X[:, FEATURES.index("req_ratio")] + 0.2 * X[:, FEATURES.index("nice_ratio")])
    metrics = {
        "n_pairs": int(len(y)), "n_positive": int(y.sum()), "n_cvs": int(len(set(groups))),
        "validation": f"GroupKFold({n_splits}) par CV",
        "modele_ml": _metrics(y, oof, 0.5),
        "reference_regles": _metrics(y, rule_score / 100, 0.6),
    }
    model.fit(X, y)
    coefs = dict(zip(FEATURES, model[-1].coef_[0].round(3).tolist()))
    metrics["coefficients"] = coefs
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"vecs": vecs, "model": model}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def predict(cv_text: str, offer: dict) -> dict:
    bundle = joblib.load(MODEL_PATH)
    x = pair_features(bundle["vecs"], cv_text, offer).reshape(1, -1)
    p = float(bundle["model"].predict_proba(x)[0, 1])
    return {"probabilite": round(p, 3), "caracteristiques": dict(zip(FEATURES, x[0].round(3).tolist()))}
