"""Teste la partie ML : python tests/test_ml.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jobpilot.ml import MODEL_PATH, METRICS_PATH, train
from jobpilot.tools import ml_match_score

CV = str(Path(__file__).resolve().parent.parent / "data" / "sample_cv.txt")

m = train()
assert MODEL_PATH.exists() and METRICS_PATH.exists()
assert 0 <= m["modele_ml"]["roc_auc"] <= 1
r = ml_match_score.invoke({"cv_path": CV, "offer_id": "o2"})
assert 0 <= r["probabilite_compatibilite"] <= 1, r
assert "erreur" in ml_match_score.invoke({"cv_path": CV, "offer_id": "zzz"})
print("Probabilités pour le CV d'exemple :")
for oid in ["o1", "o2", "o3", "o4", "o5", "o6"]:
    print(" ", oid, ml_match_score.invoke({"cv_path": CV, "offer_id": oid})["probabilite_compatibilite"])
print("Tests ML OK.")
