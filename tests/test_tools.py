"""Tests sans clé API : python tests/test_tools.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jobpilot.tools import get_offer, match_score, rank_offers, read_cv, search_offers

CV = str(Path(__file__).resolve().parent.parent / "data" / "sample_cv.txt")

assert "Python" in read_cv.invoke({"cv_path": CV})
assert search_offers.invoke({"keyword": "pfe"}), "search_offers doit trouver des offres PFE"
assert get_offer.invoke({"offer_id": "o1"})["company"] == "NovaTech"
r = match_score.invoke({"cv_path": CV, "offer_id": "o2"})
assert r["score"] >= 80 and not r["missing"], r
r = match_score.invoke({"cv_path": CV, "offer_id": "o5"})
assert "kubernetes" in r["missing"], r
assert "erreur" in match_score.invoke({"cv_path": CV, "offer_id": "zzz"})
ranked = rank_offers.invoke({"cv_path": CV, "keyword": "java angular"})
assert ranked and ranked[0]["id"] == "o2" and ranked[0]["pertinente"], ranked
assert rank_offers.invoke({"cv_path": CV, "keyword": "motinconnu"}), "fallback : toutes les offres"
print("Tous les tests passent.")
