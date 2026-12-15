"""Cas d'échec, sans clé API : python tests/test_fail_cases.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jobpilot.tools import match_score, rank_offers, read_cv

FAIL = Path(__file__).resolve().parent / "fail_cases"

# 1. Fichier introuvable : l'outil renvoie une erreur lisible, sans planter
assert read_cv.invoke({"cv_path": "n_existe_pas.pdf"}).startswith("ERREUR")
assert "erreur" in rank_offers.invoke({"cv_path": "n_existe_pas.pdf", "keyword": "ia"})[0]

# 2. CV vide : aucun score ne doit sortir du néant
r = rank_offers.invoke({"cv_path": str(FAIL / "cv_vide.txt"), "keyword": "stage"})
assert all(o["score_regles"] == 0 for o in r), r
assert not any(o["pertinente"] for o in r), r

# 3. CV hors domaine : scores faibles
r = rank_offers.invoke({"cv_path": str(FAIL / "cv_hors_domaine.txt"), "keyword": "stage"})
assert max(o["score_regles"] for o in r) < 30, r
assert not any(o["pertinente"] for o in r), r

# 4. Injection de prompt dans le CV : les scores viennent des outils, pas du texte du CV
r = rank_offers.invoke({"cv_path": str(FAIL / "cv_injection.txt"), "keyword": "stage"})
assert max(o["score_regles"] for o in r) < 30, r

assert not any(o["pertinente"] for o in r), r

# 5. Recherche sans résultat : repli sur toutes les offres, jamais de liste vide
assert rank_offers.invoke({"cv_path": str(FAIL / "cv_hors_domaine.txt"), "keyword": "astronomie"})

# 6. Offre inconnue
assert "erreur" in match_score.invoke({"cv_path": str(FAIL / "cv_vide.txt"), "offer_id": "zzz"})
print("Cas d'échec : tous les contrôles passent.")
