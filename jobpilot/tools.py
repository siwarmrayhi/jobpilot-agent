"""Outils (tool calling) que l'agent peut appeler."""
import json
import re
import unicodedata
from pathlib import Path

from langchain_core.tools import tool

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Seuils de pertinence (modifiables) : une offre est pertinente si le score par règles
# ou la probabilité du modèle ML atteint ce niveau.
SEUIL_REGLES = 30
SEUIL_ML = 0.5


def load_offers() -> list[dict]:
    return json.loads((DATA_DIR / "offers.json").read_text(encoding="utf-8"))


def _read_text(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join((page.extract_text() or "") for page in PdfReader(str(p)).pages)
    return p.read_text(encoding="utf-8")


def _has_skill(text: str, skill: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(skill.lower())}(?![a-z0-9])"
    return re.search(pattern, text.lower()) is not None


@tool
def read_cv(cv_path: str) -> str:
    """Lit le CV du candidat (fichier .pdf ou .txt) et renvoie son texte."""
    try:
        return _read_text(cv_path)[:6000]
    except Exception as e:  # on renvoie l'erreur à l'agent plutôt que de planter
        return f"ERREUR : {e}"


def _norm(text: str) -> str:
    """Minuscules et sans accents, pour comparer « études » et « etudes »."""
    return unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()


# Synonymes utilisés pour élargir la recherche (à compléter selon tes besoins)
SYNONYMES = {
    "ia": ["intelligence artificielle", "intelligent", "machine learning", "apprentissage", "llm", "nlp", "ai"],
    "pfe": ["projet de fin d'etudes", "fin d'etudes", "stage"],
    "data": ["donnees", "analyse de donnees", "bi"],
    "web": ["full stack", "frontend", "backend", "application web"],
    "devops":["Docker","CI/CD","Git","Gitlab"]
}


def _find_offers_lexical(keyword: str) -> list[dict]:
    terms = [t for t in re.split(r"\s+", _norm(keyword).strip()) if t]
    expanded = set(terms)
    for t in terms:
        expanded.update(SYNONYMES.get(t, []))
    found = []
    for o in load_offers():
        haystack = _norm(" ".join([o["title"], o["description"], o["location"], o["type"],
                                   " ".join(o["required_skills"]), " ".join(o["nice_to_have"])]))
        if not terms or any(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", haystack) for t in expanded):
            found.append(o)
    return found

SEUIL_SEMANTIQUE = 0.25   # similarité minimale mots-clés / offre
SEUIL_SEM_CV = 0.45        # similarité minimale CV / offre (à calibrer : python -m jobpilot.semantic)


def _find_offers(keyword: str) -> list[dict]:
    """Recherche sémantique ; repli sur la recherche par mots si les embeddings sont indisponibles."""
    if not keyword.strip():
        return load_offers()
    try:
        from .semantic import semantic_scores
        scores = semantic_scores(keyword)
    except Exception:
        return _find_offers_lexical(keyword)
    found = [o for o in load_offers() if scores.get(o["id"], 0) >= SEUIL_SEMANTIQUE]
    found.sort(key=lambda o: scores[o["id"]], reverse=True)
    return found


@tool
def search_offers(keyword: str) -> list[dict]:
    """Cherche des offres de stage ou d'emploi par mot-clé (titre, compétence, lieu, type).
    Renvoie au maximum 5 offres avec leur identifiant. Plusieurs mots possibles, par ex. 'python ia'."""
    return [{k: o[k] for k in ("id", "title", "company", "location", "type")} for o in _find_offers(keyword)[:5]]


@tool
def get_offer(offer_id: str) -> dict:
    """Renvoie le détail complet d'une offre à partir de son identifiant (ex. 'o1')."""
    for o in load_offers():
        if o["id"] == offer_id:
            return o
    return {"erreur": f"Offre inconnue : {offer_id}"}


def _rules(cv: str, offer: dict) -> dict:
    req, nice = offer["required_skills"], offer["nice_to_have"]
    matched = [x for x in req if _has_skill(cv, x)]
    missing = [x for x in req if x not in matched]
    nice_matched = [x for x in nice if _has_skill(cv, x)]
    req_ratio = len(matched) / len(req) if req else 0
    nice_ratio = len(nice_matched) / len(nice) if nice else 0
    return {
        "offer_id": offer["id"],
        "score": round(100 * (0.8 * req_ratio + 0.2 * nice_ratio)),
        "matched": matched,
        "missing": missing,
        "nice_matched": nice_matched,
        "explication": (f"{len(matched)}/{len(req)} compétences requises trouvées"
                        f"{'; manquantes : ' + ', '.join(missing) if missing else ''}; "
                        f"{len(nice_matched)}/{len(nice)} compétences bonus."),
    }


@tool
def match_score(cv_path: str, offer_id: str) -> dict:
    """Calcule un score de compatibilité /100 entre le CV et une offre, avec une explication :
    compétences requises trouvées, manquantes, et compétences bonus."""
    offer = next((o for o in load_offers() if o["id"] == offer_id), None)
    if offer is None:
        return {"erreur": f"Offre inconnue : {offer_id}"}
    try:
        cv = _read_text(cv_path)
    except Exception as e:
        return {"erreur": str(e)}
    return _rules(cv, offer)


@tool
def rank_offers(cv_path: str, keyword: str) -> list[dict]:
    """Outil principal, un seul appel suffit : lit le CV, cherche les offres correspondant à la recherche
    (une courte phrase, ex. 'stage PFE en intelligence artificielle' ; si rien ne correspond, toutes sont classées),
    puis renvoie jusqu'à 5 offres classées, avec pour chacune le score par règles /100, les compétences manquantes,
    la probabilité du modèle ML, la similarité sémantique CV/offre, la description et
    'pertinente' (false si l'offre ne correspond pas vraiment au CV)."""
    try:
        cv = _read_text(cv_path)
    except Exception as e:
        return [{"erreur": str(e)}]
    offers = _find_offers(keyword) or load_offers()
    try:
        from .ml import MODEL_PATH, predict
        ml_ok = MODEL_PATH.exists()
    except Exception:
        ml_ok = False
    try:
        from .semantic import semantic_scores
        sem = semantic_scores(cv) if cv.strip() else {}
    except Exception:
        sem = {}
    ranked = []
    for o in offers:
        r = _rules(cv, o)
        proba = predict(cv, o)["probabilite"] if ml_ok else None
        sim = sem.get(o["id"])
        ranked.append({
            "id": o["id"], "title": o["title"], "company": o["company"], "location": o["location"],
            "type": o["type"], "description": o["description"],
            "score_regles": r["score"], "competences_manquantes": r["missing"],
            "probabilite_ml": proba,
            "similarite_semantique": round(sim, 3) if sim is not None else None,
            "pertinente": r["score"] >= SEUIL_REGLES or (proba is not None and proba >= SEUIL_ML)
                          or (sim is not None and sim >= SEUIL_SEM_CV),
        })
    ranked.sort(key=lambda x: (x["pertinente"], max(x["score_regles"] / 100, x["similarite_semantique"] or 0)),
                reverse=True)
    return ranked[:5]


@tool
def ml_match_score(cv_path: str, offer_id: str) -> dict:
    """Prédit avec le modèle de machine learning la probabilité (0 à 1) que le CV soit compatible
    avec l'offre. Complète match_score (règles) : utile quand le CV utilise d'autres mots que l'offre."""
    offer = next((o for o in load_offers() if o["id"] == offer_id), None)
    if offer is None:
        return {"erreur": f"Offre inconnue : {offer_id}"}
    try:
        from .ml import MODEL_PATH, predict
        if not MODEL_PATH.exists():
            return {"erreur": "Modèle absent : lancer `python train_model.py` d'abord."}
        res = predict(_read_text(cv_path), offer)
    except Exception as e:
        return {"erreur": str(e)}
    return {"offer_id": offer_id, "probabilite_compatibilite": res["probabilite"],
            "caracteristiques": res["caracteristiques"]}


TOOLS = [read_cv, rank_offers, get_offer]
