# JobPilot Agent (MVP)

Mini-version de JobPilot : un agent qui lit un CV, cherche des offres, calcule un score de compatibilité expliqué et rédige une lettre de motivation. **Rien n'est enregistré sans la validation de l'utilisateur** (Human-in-the-Loop).

## Architecture

```
Streamlit (app.py)
   └─ Agent LangGraph (jobpilot/agent.py)  ── LLM choisit les outils
         ├─ read_cv(cv_path)
         ├─ search_offers(keyword)
         ├─ get_offer(offer_id)
         ├─ match_score(cv_path, offer_id)        # score par règles
         └─ ml_match_score(cv_path, offer_id)     # probabilité du modèle ML
   └─ Validation humaine (bouton) ─► tracker.save_application() (SQLite)
```

- `save_application` n'est PAS un outil de l'agent : seul un clic de l'utilisateur peut l'appeler.
- Les offres sont fictives (`data/offers.json`), le CV d'exemple aussi (`data/sample_cv.txt`).

## Interface et charte graphique

L'interface suit l'identité de JobPilot : bleu nuit `#101D3A`, bleu électrique `#3478F6`, cyan `#39C6D8`, blanc, police Inter. Le logo vient de `assets/` (logo, version sur fond sombre, icône). Le thème de base est dans `.streamlit/config.toml`, le reste du style dans le CSS de `app.py`.

## Partie machine learning

Un classifieur (régression logistique) prédit si un couple CV/offre est compatible.

- **Données :** `data/ml/cvs.json` (13 CV fictifs) et `data/ml/labels.csv` (78 couples étiquetés 0/1). Jeu d'exemple FICTIF, de très petite taille : à remplacer ou compléter par tes propres étiquettes.
- **Variables :** similarité TF-IDF (mots et caractères), ratio de compétences requises/bonus trouvées, nombre de compétences trouvées et manquantes.
- **Évaluation :** validation croisée GroupKFold par CV (un CV n'est jamais à la fois en entraînement et en test), comparée à la règle de score de base. Résultats dans `models/metrics.json`.
- **Intégration :** l'agent appelle `ml_match_score` comme un outil, à côté de `match_score`.

Avec si peu de données, les métriques sont indicatives (une seule paire change les résultats). Pour des conclusions solides : plus de couples étiquetés à la main, ou un jeu de données public.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate     # Windows : .venv\Scripts\activate
pip install -r requirements.txt
pip install langchain-openai                           # ou langchain-anthropic, selon ton modèle
cp .env.example .env                                   # puis renseigne ta clé API et MODEL_NAME
```

## Lancer

```bash
python train_model.py          # entraîne et évalue le modèle ML (crée models/)
python tests/test_tools.py     # teste les outils, sans clé API
python tests/test_ml.py        # teste le modèle ML
streamlit run app.py           # lance l'interface
```

## Scénario de démo (3 minutes)

1. Montre le schéma d'architecture et explique les 4 outils.
2. Lance l'agent avec le CV d'exemple : « Je cherche un stage PFE en IA ».
3. Ouvre « Voir les appels d'outils » : on voit `read_cv` → `search_offers` → `match_score` et `ml_match_score` → lettre.
4. Modifie la lettre, clique sur « Je valide » : la candidature apparaît dans le suivi.
5. Rappelle que rien n'est envoyé automatiquement.

## Pistes d'amélioration

- Agent Veille : remplacer `offers.json` par une vraie source (API d'offres, flux RSS).
- Embeddings multilingues (sentence-transformers) à la place du TF-IDF, et jeu de données plus grand.
- Statuts de suivi modifiables et rappels de relance.
- Évaluation : comparer les scores à ceux d'un jugement humain sur 10 CV.
