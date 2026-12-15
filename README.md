<div align="center">

<img src="./docs/assets/hero.svg" width="100%" alt="JobPilot Agent : un agent qui lit un CV, cherche des offres, calcule un score de compatibilité et rédige une lettre de motivation" />

<br/>

<img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
<img src="https://img.shields.io/badge/LangGraph-1C3C3C?style=flat-square" alt="LangGraph" />
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
<img src="https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite" />
<img src="https://img.shields.io/badge/Human--in--the--Loop-3478F6?style=flat-square" alt="Human-in-the-Loop" />
<img src="https://img.shields.io/badge/Statut-MVP-39C6D8?style=flat-square" alt="MVP" />

<br/><br/>

**CV → offres classées → score expliqué → lettre de motivation → validation humaine**

*Mini-version de JobPilot, par [Siwar Mrayhi](https://github.com/siwarmrayhi).*

</div>

<br/>

**JobPilot Agent** est un agent qui lit un CV, cherche des offres, calcule un **score de compatibilité expliqué** et rédige une **lettre de motivation**.

> 🛡️ **Rien n'est enregistré sans la validation de l'utilisateur** (Human-in-the-Loop).

---

## 🎬 Démo

<div align="center">

<!-- Remplacez VOTRE_LIEN_DEMO par le lien de votre vidéo de démonstration -->
<a href="VOTRE_LIEN_DEMO">
  <img src="./docs/assets/demo.svg" width="100%" alt="Voir la vidéo de démonstration de JobPilot Agent" />
</a>

</div>

---

## 📸 Aperçu

<div align="center">

<img src="./docs/screenshots/agent.png" width="100%" alt="Capture d'écran de l'agent JobPilot" />

<sub><b>L'agent en action</b> : lecture du CV, offres classées avec score de compatibilité expliqué, lettre de motivation et validation.</sub>

</div>

---

## 📑 Table des matières

- [Démo](#-démo)
- [Aperçu](#-aperçu)
- [Fonctionnalités](#-fonctionnalités)
- [Architecture](#-architecture)
- [Recherche sémantique](#-recherche-sémantique)
- [Partie machine learning](#-partie-machine-learning)
- [Interface et charte graphique](#-interface-et-charte-graphique)
- [Installation et lancement](#-installation-et-lancement)
- [Scénario de démo (3 minutes)](#-scénario-de-démo-3-minutes)
- [Pistes d'amélioration](#-pistes-damélioration)

---

## 🎯 Fonctionnalités

| | Fonctionnalité | Ce qu'elle apporte |
|:-:|---|---|
| 📄 | **Lecture du CV** | L'agent lit le CV fourni avec l'outil `read_cv`. |
| 🔎 | **Recherche sémantique** | Un modèle d'embeddings multilingue rapproche le sens de la recherche et du CV de celui des offres. |
| 📊 | **Score expliqué** | Recherche sémantique, score à règles et probabilité d'un modèle ML sont renvoyés ensemble par `rank_offers`. |
| ✍️ | **Lettre de motivation** | Rédigée par l'agent pour l'offre choisie, modifiable avant validation. |
| 🛡️ | **Validation humaine** | Aucune candidature n'est enregistrée sans un clic sur « Je valide ». |
| 🗂️ | **Suivi** | Les candidatures validées sont enregistrées dans SQLite. |

---

## 🧱 Architecture

<div align="center">
<img src="./docs/assets/architecture.svg" width="100%" alt="Streamlit, agent LangGraph, trois outils (read_cv, rank_offers, get_offer), validation humaine puis enregistrement SQLite" />
</div>

- **`save_application` n'est PAS un outil de l'agent** : seul un clic de l'utilisateur peut l'appeler.
- Les offres sont **fictives** (`data/offers.json`), le CV d'exemple aussi (`data/sample_cv.txt`).

---

## 🔎 Recherche sémantique

Un modèle d'embeddings multilingue (**sentence-transformers**) compare le sens de la recherche et du CV avec celui des offres : « système intelligent » est rapproché de « IA ».

- Chaque offre reçoit un indicateur `pertinente` ; si aucune ne l'est, l'agent le dit au lieu de proposer un classement.
- Les seuils sont réglables dans `jobpilot/tools.py` (calibration : `python -m jobpilot.semantic`).
- Si les embeddings sont indisponibles, l'application utilise une **recherche par mots-clés**.

---

## 🤖 Partie machine learning

Un classifieur (**régression logistique**) prédit si un couple CV/offre est compatible.

<div align="center">
<img src="./docs/assets/ml.svg" width="100%" alt="Données, variables, régression logistique, validation croisée GroupKFold, probabilité de compatibilité" />
</div>

| | |
|---|---|
| **Données** | `data/ml/cvs.json` (13 CV fictifs) et `data/ml/labels.csv` (78 couples étiquetés 0/1). Jeu d'exemple **fictif**, de très petite taille : à remplacer ou compléter par tes propres étiquettes. |
| **Variables** | Similarité TF-IDF (mots et caractères), ratio de compétences requises/bonus trouvées, nombre de compétences trouvées et manquantes. |
| **Évaluation** | Validation croisée **GroupKFold** par CV (un CV n'est jamais à la fois en entraînement et en test), comparée à la règle de score de base. Résultats dans `models/metrics.json`. |
| **Intégration** | L'agent appelle l'outil `rank_offers`, qui renvoie la probabilité du modèle ML avec les autres scores. |

> ⚠️ Avec si peu de données, les métriques sont indicatives (une seule paire change les résultats). Pour des conclusions solides : plus de couples étiquetés à la main, ou un jeu de données public.

---

## 🎨 Interface et charte graphique

L'interface suit l'identité de JobPilot : bleu nuit `#101D3A`, bleu électrique `#3478F6`, cyan `#39C6D8`, blanc, police Inter.

<div align="center">
<img src="./docs/assets/charte.svg" width="100%" alt="Bleu nuit #101D3A, bleu électrique #3478F6, cyan #39C6D8, blanc, police Inter" />
</div>

Le logo vient de `assets/` (logo, version sur fond sombre, icône). Le thème de base est dans `.streamlit/config.toml`, le reste du style dans le CSS de `app.py`.

---

## 🚀 Installation et lancement

### Installation

```bash
python -m venv .venv && source .venv/bin/activate     # Windows : .venv\Scripts\activate
pip install -r requirements.txt
pip install langchain-google-genai                    # ou langchain-openai, langchain-anthropic, selon ton modèle
cp .env.example .env                                  # puis renseigne ta clé API et MODEL_NAME
```

### Lancer

```bash
python train_model.py             # entraîne et évalue le modèle ML (crée models/)
python tests/test_tools.py        # teste les outils, sans clé API
python tests/test_ml.py           # teste le modèle ML
python tests/test_fail_cases.py   # cas d'échec (CV vide, hors domaine, injection)
streamlit run app.py              # lance l'interface
```

---

## 🧪 Scénario de démo (3 minutes)

1. Montre le schéma d'architecture et explique les **3 outils**.
2. Lance l'agent avec le CV d'exemple : « Je cherche un stage PFE en IA ».
3. Ouvre « Voir les appels d'outils » : on voit `read_cv` et `rank_offers` appelés ensemble, puis la lettre de motivation.
4. Modifie la lettre, clique sur « Je valide » : la candidature apparaît dans le suivi.
5. Rappelle que **rien n'est envoyé automatiquement**.

---

## 🧭 Pistes d'amélioration

- [ ] **Agent Veille** : remplacer `offers.json` par une vraie source (API d'offres, flux RSS)
- [ ] Ajouter la similarité sémantique comme variable du modèle ML
- [ ] Statuts de suivi modifiables et rappels de relance
- [ ] Évaluation : comparer les scores à ceux d'un jugement humain sur 10 CV

---

<div align="center">

## 👩‍💻 Auteure

**Siwar Mrayhi**

<a href="https://github.com/siwarmrayhi"><img src="https://img.shields.io/badge/GitHub-siwarmrayhi-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub" /></a>
<a href="https://linkedin.com/in/siwar-mrayhi"><img src="https://img.shields.io/badge/LinkedIn-Siwar_Mrayhi-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn" /></a>

</div>
