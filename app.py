"""Interface Streamlit JobPilot : l'agent propose, l'utilisateur valide (Human-in-the-Loop)."""
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from jobpilot import tracker
from jobpilot.agent import build_agent, extract_letter, extract_trace, final_answer
from jobpilot.tools import load_offers, match_score, ml_match_score

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"
UPLOADS = ROOT / "data" / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)

NAVY, BLUE, CYAN = "#101D3A", "#3478F6", "#39C6D8"

st.set_page_config(page_title="JobPilot", page_icon=str(ASSETS / "icon.png"), layout="wide")


def svg(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf-8")


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp, [data-testid="stMarkdownContainer"], button, input, textarea, select {{
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}}
.stApp {{ background: #F6F9FE; }}
header[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 1.2rem; max-width: 1080px; }}

/* Barre latérale */
[data-testid="stSidebar"] {{ background: {NAVY}; }}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label, [data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] small {{ color: #FFFFFF; }}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{
  background: rgba(255,255,255,0.07); border: 1px dashed rgba(255,255,255,0.35); border-radius: 12px;
}}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {{ color: #FFFFFF; }}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {{
  background: {BLUE}; border: 0; color: #FFFFFF; border-radius: 8px;
}}
.jp-side-logo svg {{ height: 38px; width: auto; }}

/* Bandeau d'accueil */
.jp-hero {{ background: {NAVY}; border-radius: 18px; padding: 28px 32px 26px; margin-bottom: 22px; position: relative; overflow: hidden; }}
.jp-hero::after {{ content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 4px;
  background: linear-gradient(90deg, {BLUE}, {CYAN}); }}
.jp-hero svg {{ height: 52px; width: auto; display: block; margin-bottom: 14px; }}
.jp-hero h1 {{ color: #FFFFFF; font-size: 2rem; font-weight: 800; margin: 0 0 6px; letter-spacing: -0.02em; padding: 0; }}
.jp-hero h1 span {{ color: {CYAN}; }}
.jp-hero p {{ color: #C9D6F2; margin: 0; font-size: 1rem; max-width: 640px; }}

/* Étapes */
.jp-step {{ display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.1rem; color: {NAVY}; margin: 6px 0 10px; }}
.jp-step b {{ background: {BLUE}; color: #FFFFFF; width: 28px; height: 28px; border-radius: 50%;
  display: inline-flex; align-items: center; justify-content: center; font-size: 0.9rem; }}

/* Étiquettes d'outils */
.jp-chip {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; color: #FFFFFF; margin-right: 8px; }}
.jp-line {{ margin: 6px 0 2px; color: {NAVY}; font-size: 0.9rem; }}
.jp-res {{ color: #5B6B8C; font-size: 0.8rem; margin: 0 0 6px 4px; }}

/* Encadré Human-in-the-Loop */
.jp-note {{ background: #EAF2FF; border-left: 4px solid {BLUE}; border-radius: 8px; padding: 10px 14px;
  color: {NAVY}; font-size: 0.92rem; margin-bottom: 12px; }}

/* Composants */
.stButton > button {{ border-radius: 10px; font-weight: 600; padding: 0.55rem 1.2rem; border: 1px solid #D5DFF3; }}
.stButton > button[kind="primary"] {{ background: {BLUE}; border-color: {BLUE}; color: #FFFFFF; }}
.stButton > button[kind="primary"]:hover {{ background: #2563E0; border-color: #2563E0; color: #FFFFFF; }}
.stTextInput input, .stTextArea textarea {{ border-radius: 10px; }}
[data-testid="stMetricValue"] {{ color: {NAVY}; font-weight: 700; }}
[data-testid="stMetricLabel"] {{ color: #5B6B8C; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

TOOL_LABELS = {
    "read_cv": ("Lecture du CV", NAVY),
    "rank_offers": ("Veille + Matching", BLUE),
    "search_offers": ("Veille", CYAN),
    "get_offer": ("Veille", CYAN),
    "match_score": ("Matching (règles)", BLUE),
    "ml_match_score": ("Matching (ML)", BLUE),
}


@st.cache_resource
def get_agent():
    return build_agent()


def show_table(rows, **kwargs):
    try:
        st.dataframe(rows, width="stretch", hide_index=True, **kwargs)
    except TypeError:  # anciennes versions de Streamlit
        st.dataframe(rows, use_container_width=True, hide_index=True, **kwargs)


# ---------------- Barre latérale : le CV ----------------
with st.sidebar:
    st.markdown(f'<div class="jp-side-logo">{svg("logo-on-dark.svg")}</div>', unsafe_allow_html=True)
    st.markdown("### Ton CV")
    uploaded = st.file_uploader("PDF ou TXT", type=["pdf", "txt"], label_visibility="collapsed")
    if uploaded:
        cv_path = UPLOADS / uploaded.name
        cv_path.write_bytes(uploaded.getvalue())
        st.caption(f"CV chargé : {uploaded.name}")
    else:
        cv_path = ROOT / "data" / "sample_cv.txt"
        st.caption("Aucun CV envoyé : le CV d'exemple (fictif) est utilisé.")

# ---------------- Bandeau ----------------
st.markdown(
    f"""<div class="jp-hero">{svg("logo-on-dark.svg")}
    <h1>Your Career. <span>Your Copilot.</span></h1>
    <p>Ton copilote IA pour trouver un stage, un PFE ou un premier emploi.
    Tu gardes toujours le contrôle : rien n'est enregistré sans ta validation.</p></div>""",
    unsafe_allow_html=True,
)

# ---------------- 1. Demande ----------------
st.markdown('<div class="jp-step"><b>1</b> Dis-nous ce que tu cherches</div>', unsafe_allow_html=True)
with st.container(border=True):
    goal = st.text_input("Ta recherche", "Je cherche un stage PFE en IA ou en génie logiciel.",
                         label_visibility="collapsed", key="goal")
    run = st.button("Lancer JobPilot", type="primary", key="run")

if run:
    start = time.time()
    state = None
    try:
        with st.status("L'agent travaille…", expanded=True) as status:
            for state in get_agent().stream(
                {"messages": [("user", f"{goal}\nMon CV est dans le fichier : {cv_path}")]}, stream_mode="values"
            ):
                last = state["messages"][-1]
                if getattr(last, "tool_calls", None):
                    for tc in last.tool_calls:
                        st.write(f"Appel : {TOOL_LABELS.get(tc['name'], (tc['name'],))[0]}")
                elif last.type == "tool":
                    st.write(f"Résultat reçu : {TOOL_LABELS.get(last.name, (last.name,))[0]}")
            status.update(label=f"Terminé en {time.time() - start:.0f} s", state="complete", expanded=False)
        trace = extract_trace(state)
        if any(step["type"] == "call" for step in trace):
            st.session_state["answer"] = final_answer(state)
            st.session_state["trace"] = trace
            st.session_state["cv_path"] = str(cv_path)
        else:  # l'agent n'a appelé aucun outil : la demande est hors sujet
            st.session_state.pop("answer", None)
            st.warning("Je suis JobPilot : je peux t'aider uniquement pour ta recherche de stage, "
                       "de PFE ou d'emploi. Dis-moi quel poste ou quel domaine tu cherches.")
    except Exception as e:  # clé invalide, quota dépassé, modèle introuvable, réseau…
        st.session_state.pop("answer", None)
        st.error("L'agent n'a pas pu terminer. Vérifie ta clé API, ton modèle (MODEL_NAME) et ton quota.")
        st.caption(f"Détail technique : {type(e).__name__} : {str(e)[:300]}")

# ---------------- 2. Résultats ----------------
if "answer" in st.session_state:
    st.markdown('<div class="jp-step"><b>2</b> Ce que l\'agent a trouvé</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(st.session_state["answer"])
    with st.expander("Voir ce que l'agent a fait (appels d'outils)"):
        for step in st.session_state["trace"]:
            label, color = TOOL_LABELS.get(step["name"], (step["name"], NAVY))
            if step["type"] == "call":
                st.markdown(f'<div class="jp-line"><span class="jp-chip" style="background:{color}">{label}</span>'
                            f'<code>{step["name"]}</code></div>', unsafe_allow_html=True)
                st.caption(step["text"])
            else:
                st.markdown(f'<div class="jp-res">Résultat : {step["text"][:200]}</div>', unsafe_allow_html=True)

    # ---------------- 3. Validation humaine ----------------
    st.markdown('<div class="jp-step"><b>3</b> Relis et valide</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="jp-note">Human-in-the-Loop : la candidature n\'est enregistrée qu\'après ton clic, '
                    'et elle n\'est jamais envoyée automatiquement.</div>', unsafe_allow_html=True)
        offers = {f"{o['title']} — {o['company']}": o for o in load_offers()}
        choice = st.selectbox("Offre concernée", list(offers), key="offer_choice")
        offer = offers[choice]

        rules = match_score.invoke({"cv_path": st.session_state["cv_path"], "offer_id": offer["id"]})
        ml = ml_match_score.invoke({"cv_path": st.session_state["cv_path"], "offer_id": offer["id"]})
        c1, c2 = st.columns(2)
        c1.metric("Score par règles", f"{rules.get('score', 0)} / 100")
        ml_p = ml.get("probabilite_compatibilite")
        c2.metric("Probabilité (modèle ML)", f"{round(ml_p * 100)} %" if ml_p is not None else "indisponible")
        if rules.get("missing"):
            st.caption("Compétences requises non trouvées : " + ", ".join(rules["missing"]))

        letter = st.text_area("Lettre de motivation (modifiable)", extract_letter(st.session_state["answer"]),
                              height=300, key="letter")
        if st.button("Valider et enregistrer", type="primary", key="validate"):
            tracker.save_application(offer["id"], offer["title"], offer["company"], rules.get("score", 0), letter)
            st.success("Candidature enregistrée dans ton suivi. Elle n'a pas été envoyée.")

# ---------------- 4. Suivi ----------------
st.markdown('<div class="jp-step"><b>4</b> Suivi de tes candidatures</div>', unsafe_allow_html=True)
with st.container(border=True):
    apps = tracker.list_applications()
    if apps:
        show_table(apps, column_config={
            "id": "N°", "created_at": "Date", "title": "Offre", "company": "Entreprise",
            "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d"),
            "status": "Statut"})
    else:
        st.caption("Aucune candidature enregistrée pour le moment.")
