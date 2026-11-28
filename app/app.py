"""Application Streamlit de pilotage du marché de l'emploi marocain par NLP."""
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import DATA_RAW, DATA_INTERIM, DATA_PROCESSED, FIGURES_DIR

st.set_page_config(page_title="NLP Emploi Maroc", layout="wide")
st.title("Analyse du Marché de l'Emploi Marocain par NLP")

offres_path = DATA_INTERIM / "offres_emploi_clean.csv"
if not offres_path.exists():
    st.warning("Exécutez d'abord `python src/run_pipeline.py` pour générer les données nettoyées.")
    st.stop()

offres = pd.read_csv(offres_path, encoding="utf-8-sig")
ref_comp = pd.read_csv(DATA_RAW / "referentiel_competences.csv", encoding="utf-8-sig")
dico = pd.read_csv(DATA_RAW / "dictionnaire_donnees.csv", encoding="utf-8-sig")

comp_path = DATA_PROCESSED / "competences_extraites_complet.csv"
if not comp_path.exists():
    comp_path = DATA_INTERIM / "competences_extraites_clean.csv"
comp = pd.read_csv(comp_path, encoding="utf-8-sig")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Offres nettoyées", f"{len(offres):,}".replace(",", " "))
c2.metric("Compétences extraites", f"{len(comp):,}".replace(",", " "))
c3.metric("Couverture NER", f"{comp['id_offre'].nunique() / len(offres) * 100:.1f} %")
c4.metric("Référentiel", f"{len(ref_comp)} compétences")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Cartographie Régionale & Sectorielle",
    "2. Compétences Demandées",
    "3. Métiers Émergents (BERTopic)",
    "4. Adéquation Formations & Audit",
])

with tab1:
    reg_counts = offres["région"].value_counts().reset_index()
    reg_counts.columns = ["Région", "Offres"]
    fig_reg = px.bar(reg_counts, x="Offres", y="Région", orientation="h", title="Volume d'offres par région")
    st.plotly_chart(fig_reg, use_container_width=True)

    heatmap_img = FIGURES_DIR / "heatmap_competences_regions.png"
    if heatmap_img.exists():
        st.image(str(heatmap_img), caption="Heatmap des 15 compétences dominantes par région")

with tab2:
    top_skills = comp["compétence_normalisée"].value_counts().head(20).reset_index()
    top_skills.columns = ["Compétence", "Mentions"]
    fig_sk = px.bar(top_skills, x="Mentions", y="Compétence", orientation="h", title="Top 20 des compétences recherchées")
    st.plotly_chart(fig_sk, use_container_width=True)

with tab3:
    clusters_path = DATA_PROCESSED / "offres_avec_clusters_2024_2026.csv"
    if clusters_path.exists():
        df_cl = pd.read_csv(clusters_path, encoding="utf-8-sig")
        fig_umap = px.scatter(
            df_cl[df_cl["cluster_id"] != -1],
            x="umap_x",
            y="umap_y",
            color=df_cl[df_cl["cluster_id"] != -1]["cluster_id"].astype(str),
            hover_data=["titre", "secteur", "ville"],
            title="Projection UMAP des clusters métiers (2024–2026)",
        )
        st.plotly_chart(fig_umap, use_container_width=True)
    else:
        st.info("Exécutez `python src/clustering/bertopic_metiers.py` pour afficher les clusters.")

with tab4:
    match_path = DATA_PROCESSED / "matching_automatique_competences_formations.csv"
    if match_path.exists():
        st.subheader("Adéquation Compétences <-> Formations")
        st.dataframe(pd.read_csv(match_path, encoding="utf-8-sig"), use_container_width=True, hide_index=True)
    st.subheader("Dictionnaire des données")
    st.dataframe(dico, use_container_width=True, hide_index=True)