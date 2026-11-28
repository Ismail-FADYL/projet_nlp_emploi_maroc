"""
Étape 6 : Interface interactive Streamlit pour l'analyse du marché de l'emploi
marocain par NLP, le repérage des métiers émergents et l'adéquation avec les formations.
Lancement : streamlit run app/app.py
"""
import os
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Observatoire NLP de l'Emploi & des Formations au Maroc",
    page_icon="🇲🇦",
    layout="wide",
)

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")


@st.cache_data
def load_datasets():
    offres = pd.read_csv(os.path.join(RAW_DIR, "offres_emploi.csv"), encoding="utf-8-sig")
    ref_comp = pd.read_csv(os.path.join(RAW_DIR, "referentiel_competences.csv"), encoding="utf-8-sig")
    formations = pd.read_csv(os.path.join(RAW_DIR, "formations.csv"), encoding="utf-8-sig")
    metiers = pd.read_csv(os.path.join(RAW_DIR, "metiers_emergents.csv"), encoding="utf-8-sig")
    regions_sec = pd.read_csv(os.path.join(RAW_DIR, "regions_secteurs.csv"), encoding="utf-8-sig")
    corr_base = pd.read_csv(os.path.join(RAW_DIR, "correspondance_competences_formations.csv"), encoding="utf-8-sig")

    comp_p = os.path.join(PROCESSED_DIR, "competences_extraites_complet.csv")
    comp_ext = pd.read_csv(
        comp_p if os.path.exists(comp_p) else os.path.join(RAW_DIR, "competences_extraites.csv"),
        encoding="utf-8-sig",
    )

    match_p = os.path.join(PROCESSED_DIR, "matching_automatique_competences_formations.csv")
    matching_auto = pd.read_csv(match_p, encoding="utf-8-sig") if os.path.exists(match_p) else None

    evol_p = os.path.join(PROCESSED_DIR, "evolution_metiers_2024_2026.csv")
    evol_topics = pd.read_csv(evol_p, encoding="utf-8-sig") if os.path.exists(evol_p) else None

    return offres, ref_comp, comp_ext, formations, metiers, regions_sec, corr_base, matching_auto, evol_topics


offres, ref_comp, comp_ext, formations, metiers, regions_sec, corr_base, matching_auto, evol_topics = load_datasets()

REGION_COORDS = {
    "Tanger-Tétouan-Al Hoceima": (35.7595, -5.8340),
    "Oriental": (34.6814, -1.9086),
    "Fès-Meknès": (34.0181, -5.0078),
    "Rabat-Salé-Kénitra": (34.0209, -6.8416),
    "Béni Mellal-Khénifra": (32.3373, -6.3498),
    "Casablanca-Settat": (33.5731, -7.5898),
    "Marrakech-Safi": (31.6295, -7.9811),
    "Drâa-Tafilalet": (31.9314, -4.4267),
    "Souss-Massa": (30.4278, -9.5981),
    "Guelmim-Oued Noun": (28.9870, -10.0574),
    "Laâyoune-Sakia El Hamra": (27.1253, -13.1625),
    "Dakhla-Oued Ed Dahab": (23.6848, -15.9570),
}

# --- BARRE LATÉRALE DE FILTRES ---
st.sidebar.title("Filtres d'exploration")
sel_regions = st.sidebar.multiselect(
    "Régions administratives",
    options=sorted(offres["région"].unique()),
    default=[],
)
sel_secteurs = st.sidebar.multiselect(
    "Secteurs d'activité",
    options=sorted(offres["secteur"].unique()),
    default=[],
)
sel_contrats = st.sidebar.multiselect(
    "Type de contrat (Public / Privé)",
    options=sorted(offres["type_contrat"].unique()),
    default=[],
)
sel_langues = st.sidebar.multiselect(
    "Langue de l'annonce",
    options=sorted(offres["langue"].unique()),
    default=[],
)

df_f = offres.copy()
if sel_regions:
    df_f = df_f[df_f["région"].isin(sel_regions)]
if sel_secteurs:
    df_f = df_f[df_f["secteur"].isin(sel_secteurs)]
if sel_contrats:
    df_f = df_f[df_f["type_contrat"].isin(sel_contrats)]
if sel_langues:
    df_f = df_f[df_f["langue"].isin(sel_langues)]

comp_f = comp_ext[comp_ext["id_offre"].isin(df_f["id_offre"])]

# --- EN-TÊTE & KPIS ---
st.title("🇲🇦 Observatoire NLP du Marché de l'Emploi & des Formations au Maroc")
st.caption("Extraction multilingue des compétences (FR / AR / EN / Darija), détection des métiers émergents et adéquation pédagogique.")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Offres analysées", f"{len(df_f):,}".replace(",", " "))
k2.metric("Mentions de compétences", f"{len(comp_f):,}".replace(",", " "))
k3.metric("Compétences uniques", f"{comp_f['compétence_normalisée'].nunique()}")
k4.metric("Cursus référencés", f"{len(formations)}")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Cartographie Régionale & Sectorielle",
    "2. Compétences & Référentiel Multilingue",
    "3. Métiers Émergents (2024–2026)",
    "4. Adéquation Formations ↔ Marché",
])

with tab1:
    col_map, col_bar = st.columns([1.15, 1])

    reg_counts = df_f.groupby("région").size().reset_index(name="nb_offres")
    reg_counts["lat"] = reg_counts["région"].map(lambda r: REGION_COORDS.get(r, (32.0, -6.0))[0])
    reg_counts["lon"] = reg_counts["région"].map(lambda r: REGION_COORDS.get(r, (32.0, -6.0))[1])
    reg_counts = reg_counts.merge(regions_sec[["région", "indicateurs_clés"]], on="région", how="left")

    with col_map:
        st.subheader("Répartition géographique des offres (12 régions)")
        fig_map = px.scatter_mapbox(
            reg_counts,
            lat="lat",
            lon="lon",
            size="nb_offres",
            color="nb_offres",
            hover_name="région",
            hover_data={"lat": False, "lon": False, "nb_offres": True, "indicateurs_clés": True},
            color_continuous_scale="Viridis",
            size_max=42,
            zoom=4.3,
            center={"lat": 30.8, "lon": -7.5},
            mapbox_style="carto-positron",
        )
        fig_map.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=460)
        st.plotly_chart(fig_map, use_container_width=True)

    with col_bar:
        st.subheader("Top secteurs recruteurs")
        sec_counts = df_f["secteur"].value_counts().reset_index()
        sec_counts.columns = ["Secteur", "Offres"]
        fig_sec = px.bar(
            sec_counts,
            x="Offres",
            y="Secteur",
            orientation="h",
            color="Offres",
            color_continuous_scale="Blues",
        )
        fig_sec.update_layout(yaxis={"categoryorder": "total ascending"}, height=460, showlegend=False)
        st.plotly_chart(fig_sec, use_container_width=True)

    st.subheader("Synthèse régionale et indicateurs macroéconomiques HCP 2025")
    st.dataframe(regions_sec, use_container_width=True, hide_index=True)

with tab2:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.subheader("Top 15 compétences les plus demandées")
        top_c = comp_f["compétence_normalisée"].value_counts().head(15).reset_index()
        top_c.columns = ["Compétence", "Occurrences"]
        fig_c = px.bar(top_c, x="Occurrences", y="Compétence", orientation="h", color="Occurrences", color_continuous_scale="Teal")
        fig_c.update_layout(yaxis={"categoryorder": "total ascending"}, height=450)
        st.plotly_chart(fig_c, use_container_width=True)

    with c2:
        st.subheader("Répartition par catégorie et langue d'extraction")
        fig_cat = px.sunburst(
            comp_f,
            path=["catégorie", "langue_source"],
            color="catégorie",
        )
        fig_cat.update_layout(height=450)
        st.plotly_chart(fig_cat, use_container_width=True)

    st.subheader("Dictionnaire multilingue interactif (FR / AR RTL / EN / Darija)")
    q = st.text_input("Rechercher une compétence, un synonyme ou une expression en darija (ex. Python, الكابلاج, لونغلي, SAP) :")
    ref_view = ref_comp.copy()
    if q:
        mask = ref_view.apply(lambda r: q.lower() in " ".join(r.astype(str)).lower(), axis=1)
        ref_view = ref_view[mask]
    st.dataframe(ref_view, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Métiers en forte croissance identifiés sur le marché marocain (2024–2026)")
    st.dataframe(metiers, use_container_width=True, hide_index=True)

    if evol_topics is not None:
        st.subheader("Évolution trimestrielle des clusters BERTopic")
        top_topics = evol_topics[evol_topics["Topic"] != -1].groupby("Topic")["Frequency"].sum().nlargest(6).index
        sub_ev = evol_topics[evol_topics["Topic"].isin(top_topics)]
        fig_ev = px.line(sub_ev, x="Timestamp", y="Frequency", color="Name", markers=True)
        st.plotly_chart(fig_ev, use_container_width=True)
    else:
        st.info("Exécutez `python src/02_clustering_tm.py` pour afficher les courbes dynamiques trimestrielles BERTopic.")

with tab4:
    st.subheader("Diagnostic d'adéquation entre compétences demandées et cursus au Maroc")
    if matching_auto is not None:
        st.markdown("**Résultats du matching sémantique automatique (`BAAI/bge-m3`) :**")
        st.dataframe(matching_auto, use_container_width=True, hide_index=True)

    st.markdown("**Matrice détaillée des écarts pédagogiques identifiés :**")
    corr_full = (
        corr_base
        .merge(ref_comp[["id_competence", "nom_fr"]], on="id_competence", how="left")
        .merge(formations[["id_formation", "établissement", "intitulé", "niveau", "région"]], on="id_formation", how="left")
    )
    st.dataframe(
        corr_full[["id_competence", "nom_fr", "établissement", "intitulé", "niveau", "niveau_couverture", "écart_identifié"]],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Catalogue complet des formations marocaines référencées")
    st.dataframe(formations, use_container_width=True, hide_index=True)
