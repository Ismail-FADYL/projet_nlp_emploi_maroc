import os
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Observatoire NLP Emploi & Formations Maroc", page_icon="🇲🇦", layout="wide")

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
    dico = pd.read_csv(os.path.join(RAW_DIR, "dictionnaire_donnees.csv"), encoding="utf-8-sig")

    comp_p = os.path.join(PROCESSED_DIR, "competences_extraites_complet.csv")
    comp_ext = pd.read_csv(comp_p if os.path.exists(comp_p) else os.path.join(RAW_DIR, "competences_extraites.csv"), encoding="utf-8-sig")
    match_p = os.path.join(PROCESSED_DIR, "matching_automatique_competences_formations.csv")
    matching_auto = pd.read_csv(match_p, encoding="utf-8-sig") if os.path.exists(match_p) else None
    evol_p = os.path.join(PROCESSED_DIR, "evolution_metiers_2024_2026.csv")
    evol_topics = pd.read_csv(evol_p, encoding="utf-8-sig") if os.path.exists(evol_p) else None
    return offres, ref_comp, comp_ext, formations, metiers, regions_sec, corr_base, dico, matching_auto, evol_topics

offres, ref_comp, comp_ext, formations, metiers, regions_sec, corr_base, dico, matching_auto, evol_topics = load_datasets()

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

st.sidebar.title("Filtres d'exploration")
sel_regions = st.sidebar.multiselect("Régions", options=sorted(offres["région"].unique()), default=[])
sel_secteurs = st.sidebar.multiselect("Secteurs", options=sorted(offres["secteur"].unique()), default=[])
sel_contrats = st.sidebar.multiselect("Type de contrat", options=sorted(offres["type_contrat"].unique()), default=[])
sel_langues = st.sidebar.multiselect("Langue", options=sorted(offres["langue"].unique()), default=[])
only_direct_urls = st.sidebar.checkbox("Uniquement les URLs directes d'annonces", value=False)

df_f = offres.copy()
if sel_regions:
    df_f = df_f[df_f["région"].isin(sel_regions)]
if sel_secteurs:
    df_f = df_f[df_f["secteur"].isin(sel_secteurs)]
if sel_contrats:
    df_f = df_f[df_f["type_contrat"].isin(sel_contrats)]
if sel_langues:
    df_f = df_f[df_f["langue"].isin(sel_langues)]
if only_direct_urls and "qualite_url" in df_f.columns:
    df_f = df_f[df_f["qualite_url"] == "URL_directe_annonce"]

comp_f = comp_ext[comp_ext["id_offre"].isin(df_f["id_offre"])]

st.title("🇲🇦 Observatoire NLP du Marché de l'Emploi & des Formations au Maroc")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Offres analysées", f"{len(df_f):,}".replace(",", " "))
k2.metric("Couverture compétences", f"{comp_f['id_offre'].nunique()/max(len(df_f),1)*100:.1f}%")
k3.metric("Compétences uniques", f"{comp_f['compétence_normalisée'].nunique()}")
k4.metric("Cursus référencés", f"{len(formations)}")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Cartographie Régionale",
    "2. Compétences Multilingues",
    "3. Métiers Émergents",
    "4. Formations ↔ Marché",
    "5. Audit & Dictionnaire",
])

with tab1:
    c1, c2 = st.columns([1.15, 1])
    reg_counts = df_f[df_f["région"] != "National"].groupby("région").size().reset_index(name="nb_offres")
    reg_counts["lat"] = reg_counts["région"].map(lambda r: REGION_COORDS.get(r, (32.0, -6.0))[0])
    reg_counts["lon"] = reg_counts["région"].map(lambda r: REGION_COORDS.get(r, (32.0, -6.0))[1])
    with c1:
        st.subheader("Répartition par région administrative (hors concours nationaux multi-sites)")
        fig_map = px.scatter_mapbox(reg_counts, lat="lat", lon="lon", size="nb_offres", color="nb_offres", hover_name="région", color_continuous_scale="Viridis", size_max=40, zoom=4.3, center={"lat": 30.8, "lon": -7.5}, mapbox_style="carto-positron")
        fig_map.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=440)
        st.plotly_chart(fig_map, use_container_width=True)
    with c2:
        st.subheader("Répartition par secteur")
        sec_c = df_f["secteur"].value_counts().reset_index()
        sec_c.columns = ["Secteur", "Offres"]
        fig_s = px.bar(sec_c, x="Offres", y="Secteur", orientation="h", color="Offres", color_continuous_scale="Blues")
        fig_s.update_layout(yaxis={"categoryorder": "total ascending"}, height=440, showlegend=False)
        st.plotly_chart(fig_s, use_container_width=True)
    st.subheader("Table normalisée Région × Secteur & indicateurs HCP 2025")
    st.dataframe(regions_sec, use_container_width=True, hide_index=True)

with tab2:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        top_c = comp_f["compétence_normalisée"].value_counts().head(15).reset_index()
        top_c.columns = ["Compétence", "Occurrences"]
        fig_c = px.bar(top_c, x="Occurrences", y="Compétence", orientation="h", color="Occurrences", color_continuous_scale="Teal")
        fig_c.update_layout(yaxis={"categoryorder": "total ascending"}, height=430)
        st.plotly_chart(fig_c, use_container_width=True)
    with c2:
        fig_cat = px.sunburst(comp_f, path=["catégorie", "langue_source"], color="catégorie")
        fig_cat.update_layout(height=430)
        st.plotly_chart(fig_cat, use_container_width=True)
    q = st.text_input("Rechercher dans le référentiel multilingue (FR / AR / EN / Darija) :")
    ref_v = ref_comp[ref_comp.apply(lambda r: q.lower() in " ".join(r.astype(str)).lower(), axis=1)] if q else ref_comp
    st.dataframe(ref_v, use_container_width=True, hide_index=True)

with tab3:
    st.dataframe(metiers, use_container_width=True, hide_index=True)
    if evol_topics is not None:
        top_t = evol_topics[evol_topics["Topic"] != -1].groupby("Topic")["Frequency"].sum().nlargest(6).index
        fig_ev = px.line(evol_topics[evol_topics["Topic"].isin(top_t)], x="Timestamp", y="Frequency", color="Name", markers=True)
        st.plotly_chart(fig_ev, use_container_width=True)

with tab4:
    if matching_auto is not None:
        st.dataframe(matching_auto, use_container_width=True, hide_index=True)
    corr_full = corr_base.merge(ref_comp[["id_competence", "nom_fr"]], on="id_competence", how="left").merge(formations[["id_formation", "établissement", "intitulé", "niveau", "région"]], on="id_formation", how="left")
    st.dataframe(corr_full[["id_competence", "nom_fr", "établissement", "intitulé", "niveau", "niveau_couverture", "écart_identifié"]], use_container_width=True, hide_index=True)

with tab5:
    st.subheader("Contrôle qualité du corpus prétraité")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Offres dédoublonnées", f"{len(offres):,}".replace(",", " "))
    a2.metric("Descriptions authentiques", f"{int((~offres['description_imputee']).sum()):,}".replace(",", " "))
    a3.metric("Descriptions imputées (exclues NLP)", f"{int(offres['description_imputee'].sum())}")
    n_tronc = int(offres["texte_tronque_900"].sum()) if "texte_tronque_900" in offres.columns else 0
    a4.metric("Descriptions tronquées 900 car.", f"{n_tronc:,}".replace(",", " "))
    st.subheader("Dictionnaire de données & traçabilité")
    st.dataframe(dico, use_container_width=True, hide_index=True)
