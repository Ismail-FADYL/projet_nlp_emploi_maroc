"""
Phases 3 & 4 : Calcul d'adéquation sémantique Compétences <-> Formations (BGE-M3)
et génération de la cartographie régionale et sectorielle détaillée.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)


def run_matching_and_cartography():
    offres = pd.read_csv(os.path.join(RAW_DIR, "offres_emploi.csv"), encoding="utf-8-sig")
    ref_comp = pd.read_csv(os.path.join(RAW_DIR, "referentiel_competences.csv"), encoding="utf-8-sig")
    formations = pd.read_csv(os.path.join(RAW_DIR, "formations.csv"), encoding="utf-8-sig")
    regions_sec = pd.read_csv(os.path.join(RAW_DIR, "regions_secteurs.csv"), encoding="utf-8-sig")

    comp_enriched_path = os.path.join(PROCESSED_DIR, "competences_extraites_complet.csv")
    if os.path.exists(comp_enriched_path):
        comp_ext = pd.read_csv(comp_enriched_path, encoding="utf-8-sig")
    else:
        comp_ext = pd.read_csv(os.path.join(RAW_DIR, "competences_extraites.csv"), encoding="utf-8-sig")

    # 1. Matching sémantique Compétences <-> Formations
    model = SentenceTransformer("BAAI/bge-m3")

    ref_comp["texte_ref"] = (
        ref_comp["nom_fr"] + " | " +
        ref_comp["nom_ar"] + " | " +
        ref_comp["nom_en"] + " | " +
        ref_comp["synonymes"].str.replace("|", ", ", regex=False) + " | " +
        ref_comp["darija_variantes"].str.replace("|", ", ", regex=False)
    )
    emb_comp = model.encode(ref_comp["texte_ref"].tolist(), normalize_embeddings=True)

    id_to_nom = dict(zip(ref_comp["id_competence"], ref_comp["nom_fr"]))
    formations["texte_form"] = (
        formations["intitulé"] + " (" + formations["niveau"] + " - " + formations["domaine"] + ") : " +
        formations["compétences_enseignées"].apply(
            lambda s: ", ".join([id_to_nom.get(c, c) for c in str(s).split("|")])
        )
    )
    emb_form = model.encode(formations["texte_form"].tolist(), normalize_embeddings=True)

    sim_matrix = cosine_similarity(emb_comp, emb_form)

    matching_rows = []
    for i, comp_row in ref_comp.iterrows():
        best_idx = int(np.argmax(sim_matrix[i]))
        best_score = float(sim_matrix[i, best_idx])
        form_row = formations.iloc[best_idx]
        niveau = (
            f"Élevé ({best_score:.0%})" if best_score >= 0.72
            else (f"Moyen ({best_score:.0%})" if best_score >= 0.55 else f"Faible ({best_score:.0%})")
        )
        matching_rows.append({
            "id_competence": comp_row["id_competence"],
            "compétence_fr": comp_row["nom_fr"],
            "catégorie": comp_row["catégorie"],
            "meilleure_formation_id": form_row["id_formation"],
            "établissement": form_row["établissement"],
            "intitulé_formation": form_row["intitulé"],
            "niveau_diplome": form_row["niveau"],
            "score_similarite": round(best_score, 4),
            "niveau_couverture": niveau,
        })

    df_matching = pd.DataFrame(matching_rows).sort_values("score_similarite", ascending=False)
    df_matching.to_csv(
        os.path.join(PROCESSED_DIR, "matching_automatique_competences_formations.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    # 2. Cartographie détaillée Région x Secteur
    df_croise = offres.merge(comp_ext, on="id_offre", how="inner")
    carto_detaillee = (
        df_croise.groupby(["région", "secteur"])
        .agg(
            nb_offres_qualifiees=("id_offre", "nunique"),
            nb_mentions_competences=("compétence_normalisée", "count"),
            top_5_competences=(
                "compétence_normalisée",
                lambda s: " | ".join(s.value_counts().head(5).index),
            ),
        )
        .reset_index()
        .merge(regions_sec[["région", "indicateurs_clés"]].drop_duplicates(subset=["région"]),on="région", how="left",)
        .sort_values(["région", "nb_offres_qualifiees"], ascending=[True, False])
    )
    carto_detaillee.to_csv(
        os.path.join(PROCESSED_DIR, "cartographie_detaillee_region_secteur.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    # 3. Heatmap des 15 compétences dominantes par région
    top15_skills = df_croise["compétence_normalisée"].value_counts().head(15).index
    pivot_reg = pd.crosstab(df_croise["région"], df_croise["compétence_normalisée"])[top15_skills]

    plt.figure(figsize=(14, 8))
    sns.heatmap(pivot_reg, cmap="YlGnBu", annot=True, fmt="d", linewidths=0.5)
    plt.title("Cartographie des 15 compétences dominantes par région au Maroc")
    plt.xlabel("Compétence normalisée")
    plt.ylabel("Région administrative")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(PROCESSED_DIR, "heatmap_competences_regions.png"), dpi=300)
    plt.close()
    print("Matching Formations et Cartographie Régionale générés avec succès.")


if __name__ == "__main__":
    run_matching_and_cartography()
