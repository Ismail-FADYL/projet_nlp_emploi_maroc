"""
Phase 4 : Cartographie détaillée Région x Secteur et génération des figures
et tableaux de synthèse dans reports/figures/ et reports/tables/.
"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import DATA_INTERIM, DATA_PROCESSED, FIGURES_DIR, TABLES_DIR, ensure_directories


def run_cartographie_et_figures() -> pd.DataFrame:
    ensure_directories()

    offres = pd.read_csv(DATA_INTERIM / "offres_emploi_clean.csv", encoding="utf-8-sig")
    regions_sec = pd.read_csv(DATA_INTERIM / "regions_secteurs_clean.csv", encoding="utf-8-sig")

    comp_path = DATA_PROCESSED / "competences_extraites_complet.csv"
    if not comp_path.exists():
        comp_path = DATA_INTERIM / "competences_extraites_clean.csv"
    comp_ext = pd.read_csv(comp_path, encoding="utf-8-sig")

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
        .merge(
            regions_sec[["région", "indicateurs_clés"]].drop_duplicates(subset=["région"]),
            on="région",
            how="left",
        )
        .sort_values(["région", "nb_offres_qualifiees"], ascending=[True, False])
    )
    carto_detaillee.to_csv(
        DATA_PROCESSED / "cartographie_detaillee_region_secteur.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Synthèse régionale pour reports/tables/
    synthese_reg = (
        offres.groupby("région")
        .agg(
            total_offres=("id_offre", "nunique"),
            secteur_dominant=("secteur", lambda s: s.value_counts().index[0]),
            contrat_dominant=("type_contrat", lambda s: s.value_counts().index[0]),
        )
        .reset_index()
        .sort_values("total_offres", ascending=False)
    )
    synthese_reg.to_csv(TABLES_DIR / "synthese_regionale.csv", index=False, encoding="utf-8-sig")

    # Figure 1 : Heatmap des 15 compétences dominantes par région
    top15_skills = df_croise["compétence_normalisée"].value_counts().head(15).index
    pivot_reg = pd.crosstab(df_croise["région"], df_croise["compétence_normalisée"])[top15_skills]

    plt.figure(figsize=(14, 8))
    sns.heatmap(pivot_reg, cmap="YlGnBu", annot=True, fmt="d", linewidths=0.5)
    plt.title("Cartographie des 15 compétences dominantes par région au Maroc")
    plt.xlabel("Compétence normalisée")
    plt.ylabel("Région administrative")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "heatmap_competences_regions.png", dpi=300)
    plt.close()

    # Figure 2 : Répartition sectorielle des offres
    top_sec = offres["secteur"].value_counts().head(12)
    plt.figure(figsize=(11, 6))
    ax = sns.barplot(x=top_sec.values, y=top_sec.index, palette="viridis")
    plt.title("Répartition des offres d'emploi par secteur au Maroc")
    plt.xlabel("Nombre d'offres")
    plt.ylabel("Secteur d'activité")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "repartition_secteurs_offres.png", dpi=300)
    plt.close()

    print("Cartographie et graphiques générés dans reports/figures/ et reports/tables/.")
    return carto_detaillee


if __name__ == "__main__":
    run_cartographie_et_figures()