"""
Phase 5 : Audit d'intégrité référentielle, calcul des métriques NER (P/R/F1),
contrôle du bruit BERTopic et génération du rapport reports/resultats_analyse.md.
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import DATA_RAW, DATA_INTERIM, DATA_PROCESSED, REPORTS_DIR, ensure_directories


def compute_ner_metrics(df_eval: pd.DataFrame) -> dict[str, float | int]:
    tp = int(df_eval["TP"].sum())
    fp = int(df_eval["FP"].sum())
    fn = int(df_eval["FN"].sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1_Score": round(f1, 4),
    }


def run_validation_suite() -> dict[str, float | int]:
    ensure_directories()

    offres = pd.read_csv(DATA_INTERIM / "offres_emploi_clean.csv", encoding="utf-8-sig")
    ref_comp = pd.read_csv(DATA_RAW / "referentiel_competences.csv", encoding="utf-8-sig")

    comp_path = DATA_PROCESSED / "competences_extraites_complet.csv"
    if not comp_path.exists():
        comp_path = DATA_INTERIM / "competences_extraites_clean.csv"
    comp_ext = pd.read_csv(comp_path, encoding="utf-8-sig")

    orphan_offres = len(set(comp_ext["id_offre"]) - set(offres["id_offre"]))
    orphan_skills = len(set(comp_ext["compétence_normalisée"]) - set(ref_comp["nom_fr"]))
    cov_rate = comp_ext["id_offre"].nunique() / len(offres) * 100

    print("=== 1. AUDIT D'INTÉGRITÉ RÉFÉRENTIELLE ===")
    print(f"Clés orphelines id_offre : {orphan_offres} | Clés orphelines compétences : {orphan_skills}")
    print(f"Couverture des offres avec >= 1 compétence : {cov_rate:.1f}% ({comp_ext['id_offre'].nunique()}/{len(offres)})")

    # Génération de l'échantillon stratifié FR / AR / EN / Darija (50 offres)
    quotas = {"fr": 20, "ar/fr": 15, "en": 10}
    samples = []
    for lang, n in quotas.items():
        sub = offres[offres["langue"] == lang]
        if len(sub) > 0:
            samples.append(sub.sample(min(n, len(sub)), random_state=42))
    sub_darija = offres[offres["langue"].isin(["ar/darija", "fr/darija", "ar"])]
    if len(sub_darija) > 0:
        samples.append(sub_darija.head(5))

    df_sample = pd.concat(samples, ignore_index=True).drop_duplicates(subset=["id_offre"])
    pred_map = (
        comp_ext.groupby("id_offre")["compétence_normalisée"]
        .apply(lambda s: " | ".join(s.unique()))
        .to_dict()
    )
    df_sample["competences_predites"] = df_sample["id_offre"].map(pred_map).fillna("AUCUNE")
    df_sample["TP"] = 0
    df_sample["FP"] = 0
    df_sample["FN"] = 0
    df_sample["commentaire_evaluateur"] = ""

    eval_out = DATA_PROCESSED / "echantillon_evaluation_ner_50.csv"
    df_sample[
        ["id_offre", "langue", "titre", "texte_brut", "competences_predites", "TP", "FP", "FN", "commentaire_evaluateur"]
    ].to_csv(eval_out, index=False, encoding="utf-8-sig")

    clusters_path = DATA_PROCESSED / "offres_avec_clusters_2024_2026.csv"
    cluster_summary = "Non encore exécuté"
    if clusters_path.exists():
        df_cl = pd.read_csv(clusters_path, encoding="utf-8-sig")
        noise_rate = (df_cl["cluster_id"] == -1).mean() * 100
        n_clusters = int(df_cl[df_cl["cluster_id"] != -1]["cluster_id"].nunique())
        cluster_summary = f"{n_clusters} clusters métiers (taux de bruit : {noise_rate:.2f} %)"

    report_md = (
        "# Résultats d'analyse — Marché de l'emploi marocain par NLP\n\n"
        f"- **Volume du corpus nettoyé (`data/interim/offres_emploi_clean.csv`) :** {len(offres):,} offres uniques\n"
        f"- **Intégrité référentielle :** {orphan_offres} clé(s) offre orpheline(s), {orphan_skills} compétence(s) hors référentiel\n"
        f"- **Couverture compétences :** {cov_rate:.1f} % ({comp_ext['id_offre'].nunique():,}/{len(offres):,} offres)\n"
        f"- **Modélisation BERTopic (2024–2026) :** {cluster_summary}\n"
        f"- **Échantillon d'évaluation manuelle :** `{eval_out.relative_to(ROOT)}` ({len(df_sample)} offres stratifiées)\n"
    )
    (REPORTS_DIR / "resultats_analyse.md").write_text(report_md, encoding="utf-8")

    return {
        "nb_offres": len(offres),
        "orphan_offres": orphan_offres,
        "orphan_skills": orphan_skills,
        "couverture_pct": round(cov_rate, 2),
    }


if __name__ == "__main__":
    run_validation_suite()