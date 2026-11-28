"""
Étape 5 : Protocole de validation scientifique des modèles NLP, audit d'intégrité
et génération de l'échantillon stratifié d'évaluation manuelle (FR/AR/EN/Darija).
"""
import os
import pandas as pd
import numpy as np

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)


def compute_ner_metrics(df_eval: pd.DataFrame):
    """Calcule Précision, Rappel et F1-Score à partir d'un fichier annoté manuellement."""
    tp = int(df_eval["TP"].sum())
    fp = int(df_eval["FP"].sum())
    fn = int(df_eval["FN"].sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "Precision": round(precision, 4), "Recall": round(recall, 4), "F1_Score": round(f1, 4)}


def run_validation_suite():
    offres = pd.read_csv(os.path.join(RAW_DIR, "offres_emploi.csv"), encoding="utf-8-sig")
    ref_comp = pd.read_csv(os.path.join(RAW_DIR, "referentiel_competences.csv"), encoding="utf-8-sig")
    formations = pd.read_csv(os.path.join(RAW_DIR, "formations.csv"), encoding="utf-8-sig")

    comp_path = os.path.join(PROCESSED_DIR, "competences_extraites_complet.csv")
    if not os.path.exists(comp_path):
        comp_path = os.path.join(RAW_DIR, "competences_extraites.csv")
    comp_ext = pd.read_csv(comp_path, encoding="utf-8-sig")

    print("=== 1. AUDIT D'INTÉGRITÉ RÉFÉRENTIELLE ===")
    orphan_offres = len(set(comp_ext["id_offre"]) - set(offres["id_offre"]))
    orphan_skills = len(set(comp_ext["compétence_normalisée"]) - set(ref_comp["nom_fr"]))
    cov_rate = comp_ext["id_offre"].nunique() / len(offres) * 100
    print(f"Clés orphelines id_offre : {orphan_offres} | Clés orphelines compétences : {orphan_skills}")
    print(f"Couverture des offres avec >= 1 compétence : {cov_rate:.1f}% ({comp_ext['id_offre'].nunique()}/{len(offres)})")

    print("
=== 2. GÉNÉRATION DE L'ÉCHANTILLON STRATIFIÉ POUR ÉVALUATION NER (50 OFFRES) ===")
    quotas = {"fr": 20, "ar/fr": 15, "en": 10}
    samples = []
    for lang, n in quotas.items():
        sub = offres[offres["langue"] == lang]
        samples.append(sub.sample(min(n, len(sub)), random_state=42))
    # Ajouter toutes les offres contenant de la darija ou arabe pur
    sub_darija = offres[offres["langue"].isin(["ar/darija", "fr/darija", "ar"])]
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

    eval_out = os.path.join(PROCESSED_DIR, "echantillon_evaluation_ner_50.csv")
    df_sample[
        ["id_offre", "langue", "titre", "texte_brut", "competences_predites", "TP", "FP", "FN", "commentaire_evaluateur"]
    ].to_csv(eval_out, index=False, encoding="utf-8-sig")
    print(f"Échantillon de {len(df_sample)} offres exporté vers : {eval_out}")

    print("
=== 3. CONTRÔLE DE QUALITÉ DU CLUSTERING BERTOPIC (SI EXÉCUTÉ) ===")
    clusters_path = os.path.join(PROCESSED_DIR, "offres_avec_clusters_2024_2026.csv")
    if os.path.exists(clusters_path):
        df_cl = pd.read_csv(clusters_path, encoding="utf-8-sig")
        noise_rate = (df_cl["cluster_id"] == -1).mean() * 100
        n_clusters = df_cl[df_cl["cluster_id"] != -1]["cluster_id"].nunique()
        print(f"Nombre de clusters métiers découverts : {n_clusters}")
        print(f"Taux de bruit (cluster_id == -1) : {noise_rate:.2f}% (cible recommandée : 10% - 25%)")
    else:
        print("Fichier offres_avec_clusters_2024_2026.csv non encore généré (exécuter 02_clustering_tm.py).")


if __name__ == "__main__":
    run_validation_suite()
