"""
Phase 3 : Adéquation sémantique (BAAI/bge-m3) et structurelle entre
les compétences recherchées par le marché et les formations marocaines.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import DATA_RAW, DATA_PROCESSED, TABLES_DIR, ensure_directories
from src.embeddings.bge_embedder import BGEEmbedder


def run_matching_formations() -> pd.DataFrame:
    ensure_directories()

    ref_comp = pd.read_csv(DATA_RAW / "referentiel_competences.csv", encoding="utf-8-sig")
    formations = pd.read_csv(DATA_RAW / "formations.csv", encoding="utf-8-sig")
    corr_explicite = pd.read_csv(DATA_RAW / "correspondance_competences_formations.csv", encoding="utf-8-sig")

    embedder = BGEEmbedder()

    ref_comp["texte_ref"] = (
        ref_comp["nom_fr"] + " | " +
        ref_comp["nom_ar"] + " | " +
        ref_comp["nom_en"] + " | " +
        ref_comp["synonymes"].str.replace("|", ", ", regex=False) + " | " +
        ref_comp["darija_variantes"].str.replace("|", ", ", regex=False)
    )
    emb_comp = embedder.encode(ref_comp["texte_ref"].tolist(), cache_name="ref_competences_bge")

    id_to_nom = dict(zip(ref_comp["id_competence"], ref_comp["nom_fr"]))
    formations["texte_form"] = (
        formations["intitulé"] + " (" + formations["niveau"] + " - " + formations["domaine"] + ") : " +
        formations["compétences_enseignées"].apply(
            lambda s: ", ".join([id_to_nom.get(c, c) for c in str(s).split("|")])
        )
    )
    emb_form = embedder.encode(formations["texte_form"].tolist(), cache_name="formations_bge")

    sim_matrix = cosine_similarity(emb_comp, emb_form)
    ecarts_map = dict(
        zip(
            zip(corr_explicite["id_competence"], corr_explicite["id_formation"]),
            corr_explicite["écart_identifié"],
        )
    )

    matching_rows = []
    for i, comp_row in ref_comp.iterrows():
        cid = comp_row["id_competence"]
        best_idx = int(np.argmax(sim_matrix[i]))
        best_score = float(sim_matrix[i, best_idx])
        form_row = formations.iloc[best_idx]
        fid = form_row["id_formation"]
        enseignee_explicitement = cid in str(form_row["compétences_enseignées"]).split("|")

        niveau = (
            f"Élevé ({best_score:.0%})" if best_score >= 0.72
            else (f"Moyen ({best_score:.0%})" if best_score >= 0.55 else f"Faible ({best_score:.0%})")
        )
        matching_rows.append({
            "id_competence": cid,
            "compétence_fr": comp_row["nom_fr"],
            "catégorie": comp_row["catégorie"],
            "meilleure_formation_id": fid,
            "établissement": form_row["établissement"],
            "intitulé_formation": form_row["intitulé"],
            "niveau_diplome": form_row["niveau"],
            "enseignee_au_programme": enseignee_explicitement,
            "score_similarite": round(best_score, 4),
            "niveau_couverture": niveau,
            "recommandation_ecart": ecarts_map.get((cid, fid), "À valider avec le référentiel pédagogique."),
        })

    df_matching = pd.DataFrame(matching_rows).sort_values("score_similarite", ascending=False)
    df_matching.to_csv(
        DATA_PROCESSED / "matching_automatique_competences_formations.csv",
        index=False,
        encoding="utf-8-sig",
    )
    df_matching.to_csv(TABLES_DIR / "synthese_adequation_formations.csv", index=False, encoding="utf-8-sig")
    print(f"Matching Formations généré : {len(df_matching)} compétences évaluées.")
    return df_matching


if __name__ == "__main__":
    run_matching_formations()