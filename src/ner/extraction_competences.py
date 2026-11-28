"""
Phase 1 : Extraction NER multilingue (FR / AR / EN / Darija) via GLiNER
et alignement sémantique (BAAI/bge-m3) sur le référentiel des 42 compétences.
"""
import csv
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from gliner import GLiNER
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import DATA_RAW, DATA_INTERIM, DATA_PROCESSED, NER_MODEL_NAME, ensure_directories
from src.embeddings.bge_embedder import BGEEmbedder


def run_ner_enrichment(similarity_threshold: float = 0.72) -> pd.DataFrame:
    ensure_directories()

    offres = pd.read_csv(DATA_INTERIM / "offres_emploi_clean.csv", encoding="utf-8-sig")
    comp_ext = pd.read_csv(DATA_INTERIM / "competences_extraites_clean.csv", encoding="utf-8-sig")
    ref_comp = pd.read_csv(DATA_RAW / "referentiel_competences.csv", encoding="utf-8-sig")

    # Exclure les descriptions imputées pour éviter toute extraction circulaire
    offres_auth = offres[~offres["description_imputee"]].copy()
    offres_auth["texte_nlp"] = (
        offres_auth["titre"].fillna("") + " — " + offres_auth["texte_brut"].fillna("")
    ).str.strip()

    offres_a_enrichir = offres_auth[~offres_auth["id_offre"].isin(comp_ext["id_offre"])].copy()
    print(f"Offres authentiques : {len(offres_auth)} | À enrichir par NER : {len(offres_a_enrichir)}")

    embedder = BGEEmbedder()
    ref_comp["texte_ref"] = (
        ref_comp["nom_fr"] + " | " +
        ref_comp["nom_ar"] + " | " +
        ref_comp["nom_en"] + " | " +
        ref_comp["synonymes"].str.replace("|", ", ", regex=False) + " | " +
        ref_comp["darija_variantes"].str.replace("|", ", ", regex=False)
    )
    emb_comp = embedder.encode(ref_comp["texte_ref"].tolist(), cache_name="ref_competences_bge")

    ner_model = GLiNER.from_pretrained(NER_MODEL_NAME)
    labels_ner = ["compétence technique", "outil logiciel", "soft skill", "langue"]

    nouvelles_extractions = []
    for _, row in offres_a_enrichir.iterrows():
        texte_complet = str(row["texte_nlp"])[:5000]
        entites = []
        for start in range(0, len(texte_complet), 800):
            segment = texte_complet[start : start + 900]
            entites.extend(ner_model.predict_entities(segment, labels_ner, threshold=0.45))
            if start + 900 >= len(texte_complet):
                break
        if not entites:
            continue

        spans = list(dict.fromkeys(e["text"].strip() for e in entites if e["text"].strip()))
        emb_spans = embedder.encode(spans)
        sims = cosine_similarity(emb_spans, emb_comp)

        for idx_span, span_txt in enumerate(spans):
            best_c = int(np.argmax(sims[idx_span]))
            if sims[idx_span, best_c] >= similarity_threshold:
                nouvelles_extractions.append({
                    "id_offre": row["id_offre"],
                    "id_competence": ref_comp.iloc[best_c]["id_competence"],
                    "compétence_brute": span_txt,
                    "compétence_normalisée": ref_comp.iloc[best_c]["nom_fr"],
                    "catégorie": ref_comp.iloc[best_c]["catégorie"],
                    "langue_source": row["langue"],
                    "méthode_extraction": "GLiNER_BGE_M3",
                })

    df_new = pd.DataFrame(nouvelles_extractions)
    comp_ext_complet = pd.concat([comp_ext, df_new], ignore_index=True).drop_duplicates(
        subset=["id_offre", "id_competence"]
    )

    out_path = DATA_PROCESSED / "competences_extraites_complet.csv"
    comp_ext_complet.to_csv(out_path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_NONNUMERIC)
    cov = comp_ext_complet["id_offre"].nunique() / len(offres) * 100
    print(f"NER terminé : {len(comp_ext_complet)} mentions | Couverture globale : {cov:.1f}%")
    return comp_ext_complet


if __name__ == "__main__":
    run_ner_enrichment()