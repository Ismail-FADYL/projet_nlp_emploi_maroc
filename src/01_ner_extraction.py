"""
Phase 1 : Extraction NER multilingue (FR / AR / EN / Darija) et normalisation
vers le référentiel des compétences marocaines.
"""
import os
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from gliner import GLiNER

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)


def run_ner_enrichment(similarity_threshold: float = 0.72):
    offres = pd.read_csv(os.path.join(RAW_DIR, "offres_emploi.csv"), encoding="utf-8-sig")
    ref_comp = pd.read_csv(os.path.join(RAW_DIR, "referentiel_competences.csv"), encoding="utf-8-sig")
    comp_ext = pd.read_csv(os.path.join(RAW_DIR, "competences_extraites.csv"), encoding="utf-8-sig")

    offres["texte_nlp"] = (
        offres["titre"].fillna("") + " — " + offres["texte_brut"].fillna("")
    ).str.strip()

    # Cibler les offres qui n'ont pas encore de compétences extraites
    offres_sans_comp = offres[~offres["id_offre"].isin(comp_ext["id_offre"])].copy()
    print(f"Total offres : {len(offres)} | Offres à enrichir par NER : {len(offres_sans_comp)}")

    # Modèle d'embeddings multilingues pour l'alignement sémantique
    embed_model = SentenceTransformer("BAAI/bge-m3")
    ref_comp["texte_ref"] = (
        ref_comp["nom_fr"] + " | " +
        ref_comp["nom_ar"] + " | " +
        ref_comp["nom_en"] + " | " +
        ref_comp["synonymes"].str.replace("|", ", ", regex=False) + " | " +
        ref_comp["darija_variantes"].str.replace("|", ", ", regex=False)
    )
    emb_comp = embed_model.encode(ref_comp["texte_ref"].tolist(), normalize_embeddings=True)

    # Modèle NER multilingue zero-shot
    ner_model = GLiNER.from_pretrained("urchade/gliner_multi-v2.1")
    labels_ner = ["compétence technique", "outil logiciel", "soft skill", "langue"]

    nouvelles_extractions = []
    for _, row in offres_sans_comp.iterrows():
        texte = str(row["texte_nlp"])[:1000]
        entites = ner_model.predict_entities(texte, labels_ner, threshold=0.45)
        if not entites:
            continue

        spans = [e["text"] for e in entites]
        emb_spans = embed_model.encode(spans, normalize_embeddings=True)
        sims = cosine_similarity(emb_spans, emb_comp)

        for idx_span, ent in enumerate(entites):
            best_c = int(np.argmax(sims[idx_span]))
            if sims[idx_span, best_c] >= similarity_threshold:
                nouvelles_extractions.append({
                    "id_offre": row["id_offre"],
                    "compétence_brute": ent["text"],
                    "compétence_normalisée": ref_comp.iloc[best_c]["nom_fr"],
                    "catégorie": ref_comp.iloc[best_c]["catégorie"],
                    "langue_source": row["langue"],
                    "méthode_extraction": "GLiNER_BGE_M3",
                })

    df_new = pd.DataFrame(nouvelles_extractions)
    comp_ext_complet = pd.concat([comp_ext, df_new], ignore_index=True).drop_duplicates(
        subset=["id_offre", "compétence_normalisée"]
    )

    out_path = os.path.join(PROCESSED_DIR, "competences_extraites_complet.csv")
    comp_ext_complet.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Extraction terminée : {len(comp_ext_complet)} lignes sauvegardées dans {out_path}")


if __name__ == "__main__":
    run_ner_enrichment()
