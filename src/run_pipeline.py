"""Orchestrateur complet du pipeline NLP Emploi Maroc."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_processing.pretraitement import run_preprocessing
from src.analysis.cartographie_secteurs import run_cartographie_et_figures
from src.evaluation.validation_nlp import run_validation_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Exécution du pipeline NLP Emploi Maroc")
    parser.add_argument(
        "--skip-models",
        action="store_true",
        help="Exécute uniquement le prétraitement, la cartographie et la validation sans télécharger les modèles Transformer.",
    )
    args = parser.parse_args()

    print("=== ÉTAPE 1/6 : PRÉTRAITEMENT & INTÉGRITÉ (data/interim/) ===")
    run_preprocessing()

    if not args.skip_models:
        from src.ner.extraction_competences import run_ner_enrichment
        from src.clustering.bertopic_metiers import run_clustering_and_topics
        from src.matching.adequation_formations import run_matching_formations

        print("\n=== ÉTAPE 2/6 : EXTRACTION NER MULTILINGUE (GLiNER + BGE-M3) ===")
        run_ner_enrichment()

        print("\n=== ÉTAPE 3/6 : CLUSTERING & TOPIC MODELING (BERTopic 2024-2026) ===")
        run_clustering_and_topics()

        print("\n=== ÉTAPE 4/6 : MATCHING COMPÉTENCES <-> FORMATIONS ===")
        run_matching_formations()
    else:
        print("\n[Mode --skip-models] Étapes NER, BERTopic et Matching sémantique ignorées.")

    print("\n=== ÉTAPE 5/6 : CARTOGRAPHIE RÉGIONALE & FIGURES ===")
    run_cartographie_et_figures()

    print("\n=== ÉTAPE 6/6 : VALIDATION SCIENTIFIQUE & RAPPORT ===")
    run_validation_suite()


if __name__ == "__main__":
    main()