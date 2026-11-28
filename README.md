# Analyse du Marché de l'Emploi Marocain par NLP

Pipeline complet d'ingénierie des données et de traitement automatique du langage naturel (FR / AR / EN / Darija) pour l'extraction des compétences, le repérage des métiers émergents et l'évaluation de l'adéquation avec les formations au Maroc.

## Structure du projet

```text
projet_nlp_emploi_maroc/
├── data/
│   ├── raw/                  # 8 jeux de données CSV normalisés (UTF-8-SIG)
│   └── processed/            # Sorties générées par les scripts NLP (clusters, matching, heatmaps)
├── src/
│   ├── 01_ner_extraction.py  # Phase 1 : Enrichissement NER multilingue (GLiNER + BGE-M3)
│   ├── 02_clustering_tm.py   # Phase 2 : Embeddings BGE-M3, UMAP, HDBSCAN & BERTopic (2024-2026)
│   ├── 03_matching_carto.py  # Phases 3 & 4 : Similarité Formations et Cartographie Régionale
│   └── 04_validation_nlp.py  # Étape 5 : Audit d'intégrité et échantillon d'évaluation F1-score
├── app/
│   └── app.py                # Étape 6 : Interface interactive Streamlit (4 onglets)
├── requirements.txt
└── README.md
```

## Installation et exécution

1. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```
2. Exécuter le pipeline NLP étape par étape :
   ```bash
   python src/01_ner_extraction.py
   python src/02_clustering_tm.py
   python src/03_matching_carto.py
   python src/04_validation_nlp.py
   ```
3. Lancer l'application interactive :
   ```bash
   streamlit run app/app.py
   ```
