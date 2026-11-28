# Analyse du Marché de l'Emploi Marocain par NLP

## Ordre d'exécution du pipeline

1. `python src/00_pretraitement.py` *(déjà exécuté sur `data/raw/` : dédoublonnage Règles 4 & 5 + nettoyage des coupures à 900 caractères)*
2. *(Optionnel — sur machine connectée à Internet)* `python src/00b_enrichissement_urls.py` *(récupération des descriptions > 900 car. via API SmartRecruiters, Workday CXS et JSON-LD)*
3. `python src/01_ner_extraction.py` *(extraction NER multilingue FR / AR / EN / Darija via GLiNER + BAAI/bge-m3)*
4. `python src/02_clustering_tm.py` *(clustering sémantique et Topic Modeling dynamique 2024–2026 via BERTopic)*
5. `python src/03_matching_carto.py` *(adéquation compétences/formations et cartographie régionale)*
6. `python src/04_validation_nlp.py` *(audit d'intégrité et échantillon stratifié d'évaluation manuelle)*
7. `streamlit run app/app.py` *(tableau de bord interactif)*
