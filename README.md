# Analyse du Marché de l'Emploi Marocain par NLP Multilingue

Projet de Master (M1) d'ingénierie des données et de Traitement Automatique des Langues (NLP) appliqué au marché de l'emploi au Maroc. Ce pipeline traite un corpus multilingue (**Français, Arabe, Anglais et Darija**) de **12 038 offres et concours d'emploi** afin de :

1. **Auditer et nettoyer** les données brutes sans altérer la source (`12 032` offres uniques retenues).
2. **Extraire et normaliser** les compétences techniques, outils, *soft skills* et langues vers un référentiel marocain de **42 compétences** (`GLiNER` + `BAAI/bge-m3`).
3. **Détecter les métiers émergents (2024–2026)** par clustering sémantique (`UMAP` + `HDBSCAN`) et Topic Modeling dynamique (`BERTopic`).
4. **Mesurer l'adéquation Emploi $\leftrightarrow$ Formation** entre les compétences demandées par les recruteurs et **22 formations supérieures et professionnelles marocaines**.
5. **Cartographier la demande** à travers les **12 régions administratives** et les secteurs d'activité, avec restitution via un **tableau de bord interactif Streamlit**.

---

## 1. Architecture du Projet (Rôle des Dossiers et des Fichiers)

```text
projet_nlp_emploi_maroc/
├── app/                          # Interface web interactive Streamlit
│   ├── app.py                    # Tableau de bord principal à 4 onglets analytiques
│   └── pages/                    # Répertoire réservé aux pages secondaires multipages
├── data/                         # Gestion des données en 3 niveaux (Raw / Interim / Processed)
│   ├── raw/                      # Données sources originales immuables (ne jamais modifier)
│   │   ├── offres_emploi.csv
│   │   ├── referentiel_competences.csv
│   │   ├── competences_extraites.csv
│   │   ├── formations.csv
│   │   ├── correspondance_competences_formations.csv
│   │   ├── metiers_emergents.csv
│   │   ├── regions_secteurs.csv
│   │   └── dictionnaire_donnees.csv
│   ├── interim/                  # Données nettoyées et dédoublonnées (générées par Phase 0)
│   │   ├── offres_emploi_clean.csv
│   │   ├── competences_extraites_clean.csv
│   │   └── regions_secteurs_clean.csv
│   └── processed/                # Résultats finaux enrichis par les modèles NLP (Phases 1 à 5)
│       ├── competences_extraites_complet.csv
│       ├── resultats_clusters_metiers.csv
│       ├── evolution_metiers_2024_2026.csv
│       ├── offres_avec_clusters_2024_2026.csv
│       ├── matching_automatique_competences_formations.csv
│       ├── cartographie_detaillee_region_secteur.csv
│       └── echantillon_evaluation_ner_50.csv
├── docs/                         # Documentation méthodologique et technique
│   ├── methodologie.md           # Protocole scientifique en 8 étapes du projet
│   └── documentation_technique.md# Choix d'architecture et spécifications techniques
├── models/                       # Cache local des embeddings précalculés (.npy / SHA-256)
├── notebooks/                    # Notebooks Jupyter (.ipynb) d'exploration et prototypage
├── reports/                      # Livrables graphiques, tableaux et synthèse du mémoire
│   ├── resultats_analyse.md      # Rapport chiffré généré automatiquement après validation
│   ├── figures/                  # Graphiques haute résolution (PNG 300 dpi)
│   └── tables/                   # Tableaux de synthèse CSV prêts pour le rapport
├── src/                          # Code source modulaire du pipeline NLP
│   ├── run_pipeline.py           # Orchestrateur principal (exécute les étapes 1 à 6)
│   ├── utils/
│   │   └── config.py             # Chemins centralisés, constantes et noms des modèles
│   ├── data_processing/
│   │   ├── 00_audit_donnees.py   # Diagnostic non destructif et lecture résiliente CSV
│   │   └── pretraitement.py      # Nettoyage, imputation contrôlée et dédoublonnage strict
│   ├── embeddings/
│   │   └── bge_embedder.py       # Encodeur BAAI/bge-m3 avec mise en cache disque
│   ├── ner/
│   │   └── extraction_competences.py # Extraction NER zero-shot (GLiNER + BGE-M3)
│   ├── clustering/
│   │   └── bertopic_metiers.py   # Clustering UMAP/HDBSCAN et BERTopic temporel
│   ├── matching/
│   │   └── adequation_formations.py  # Similarité cosinus Compétences <-> Formations
│   ├── analysis/
│   │   └── cartographie_secteurs.py  # Analyse Région x Secteur et génération des figures
│   └── evaluation/
│       └── validation_nlp.py     # Audit d'intégrité, métriques P/R/F1 et rapport Markdown
├── tests/                        # Tests unitaires et d'intégrité référentielle
│   └── test_pipeline.py          # Suite de validation automatisée (pytest)
├── .gitignore                    # Fichiers ignorés par Git (.venv, caches, modèles lourds)
├── requirements.txt              # Liste des dépendances Python du projet
└── README.md                     # Documentation complète du projet (ce fichier)