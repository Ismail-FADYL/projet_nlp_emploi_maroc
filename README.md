# Analyse du marché de l'emploi marocain par NLP

Projet de Master visant à extraire les compétences des offres d'emploi, repérer les métiers émergents et comparer les compétences recherchées aux formations proposées.

## Structure
- `data/raw/` : fichiers sources originaux, à conserver sans modification.
- `data/interim/` : données intermédiaires.
- `data/processed/` : données préparées pour les analyses.
- `notebooks/` : exploration et expérimentations.
- `src/` : scripts Python organisés par module NLP.
- `models/` : modèles et artefacts entraînés.
- `reports/` : figures, tableaux et résultats.
- `app/` : application Streamlit.
- `tests/` : tests du projet.
- `docs/` : documentation.

## Démarrage
1. Placer les fichiers CSV autorisés dans `data/raw/`.
2. Créer un environnement virtuel : `python -m venv .venv`
3. L'activer sous PowerShell : `.venv\\Scripts\\Activate.ps1`
4. Installer les dépendances : `pip install -r requirements.txt`
5. Lancer l'audit : `python src/data_processing/00_audit_donnees.py`

L'audit est un premier diagnostic. En cas d'erreur de lecture CSV, ne pas ignorer ni supprimer les lignes : examiner le séparateur, l'encodage et les guillemets.
