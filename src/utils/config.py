"""Chemins et constantes centralisés du projet NLP Emploi Maroc."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_INTERIM = ROOT_DIR / "data" / "interim"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
NER_MODEL_NAME = "urchade/gliner_multi-v2.1"


def ensure_directories() -> None:
    """Crée l'ensemble des répertoires de sortie s'ils n'existent pas."""
    for directory in (
        DATA_INTERIM,
        DATA_PROCESSED,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        TABLES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)