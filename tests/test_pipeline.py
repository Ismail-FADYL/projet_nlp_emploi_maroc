"""Tests unitaires et d'intégrité référentielle du pipeline NLP."""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import DATA_RAW, DATA_INTERIM
import importlib
lire_csv_resilient = importlib.import_module("src.data_processing.00_audit_donnees").lire_csv_resilient
from src.data_processing.pretraitement import run_preprocessing


def test_lecture_resiliente_raw():
    offres, _, _ = lire_csv_resilient(DATA_RAW / "offres_emploi.csv")
    assert len(offres) >= 12000
    assert list(offres.columns) == [
        "id_offre", "titre", "entreprise", "secteur", "ville",
        "région", "type_contrat", "date_publication", "langue",
        "texte_brut", "source_url",
    ]


def test_pretraitement_et_integrite():
    df = run_preprocessing()
    comp = pd.read_csv(DATA_INTERIM / "competences_extraites_clean.csv", encoding="utf-8-sig")
    reg_sec = pd.read_csv(DATA_INTERIM / "regions_secteurs_clean.csv", encoding="utf-8-sig")

    assert df["texte_brut"].isna().sum() == 0
    assert df["id_offre"].is_unique
    assert len(set(comp["id_offre"]) - set(df["id_offre"])) == 0
    assert int(reg_sec["nombre_offres"].sum()) == len(df)