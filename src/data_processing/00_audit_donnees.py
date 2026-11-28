"""Point de départ pour l'audit des fichiers CSV du projet."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"


def main():
    for path in sorted(RAW_DIR.glob("*.csv")):
        try:
            df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
            print(f"\\n--- {path.name} ---")
            print(f"Dimensions : {df.shape[0]} lignes x {df.shape[1]} colonnes")
            print("Colonnes :", list(df.columns))
            print("Valeurs manquantes :\\n", df.isna().sum())
        except Exception as exc:
            print(f"ERREUR de lecture pour {path.name}: {exc}")
            print("Ne pas supprimer de lignes : examiner le format et l'encodage du CSV.")


if __name__ == "__main__":
    main()
