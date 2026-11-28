"""Diagnostic initial non destructif des fichiers CSV de data/raw/."""
from pathlib import Path
import csv
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import DATA_RAW


def lire_csv_resilient(path: Path) -> tuple[pd.DataFrame, str, int]:
    """Lit un CSV en détectant l'encodage et en réparant les lignes à virgules non échappées."""
    raw_bytes = path.read_bytes()
    encoding_used = "utf-8-sig"
    text = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            encoding_used = enc
            break
        except UnicodeDecodeError:
            continue

    assert text is not None, f"Impossible de décoder {path.name}"
    rows = list(csv.reader(text.splitlines()))
    header = rows[0]
    expected_cols = len(header)
    repaired_rows = []
    repaired_count = 0

    for row in rows[1:]:
        if not row:
            continue
        if len(row) == expected_cols:
            repaired_rows.append(row)
        elif len(row) > expected_cols and expected_cols == 11:
            # Fusionne les virgules internes dans texte_brut (colonne index 9) sans perdre la ligne
            fixed = row[:9] + [",".join(row[9:-1])] + [row[-1]]
            repaired_rows.append(fixed)
            repaired_count += 1
        else:
            raise ValueError(f"Ligne malformée ({len(row)} colonnes) dans {path.name}: {row[:3]}")

    return pd.DataFrame(repaired_rows, columns=header), encoding_used, repaired_count


def main() -> None:
    print("=== AUDIT DIAGNOSTIC DES DONNÉES SOURCES (data/raw/) ===")
    for path in sorted(DATA_RAW.glob("*.csv")):
        df, enc, repaired = lire_csv_resilient(path)
        print(f"\n--- {path.name} (encodage={enc}, lignes_réparées={repaired}) ---")
        print(f"Dimensions : {df.shape[0]} lignes x {df.shape[1]} colonnes")
        print("Colonnes   :", list(df.columns))
        nulls = df.replace("", pd.NA).isna().sum()
        print("Manquants  :", nulls[nulls > 0].to_dict() if (nulls > 0).any() else "Aucun")


if __name__ == "__main__":
    main()