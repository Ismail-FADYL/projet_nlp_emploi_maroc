"""
Phase 0 : Nettoyage, normalisation des dates, imputation contrôlée des textes vides,
dédoublonnage strict (Règles 4 & 5) et nettoyage des coupures à 900 caractères.
Conserve data/raw/ intact et écrit les tables propres dans data/interim/.
"""
import csv
import re
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import DATA_RAW, DATA_INTERIM, ensure_directories
import importlib
lire_csv_resilient = importlib.import_module("src.data_processing.00_audit_donnees").lire_csv_resilient

def classer_qualite_url(url: str) -> str:
    """Distingue une URL directe d'annonce d'une URL générique de portail."""
    u = str(url or "").strip().lower()
    if not u:
        return "URL_manquante"
    portails_generiques = (
        "rekrute.com/offres-emploi-maroc.html",
        "emploi.ma/recherche-jobs-maroc",
        "anapec.org/home-page-o1/chercheur-emploi",
        "emploi-public.ma/fr/index.asp",
        "dreamjob.ma/",
        "alwadifa-maroc.com/",
    )
    if any(u.endswith(p) or u.rstrip("/") == f"https://www.{p.rstrip('/')}" for p in portails_generiques):
        return "URL_portail_categorie"
    return "URL_directe_annonce"


def nettoyer_troncature_900(texte: str, is_imputed: bool = False) -> tuple[str, bool]:
    """Supprime proprement le dernier mot coupé et les connecteurs orphelins à 900 caractères."""
    if pd.isna(texte):
        return "", False
    s = str(texte)
    if is_imputed or len(s) < 900:
        return s.strip(), False

    s_clean = s.rstrip()
    if s_clean.endswith((".", "!", "?", "؟", "…")):
        return s_clean, True

    if not s.endswith((" ", "\n", "\t")):
        last_space = s_clean.rfind(" ")
        if last_space > 0:
            s_clean = s_clean[:last_space].rstrip()

    orphelins = re.compile(
        r"(?:[,;:\-–—/\(\[•·]|\b(?:and|or|the|a|an|to|of|in|on|for|with|by|as|at|is|are|will|can|our|your|their|this|that|"
        r"et|ou|de|du|des|le|la|les|un|une|en|dans|pour|avec|par|sur|au|aux|qui|que|dont|où|est|sont|votre|notre|nos|vos|"
        r"و|في|من|إلى|على|عن|مع|أو|أن|التي|الذي))\s*$|(?:\b[ldnjmstcquLDNJMSTCQU]['’])\s*$",
        flags=re.IGNORECASE,
    )
    prev = None
    while prev != s_clean:
        prev = s_clean
        s_clean = orphelins.sub("", s_clean).rstrip()

    if s_clean and not s_clean.endswith((".", "!", "?", "؟", "…")):
        s_clean = s_clean + "…"
    return s_clean, True


def run_preprocessing() -> pd.DataFrame:
    ensure_directories()

    offres, enc_offres, repaired = lire_csv_resilient(DATA_RAW / "offres_emploi.csv")
    comp, _, _ = lire_csv_resilient(DATA_RAW / "competences_extraites.csv")
    reg_sec, _, _ = lire_csv_resilient(DATA_RAW / "regions_secteurs.csv")

    print(f"Lecture offres_emploi.csv ({enc_offres}, {repaired} ligne(s) réparée(s)) : {len(offres)} lignes")

    # 1. Normalisation des dates au format ISO YYYY-MM-DD
    parsed_dates = pd.to_datetime(offres["date_publication"], format="mixed", errors="coerce")
    offres["date_publication"] = parsed_dates.dt.strftime("%Y-%m-%d").fillna(offres["date_publication"])

    # 2. Détection et imputation contrôlée des descriptions vides
    txt_clean = offres["texte_brut"].fillna("").astype(str).str.strip()
    is_empty = (txt_clean == "") | (txt_clean.str.lower() == "nan")
    offres["description_imputee"] = is_empty
    offres.loc[is_empty, "texte_brut"] = offres.loc[is_empty].apply(
        lambda r: (
            f"Offre d'emploi pour le poste de {r['titre']} chez {r['entreprise']} "
            f"(secteur {r['secteur']}, localisation {r['ville']}, contrat {r['type_contrat']})."
        ),
        axis=1,
    )

    # 3. Qualification des URLs
    offres["qualite_url"] = offres["source_url"].apply(classer_qualite_url)

    # 4. Dédoublonnage strict (Règles 4 & 5)
    df = offres.copy()
    df["_url_norm"] = df["source_url"].fillna("").str.strip().str.rstrip("/")
    df["_ent_norm"] = df["entreprise"].fillna("").str.strip().str.lower()
    df["_tit_norm"] = df["titre"].fillna("").str.strip().str.lower()
    df["_txt_norm"] = df["texte_brut"].fillna("").str.strip().str.lower()
    df["_vil_norm"] = df["ville"].fillna("").str.strip().str.lower()
    df["_dat_norm"] = df["date_publication"].fillna("").astype(str).str.strip()

    mask_direct = df["qualite_url"] == "URL_directe_annonce"
    df_direct = df[mask_direct].drop_duplicates(subset=["_url_norm"], keep="first")
    df_portail = df[~mask_direct]
    df = pd.concat([df_direct, df_portail], ignore_index=True)

    df = df.drop_duplicates(
        subset=["_ent_norm", "_tit_norm", "_txt_norm", "_vil_norm", "_dat_norm"],
        keep="first",
    ).copy()

    group_4 = ["_ent_norm", "_tit_norm", "_txt_norm", "_dat_norm"]
    has_specific_city = df.groupby(group_4)["_vil_norm"].transform(
        lambda s: (s != "multi-villes / non spécifié").any()
    )
    is_unspecified = df["_vil_norm"] == "multi-villes / non spécifié"
    df = df[~(has_specific_city & is_unspecified)].copy()

    temp_cols = ["_url_norm", "_ent_norm", "_tit_norm", "_txt_norm", "_vil_norm", "_dat_norm"]
    df = df.drop(columns=temp_cols).sort_values("id_offre").reset_index(drop=True)

    # 5. Nettoyage des descriptions coupées à 900 caractères
    res_900 = [
        nettoyer_troncature_900(r["texte_brut"], bool(r["description_imputee"]))
        for _, r in df.iterrows()
    ]
    df["texte_brut"] = [x[0] for x in res_900]
    df["texte_tronque_900"] = [x[1] for x in res_900]
    df["statut_description"] = [
        "imputee_metadonnees" if imp else ("tronquee_900_nettoyee" if tr else "complete_ou_phrase_close")
        for imp, tr in zip(df["description_imputee"], df["texte_tronque_900"])
    ]

    # 6. Intégrité référentielle en cascade dans data/interim/
    valid_ids = set(df["id_offre"])
    comp_clean = comp[comp["id_offre"].isin(valid_ids)].reset_index(drop=True)

    counts_rs = df.groupby(["région", "secteur"]).size().reset_index(name="nombre_offres_maj")
    reg_sec_clean = reg_sec.merge(counts_rs, on=["région", "secteur"], how="inner")
    reg_sec_clean["nombre_offres"] = reg_sec_clean["nombre_offres_maj"]
    reg_sec_clean = reg_sec_clean.drop(columns=["nombre_offres_maj"])

    df.to_csv(DATA_INTERIM / "offres_emploi_clean.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_NONNUMERIC)
    comp_clean.to_csv(DATA_INTERIM / "competences_extraites_clean.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_NONNUMERIC)
    reg_sec_clean.to_csv(DATA_INTERIM / "regions_secteurs_clean.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_NONNUMERIC)

    print(f"Sauvegarde dans data/interim/ terminée : {len(df)} offres | {len(comp_clean)} compétences")
    return df


if __name__ == "__main__":
    run_preprocessing()