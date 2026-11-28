"""
Phase 0 : Prétraitement complet, dédoublonnage strict (Règles 4 & 5),
nettoyage des fins de phrases coupées à 900 caractères (sans hallucination)
et contrôle d'intégrité référentielle en cascade avant l'extraction NER.
"""
import csv
import os
import re
import pandas as pd

RAW_DIR = os.path.join("data", "raw")


def nettoyer_troncature_900(texte: str, is_imputed: bool = False) -> tuple[str, bool]:
    """
    Corrige proprement les descriptions coupées à 900 caractères sans inventer de contenu :
    - retire le mot coupé en fin de chaîne et les connecteurs/articles orphelins (FR / EN / AR) ;
    - marque l'offre via le booléen texte_tronque_900.
    """
    if pd.isna(texte):
        return "", False

    s = str(texte)
    est_tronque = (not is_imputed) and (len(s) == 900)
    if not est_tronque:
        return s.strip(), False

    s_clean = s.rstrip()
    if s_clean.endswith((".", "!", "?", "؟", "…")):
        return s_clean, True

    # 1. Supprimer le dernier mot potentiellement coupé en plein milieu
    if not s.endswith((" ", "\n", "\t")):
        last_space = s_clean.rfind(" ")
        if last_space > 0:
            s_clean = s_clean[:last_space].rstrip()

    # 2. Supprimer la ponctuation faible et les mots-outils orphelins (FR / EN / AR)
    orphelins = re.compile(
        r"(?:[,;:\-–—/\(\[]|\b(?:and|or|the|a|an|to|of|in|on|for|with|by|as|at|is|are|will|can|our|your|their|this|that|"
        r"et|ou|de|du|des|le|la|les|un|une|en|dans|pour|avec|par|sur|au|aux|qui|que|dont|où|est|sont|votre|notre|nos|vos|"
        r"و|في|من|إلى|على|عن|مع|أو|أن|التي|الذي))\s*$|(?:[ldnjmstcquLDNJMSTCQU]['’])\s*$",
        flags=re.IGNORECASE,
    )
    prev = None
    while prev != s_clean:
        prev = s_clean
        s_clean = orphelins.sub("", s_clean).rstrip()

    # 3. Clore proprement le segment par une ellipse
    if s_clean and not s_clean.endswith((".", "!", "?", "؟", "…")):
        s_clean = s_clean + "…"

    return s_clean, True


def run_preprocessing():
    # Chargement des tables
    offres = pd.read_csv(os.path.join(RAW_DIR, "offres_emploi.csv"), encoding="utf-8-sig")
    comp = pd.read_csv(os.path.join(RAW_DIR, "competences_extraites.csv"), encoding="utf-8-sig")
    reg_sec = pd.read_csv(os.path.join(RAW_DIR, "regions_secteurs.csv"), encoding="utf-8-sig")
    dico = pd.read_csv(os.path.join(RAW_DIR, "dictionnaire_donnees.csv"), encoding="utf-8-sig")

    nb_offres_init = len(offres)
    nb_comp_init = len(comp)

    # --- ÉTAPE 1 : Normalisation temporaire ---
    df = offres.copy()
    df["_url_norm"] = df["source_url"].fillna("").str.strip().str.rstrip("/")
    df["_ent_norm"] = df["entreprise"].fillna("").str.strip().str.lower()
    df["_tit_norm"] = df["titre"].fillna("").str.strip().str.lower()
    df["_txt_norm"] = df["texte_brut"].fillna("").str.strip().str.lower()
    df["_vil_norm"] = df["ville"].fillna("").str.strip().str.lower()
    df["_dat_norm"] = df["date_publication"].fillna("").astype(str).str.strip()

    # --- ÉTAPE 2 : Règle 4 (Dédoublonnage des URLs directes d'annonces) ---
    mask_direct = df["qualite_url"] == "URL_directe_annonce"
    df_direct = df[mask_direct].drop_duplicates(subset=["_url_norm"], keep="first")
    df_portail = df[~mask_direct]
    df = pd.concat([df_direct, df_portail], ignore_index=True)

    # --- ÉTAPE 3 : Règle 5 (Entreprise + Titre + Description + Date) ---
    # 3a. Doublons exacts dans la même ville
    df = df.drop_duplicates(
        subset=["_ent_norm", "_tit_norm", "_txt_norm", "_vil_norm", "_dat_norm"],
        keep="first",
    ).copy()

    # 3b. Si la même offre existe avec une ville précise ET "Multi-villes / Non spécifié", garder la ville précise
    group_4 = ["_ent_norm", "_tit_norm", "_txt_norm", "_dat_norm"]
    has_specific_city = df.groupby(group_4)["_vil_norm"].transform(
        lambda s: (s != "multi-villes / non spécifié").any()
    )
    is_unspecified = df["_vil_norm"] == "multi-villes / non spécifié"
    df = df[~(has_specific_city & is_unspecified)].copy()

    # Nettoyage des colonnes temporaires et tri par identifiant
    temp_cols = ["_url_norm", "_ent_norm", "_tit_norm", "_txt_norm", "_vil_norm", "_dat_norm"]
    df = df.drop(columns=temp_cols).sort_values("id_offre").reset_index(drop=True)

    # --- ÉTAPE 4 : Nettoyage des phrases coupées à 900 caractères ---
    if "texte_tronque_900" not in df.columns:
        res_tronc = [
            nettoyer_troncature_900(row["texte_brut"], bool(row["description_imputee"]))
            for _, row in df.iterrows()
        ]
        df["texte_brut"] = [r[0] for r in res_tronc]
        df["texte_tronque_900"] = [r[1] for r in res_tronc]

    # --- ÉTAPE 5 : Intégrité référentielle en cascade ---
    valid_ids = set(df["id_offre"])
    comp_clean = comp[comp["id_offre"].isin(valid_ids)].reset_index(drop=True)
    assert len(set(comp_clean["id_offre"]) - valid_ids) == 0, "Clés orphelines détectées !"

    # Recalcul des effectifs dans regions_secteurs.csv
    counts_rs = df.groupby(["région", "secteur"]).size().reset_index(name="nombre_offres_maj")
    reg_sec_clean = reg_sec.merge(counts_rs, on=["région", "secteur"], how="inner")
    reg_sec_clean["nombre_offres"] = reg_sec_clean["nombre_offres_maj"]
    reg_sec_clean = reg_sec_clean.drop(columns=["nombre_offres_maj"])

    # Mise à jour des compteurs dans dictionnaire_donnees.csv
    row_counts = {
        "offres_emploi.csv": len(df),
        "competences_extraites.csv": len(comp_clean),
        "regions_secteurs.csv": len(reg_sec_clean),
    }
    for fname, cnt in row_counts.items():
        dico.loc[dico["nom_fichier"] == fname, "nombre_lignes"] = cnt
    dico.loc[dico["nom_fichier"] == "offres_emploi.csv", "nombre_colonnes"] = len(df.columns)

    # Sauvegarde des fichiers mis à jour
    df.to_csv(os.path.join(RAW_DIR, "offres_emploi.csv"), index=False, encoding="utf-8-sig", quoting=csv.QUOTE_NONNUMERIC)
    comp_clean.to_csv(os.path.join(RAW_DIR, "competences_extraites.csv"), index=False, encoding="utf-8-sig", quoting=csv.QUOTE_NONNUMERIC)
    reg_sec_clean.to_csv(os.path.join(RAW_DIR, "regions_secteurs.csv"), index=False, encoding="utf-8-sig", quoting=csv.QUOTE_NONNUMERIC)
    dico.to_csv(os.path.join(RAW_DIR, "dictionnaire_donnees.csv"), index=False, encoding="utf-8-sig", quoting=csv.QUOTE_NONNUMERIC)

    print(f"Offres finales : {len(df)} ({nb_offres_init - len(df)} doublons supprimés)")
    print(f"Descriptions tronquées à 900 car. nettoyées et marquées : {int(df['texte_tronque_900'].sum())}")
    print(f"Compétences extraites finales : {len(comp_clean)} ({nb_comp_init - len(comp_clean)} orphelines retirées)")


if __name__ == "__main__":
    run_preprocessing()
