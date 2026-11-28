"""
Phase 2 : Embeddings multilingues (BAAI/bge-m3), clustering (UMAP + HDBSCAN)
et Topic Modeling dynamique (BERTopic) sur la période 2024-2026 pour repérer
les métiers émergents au Maroc.
"""
import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)


def run_clustering_and_topics(min_cluster_size: int = 35):
    offres = pd.read_csv(os.path.join(RAW_DIR, "offres_emploi.csv"), encoding="utf-8-sig")

    offres["texte_nlp"] = (
        offres["titre"].fillna("") + " — " + offres["texte_brut"].fillna("")
    ).str.strip()

    # Filtrage temporel sur la fenêtre récente 2024-2026
    offres_recentes = (
        offres[
            (offres["date_publication"] >= "2024-01-01")
            & (~offres["description_imputee"])
        ]
        .drop_duplicates(subset=["texte_brut"], keep="first")
        .copy()
        .reset_index(drop=True)
    )
    
    print(f"Offres retenues pour la modélisation (2024-2026) : {len(offres_recentes)}")

    model = SentenceTransformer("BAAI/bge-m3")
    docs = offres_recentes["texte_nlp"].tolist()
    embeddings = model.encode(
        docs, batch_size=32, show_progress_bar=True, normalize_embeddings=True
    )

    umap_model = UMAP(
        n_neighbors=15, n_components=10, min_dist=0.0, metric="cosine", random_state=42
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    vectorizer_model = CountVectorizer(ngram_range=(1, 2), min_df=5)

    topic_model = BERTopic(
        embedding_model=model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        calculate_probabilities=False,
        verbose=True,
    )

    topics, _ = topic_model.fit_transform(docs, embeddings)
    offres_recentes["cluster_id"] = topics

    # Projection 2D UMAP pour la visualisation interactive
    umap_2d = UMAP(
        n_neighbors=15, n_components=2, min_dist=0.1, metric="cosine", random_state=42
    ).fit_transform(embeddings)
    offres_recentes["umap_x"] = umap_2d[:, 0]
    offres_recentes["umap_y"] = umap_2d[:, 1]

    # Suivi temporel trimestriel
    timestamps = (
        pd.to_datetime(offres_recentes["date_publication"])
        .dt.to_period("Q")
        .astype(str)
        .tolist()
    )
    topics_over_time = topic_model.topics_over_time(docs, timestamps)

    topic_info = topic_model.get_topic_info()
    topic_info["nom_cluster_metier"] = topic_info["Name"].apply(
        lambda x: "Bruit / Non classé"
        if str(x).startswith("-1_")
        else " ".join(str(x).split("_")[1:4]).title()
    )

    topic_info.to_csv(
        os.path.join(PROCESSED_DIR, "resultats_clusters_metiers.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    topics_over_time.to_csv(
        os.path.join(PROCESSED_DIR, "evolution_metiers_2024_2026.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    offres_recentes.to_csv(
        os.path.join(PROCESSED_DIR, "offres_avec_clusters_2024_2026.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    print("Clustering et Topic Modeling terminés avec succès.")


if __name__ == "__main__":
    run_clustering_and_topics()
