"""
Phase 2 : Clustering sémantique (UMAP + HDBSCAN) et Topic Modeling dynamique
(BERTopic) sur la fenêtre 2024–2026 pour identifier les métiers émergents.
"""
import sys
from pathlib import Path
import pandas as pd
from umap import UMAP
from hdbscan import HDBSCAN
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import DATA_INTERIM, DATA_PROCESSED, TABLES_DIR, ensure_directories
from src.embeddings.bge_embedder import BGEEmbedder


def run_clustering_and_topics(min_cluster_size: int = 35) -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_directories()

    offres = pd.read_csv(DATA_INTERIM / "offres_emploi_clean.csv", encoding="utf-8-sig")
    offres["texte_nlp"] = (
        offres["titre"].fillna("") + " — " + offres["texte_brut"].fillna("")
    ).str.strip()

    offres_recentes = (
        offres[
            (offres["date_publication"] >= "2024-01-01")
            & (~offres["description_imputee"])
        ]
        .drop_duplicates(subset=["texte_brut"], keep="first")
        .copy()
        .reset_index(drop=True)
    )
    print(f"Offres retenues pour BERTopic (2024-2026) : {len(offres_recentes)}")

    embedder = BGEEmbedder()
    docs = offres_recentes["texte_nlp"].tolist()
    embeddings = embedder.encode(
        docs, batch_size=32, cache_name="offres_2024_2026_bge", show_progress_bar=True
    )

    umap_model = UMAP(n_neighbors=15, n_components=10, min_dist=0.0, metric="cosine", random_state=42)
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    vectorizer_model = CountVectorizer(ngram_range=(1, 2), min_df=5)

    topic_model = BERTopic(
        embedding_model=embedder.model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        calculate_probabilities=False,
        verbose=True,
    )

    topics, _ = topic_model.fit_transform(docs, embeddings)
    offres_recentes["cluster_id"] = topics

    umap_2d = UMAP(n_neighbors=15, n_components=2, min_dist=0.1, metric="cosine", random_state=42).fit_transform(embeddings)
    offres_recentes["umap_x"] = umap_2d[:, 0]
    offres_recentes["umap_y"] = umap_2d[:, 1]

    timestamps = pd.to_datetime(offres_recentes["date_publication"]).dt.to_period("Q").astype(str).tolist()
    topics_over_time = topic_model.topics_over_time(docs, timestamps)

    topic_info = topic_model.get_topic_info()
    topic_info["nom_cluster_metier"] = topic_info["Name"].apply(
        lambda x: "Bruit / Non classé" if str(x).startswith("-1_") else " ".join(str(x).split("_")[1:4]).title()
    )

    topic_info.to_csv(DATA_PROCESSED / "resultats_clusters_metiers.csv", index=False, encoding="utf-8-sig")
    topics_over_time.to_csv(DATA_PROCESSED / "evolution_metiers_2024_2026.csv", index=False, encoding="utf-8-sig")
    offres_recentes.to_csv(DATA_PROCESSED / "offres_avec_clusters_2024_2026.csv", index=False, encoding="utf-8-sig")
    topic_info.head(20).to_csv(TABLES_DIR / "top_clusters_metiers.csv", index=False, encoding="utf-8-sig")

    print("Clustering et Topic Modeling terminés avec succès.")
    return topic_info, offres_recentes


if __name__ == "__main__":
    run_clustering_and_topics()