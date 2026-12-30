import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def _pair_threshold(row_a: pd.Series, row_b: pd.Series) -> float:
    """
    Implements Health Sentinel Fig. 4 logic flow for dynamic similarity thresholds:
    - Same category + same district -> Very Low threshold (0.15) to merge multi-outlet duplicates
    - Same category + one unspecified location -> Medium threshold (0.45)
    - Different categories or different known districts -> High/No-match threshold (0.85)
    """
    cat_same = row_a["event_category"] == row_b["event_category"]
    dist_a, dist_b = row_a["district"], row_b["district"]
    dist_same = (dist_a == dist_b) and (dist_a != "Statewide / Unspecified")
    one_blank = (dist_a == "Statewide / Unspecified") or (dist_b == "Statewide / Unspecified")

    if cat_same and dist_same:
        return 0.15  # Very low threshold -> cluster duplicates from different Tamil outlets
    elif cat_same and one_blank:
        return 0.45  # Medium threshold
    elif not cat_same and dist_same:
        return 0.65  # High threshold
    return 0.85      # Prevent chaining unrelated districts

def cluster_events_dfs(media_df: pd.DataFrame) -> pd.DataFrame:
    """
    Clusters same-day articles into unique health events using pairwise TF-IDF cosine similarity,
    rule-based match matrix, and Depth-First Search (DFS) connected components (Section 3.7).
    """
    if media_df.empty:
        return media_df

    df = media_df.reset_index(drop=True).copy()
    n = len(df)
    if n == 1:
        df["cluster_id"] = "EVT-001"
        df["source_count"] = 1
        df["msvc_status"] = "Pending Review"
        return df

    texts = (df["title"].fillna("") + " " + df["matched_keywords"].fillna("")).tolist()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(texts)
    sim_matrix = cosine_similarity(vec)

    # Build 2D adjacency match matrix (Table 12)
    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        adj[i, i] = 1
        for j in range(i + 1, n):
            thresh = _pair_threshold(df.iloc[i], df.iloc[j])
            if sim_matrix[i, j] >= thresh:
                adj[i, j] = 1
                adj[j, i] = 1

    # DFS to isolate disjoint graphs (unique event clusters)
    visited = [False] * n
    clusters = []
    for i in range(n):
        if not visited[i]:
            stack = [i]
            comp = []
            visited[i] = True
            while stack:
                node = stack.pop()
                comp.append(node)
                for nbr in range(n):
                    if adj[node, nbr] == 1 and not visited[nbr]:
                        visited[nbr] = True
                        stack.append(nbr)
            clusters.append(comp)

    # Aggregate each cluster into a single deduplicated event row
    unique_rows = []
    for idx, comp in enumerate(clusters, start=1):
        sub = df.iloc[comp]
        # Pick representative headline with highest severity
        rep = sub.sort_values(by=["severity_score", "number"], ascending=False).iloc[0].copy()
        # Conflict resolution: prefer specific district over Unspecified
        specific_dists = [d for d in sub["district"].unique() if d != "Statewide / Unspecified"]
        if specific_dists:
            rep["district"] = specific_dists[0]
        rep["cluster_id"] = f"EVT-{idx:03d}"
        rep["source_count"] = len(comp)
        rep["source"] = " | ".join(sorted(sub["source"].unique()))
        rep["number"] = int(sub["number"].max())
        rep["msvc_status"] = "Pending Review"
        unique_rows.append(rep)

    return pd.DataFrame(unique_rows).sort_values(by="severity_score", ascending=False).reset_index(drop=True)
