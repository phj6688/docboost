"""Semantic deduplication of extracted phrases using KeyBERT / CPU fallback."""
from __future__ import annotations

MODEL_NAME: str = "all-MiniLM-L6-v2"
DEFAULT_THRESHOLD: float = 0.75
DEFAULT_MAX_PHRASES: int = 20


def _gpu_dedup(phrases: list[str], threshold: float, max_phrases: int) -> list[str]:
    """Deduplicate using sentence-transformers embeddings on GPU."""
    import torch
    from sentence_transformers import SentenceTransformer
    import numpy as np

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(phrases, convert_to_tensor=True)
    embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)
    sim_matrix = (embeddings @ embeddings.T).cpu().numpy()

    kept: list[int] = []
    suppressed: set[int] = set()
    for i in range(len(phrases)):
        if i in suppressed:
            continue
        kept.append(i)
        for j in range(i + 1, len(phrases)):
            if sim_matrix[i, j] >= threshold:
                suppressed.add(j)
        if len(kept) >= max_phrases:
            break

    return [phrases[i] for i in kept]


def _cpu_dedup(phrases: list[str], threshold: float, max_phrases: int) -> list[str]:
    """CPU fallback: cosine similarity over TF-IDF vectors."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np

    if not phrases:
        return []

    vectorizer = TfidfVectorizer()
    try:
        tfidf = vectorizer.fit_transform(phrases).toarray()
    except ValueError:
        return phrases[:max_phrases]

    norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    tfidf_norm = tfidf / norms
    sim_matrix = tfidf_norm @ tfidf_norm.T

    kept: list[int] = []
    suppressed: set[int] = set()
    for i in range(len(phrases)):
        if i in suppressed:
            continue
        kept.append(i)
        for j in range(i + 1, len(phrases)):
            if sim_matrix[i, j] >= threshold:
                suppressed.add(j)
        if len(kept) >= max_phrases:
            break

    return [phrases[i] for i in kept]


def _cuda_available() -> bool:
    """Check CUDA availability without requiring torch at module level."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def semantic_dedup(
    phrases: list[str],
    threshold: float = DEFAULT_THRESHOLD,
    max_phrases: int = DEFAULT_MAX_PHRASES,
    model_name: str = MODEL_NAME,
) -> list[str]:
    """
    Deduplicate phrases by semantic similarity.
    GPU path: sentence-transformers (all-MiniLM-L6-v2).
    CPU fallback: cosine similarity over TF-IDF vectors.
    Keeps highest-scoring representative per cluster.
    """
    if not phrases:
        return []
    if len(phrases) == 1:
        return phrases

    if _cuda_available():
        return _gpu_dedup(phrases, threshold, max_phrases)
    return _cpu_dedup(phrases, threshold, max_phrases)
