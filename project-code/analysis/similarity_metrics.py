import numpy as np


def _to_feature_vector(arr, is_binary=False):
    sq = np.abs(arr.squeeze(0))             # (T, F)
    if is_binary:
        return (sq > 1e-8).any(axis=0).astype(np.float64)  # (F,) binary: feature changed yes/no
    return sq.sum(axis=0)                   # (F,) continuous: total importance per feature


def _to_feature_time_vector(arr):
    return np.abs(arr).reshape(-1)


def _to_feature_power_vector(arr, level='feature', is_binary=False):
    sq = arr.squeeze(0)                     # (T, F)
    if level == 'feature_time':
        return (sq ** 2).reshape(-1)        # (T*F,) — one entry per cell
    return _to_feature_vector(arr, is_binary=is_binary) ** 2  # (F,)


def complexity_spectral_entropy(arr, level='feature', is_binary=False):
    power = _to_feature_power_vector(arr, level=level, is_binary=is_binary)
    total = power.sum()
    if total == 0:
        return 0.0
    probs = power / total
    probs = probs[probs > 0]
    entropy = -float(np.sum(probs * np.log(probs)))
    max_ent = np.log(len(power))
    return float(entropy / max_ent) if max_ent > 0 else 0.0


def to_comparison_vector(arr, level='feature', is_binary=False):
    if level == 'feature_time':
        return _to_feature_time_vector(arr)
    return _to_feature_vector(arr, is_binary=is_binary)


def cosine_similarity(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def jaccard_similarity(a, b):
    a_bool = (a > 1e-8)
    b_bool = (b > 1e-8)
    union = int(np.sum(a_bool | b_bool))
    if union == 0:
        return 0.0
    return float(np.sum(a_bool & b_bool) / union)


def overlap_coefficient(a, b):
    """Overlap coefficient: |A & B| / min(|A|, |B|)."""
    a_bool = (a > 1e-8)
    b_bool = (b > 1e-8)
    min_size = min(int(np.sum(a_bool)), int(np.sum(b_bool)))
    if min_size == 0:
        return 0.0
    return float(np.sum(a_bool & b_bool) / min_size)


RANK_METRIC_FNS = {
    'jaccard': jaccard_similarity,
    'overlap': overlap_coefficient,
}


def binarize_top_k(vec, k):
    """Return binary vector with 1s at top-k positions by absolute value."""
    result = np.zeros_like(vec)
    if len(vec) <= k:
        result[:] = 1
        return result
    top_indices = np.argsort(-np.abs(vec))[:k]
    result[top_indices] = 1.0
    return result


SIMILARITY_FNS = {
    'cosine': cosine_similarity,
    'jaccard': jaccard_similarity,
}
