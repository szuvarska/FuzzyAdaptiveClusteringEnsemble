"""Set-correlation metrics used by ACE's Stage 2, for crisp and fuzzy cluster vectors."""
from abc import ABC, abstractmethod

import numpy as np


class BaseMetrics(ABC):
    @abstractmethod
    def cardinality(self, a: np.ndarray) -> float:
        """Size of a cluster."""

    @abstractmethod
    def overlap_matrix(self, A: np.ndarray, B: np.ndarray, size_a: np.ndarray, size_b: np.ndarray) -> np.ndarray:
        """Similarity between every column of A and every column of B."""

    def cardinalities(self, theta: np.ndarray) -> np.ndarray:
        return np.array([self.cardinality(theta[:, g]) for g in range(theta.shape[1])])

    def set_correlation_matrix(self, A: np.ndarray, B: np.ndarray, n: int,
                               size_a: np.ndarray = None, size_b: np.ndarray = None) -> np.ndarray:
        """
        (n * overlap - sqrt(|a||b|)) / sqrt((n - |a|)(n - |b|)) for every column pair (a in A, b in B);
        0 where a cluster is empty or contains all n objects. Cluster sizes can be passed in if known.
        """
        size_a = self.cardinalities(A) if size_a is None else np.asarray(size_a, dtype=float)
        size_b = self.cardinalities(B) if size_b is None else np.asarray(size_b, dtype=float)
        valid = ((size_a > 0) & (size_a < n))[:, None] & ((size_b > 0) & (size_b < n))[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            numerator = n * self.overlap_matrix(A, B, size_a, size_b) - np.sqrt(np.outer(size_a, size_b))
            denominator = np.sqrt(np.outer(n - size_a, n - size_b))
            scores = numerator / denominator
        return np.where(valid & (denominator > 0), scores, 0.0)

    def set_correlation(self, a: np.ndarray, b: np.ndarray, n: int) -> float:
        return float(self.set_correlation_matrix(a[:, None], b[:, None], n)[0, 0])


class BaselineMetrics(BaseMetrics):
    """Crisp clusters: count of members and cosine overlap of the indicator vectors."""

    def cardinality(self, a):
        return float(np.sum(a > 0))

    def overlap_matrix(self, A, B, size_a, size_b):
        return (A.T @ B) / np.sqrt(np.outer(size_a, size_b))


class FuzzyMetrics(BaseMetrics):
    """
    Fuzzy clusters: size = sum of memberships capped at 1.

    ``correlation="pearson"`` (default): the similarity of two clusters is the Pearson correlation of their
    membership vectors. On 0/1 vectors this equals the crisp set correlation (phi coefficient), so it is
    the natural fuzzy generalisation. Pearson is scale-invariant, so merged clusters (sums of memberships,
    values > 1) are compared without clipping.
    ``correlation="set"``: the previous formula, set correlation with clipped memberships and cosine overlap.
    """

    def __init__(self, correlation: str = "pearson"):
        if correlation not in ("pearson", "set"):
            raise ValueError(f"correlation must be 'pearson' or 'set', got '{correlation}'")
        self.correlation = correlation

    def cardinality(self, a):
        return float(np.sum(np.clip(a, 0.0, 1.0)))

    def overlap_matrix(self, A, B, size_a, size_b):
        A, B = np.clip(A, 0.0, 1.0), np.clip(B, 0.0, 1.0)
        return (A.T @ B) / np.outer(np.linalg.norm(A, axis=0), np.linalg.norm(B, axis=0))

    def set_correlation_matrix(self, A, B, n, size_a=None, size_b=None):
        if self.correlation == "set":
            return super().set_correlation_matrix(A, B, n, size_a, size_b)
        return pearson_correlation_matrix(A, B)


def pearson_correlation_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pearson correlation between every column of A and every column of B; 0 where a column is constant."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    A_c = A - A.mean(axis=0)
    B_c = B - B.mean(axis=0)
    norm_a = np.linalg.norm(A_c, axis=0)
    norm_b = np.linalg.norm(B_c, axis=0)
    denominator = np.outer(norm_a, norm_b)
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = (A_c.T @ B_c) / denominator
    return np.where(denominator > 1e-12, np.clip(scores, -1.0, 1.0), 0.0)
