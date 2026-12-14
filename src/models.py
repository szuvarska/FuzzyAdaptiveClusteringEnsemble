"""Base ensemble members: each turns a (sub)dataset into an n x k membership matrix."""
from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np
import skfuzzy as fuzz
from sklearn.cluster import KMeans

from src.metrics import BaseMetrics, BaselineMetrics, FuzzyMetrics


class BaseMemberClusterer(ABC):
    @abstractmethod
    def get_membership_matrix(self, X_train: np.ndarray, X_full: np.ndarray, k: int,
                              random_state: int) -> np.ndarray:
        """Fits on X_train and returns the (n_full x k) membership matrix of X_full."""

    @abstractmethod
    def get_metrics_strategy(self) -> BaseMetrics:
        """Set metrics matching this member's membership type."""


class KMeansMember(BaseMemberClusterer):
    """Single K-Means run (n_init=1 for diversity) -> binary indicator matrix."""

    def get_membership_matrix(self, X_train, X_full, k, random_state):
        labels = KMeans(n_clusters=k, n_init=1, random_state=random_state).fit(X_train).predict(X_full)
        return np.column_stack([(labels == c).astype(float) for c in np.unique(labels)])

    def get_metrics_strategy(self):
        return BaselineMetrics()


class FCMMember(BaseMemberClusterer):
    """
    Fuzzy C-Means -> continuous membership matrix in [0, 1].

    How the fuzzifier m is chosen for each base partition (``m_strategy``):
      "range"  - m_fuzz, or drawn uniformly from ``m_fuzz_range`` if given (original behaviour).
      "sj"     - Schwaemmle & Jensen (2010), from the member's own training data size N and dimension D:
                 m = 1 + (1418/N + 22.05) D^-2 + (12.33/N + 0.243) D^(-0.0406 ln N - 0.1134),
                 clipped to ``m_bounds`` (the fit is unreliable for low D, where it gives very large m).
      "target" - m found by bisection in ``m_bounds`` so that the member's normalised crispness
                 (mean max membership - 1/k) / (1 - 1/k) on its training data is closest to ``target_crispness``.
    ``correlation`` picks the cluster similarity used in Stage 2: "pearson" (default) or "set" (old formula).
    """

    def __init__(self, m_fuzz: float = 2.0, m_fuzz_range: Optional[Tuple[float, float]] = None,
                 correlation: str = "pearson", m_strategy: str = "range",
                 m_bounds: Tuple[float, float] = (1.05, 2.5), target_crispness: float = 0.5,
                 n_bisection_steps: int = 7):
        if m_strategy not in ("range", "sj", "target"):
            raise ValueError(f"m_strategy must be 'range', 'sj' or 'target', got '{m_strategy}'")
        self.m_fuzz = m_fuzz
        self.m_fuzz_range = m_fuzz_range
        self.correlation = correlation
        self.m_strategy = m_strategy
        self.m_bounds = m_bounds
        self.target_crispness = target_crispness
        self.n_bisection_steps = n_bisection_steps
        self.last_m_fuzz_ = m_fuzz
        self.m_history_ = []  # fuzzifier used by every call, in order

    @staticmethod
    def schwaemmle_jensen_m(n: int, d: int) -> float:
        """Fuzzifier estimate of Schwaemmle & Jensen (2010), as implemented in Mfuzz::mestimate."""
        n, d = float(max(n, 2)), float(max(d, 1))
        return 1.0 + (1418.0 / n + 22.05) * d ** -2 + (12.33 / n + 0.243) * d ** (-0.0406 * np.log(n) - 0.1134)

    @staticmethod
    def crispness(u: np.ndarray) -> float:
        """Normalised crispness of a (k x n) membership matrix: 0 = uniform memberships, 1 = crisp."""
        k = u.shape[0]
        if k < 2 or not np.all(np.isfinite(u)):
            return 1.0
        return float((np.mean(np.max(u, axis=0)) - 1.0 / k) / (1.0 - 1.0 / k))

    @staticmethod
    def _fit(X_train, k, m, random_state):
        np.random.seed(random_state)  # skfuzzy draws its initial partition from np.random
        centers, u, *_ = fuzz.cluster.cmeans(X_train.T, c=k, m=m, error=0.005, maxiter=1000, init=None)
        return centers, u

    def _choose_m(self, X_train, k, random_state):
        """Returns (m, centers or None); centers are reused when the search already fitted the final m."""
        lo, hi = self.m_bounds
        if self.m_strategy == "sj":
            return float(np.clip(self.schwaemmle_jensen_m(*X_train.shape), lo, hi)), None
        if self.m_strategy == "target":
            # crispness falls as m grows: too crisp -> raise m, too fuzzy -> lower m
            best = None
            for _ in range(self.n_bisection_steps):
                mid = 0.5 * (lo + hi)
                centers, u = self._fit(X_train, k, mid, random_state)
                c = self.crispness(u)
                if best is None or abs(c - self.target_crispness) < best[0]:
                    best = (abs(c - self.target_crispness), mid, centers)
                if c > self.target_crispness:
                    lo = mid
                else:
                    hi = mid
            return best[1], best[2]
        if self.m_fuzz_range is not None:
            return float(np.random.default_rng(random_state).uniform(*self.m_fuzz_range)), None
        return self.m_fuzz, None

    def get_membership_matrix(self, X_train, X_full, k, random_state):
        m, centers = self._choose_m(X_train, k, random_state)
        self.last_m_fuzz_ = m
        self.m_history_.append(m)
        if centers is None:
            centers, _ = self._fit(X_train, k, m, random_state)
        u_full, *_ = fuzz.cluster.cmeans_predict(X_full.T, centers, m=m, error=0.005, maxiter=1000)
        return u_full.T

    def get_metrics_strategy(self):
        return FuzzyMetrics(correlation=self.correlation)
