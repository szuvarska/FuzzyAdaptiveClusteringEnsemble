"""
Adaptive Clustering Ensemble (ACE) with pluggable crisp (K-Means) or fuzzy (FCM) base members.

Pipeline Overview:
  1. Stage 1 (stage1_transformation):
     Fits m_partitions base clusterers on random subsamples (half on 70% of samples,
     half on 70% of features) and stacks their membership columns into one matrix.
  2. Stage 2 (stage2_consensus_merging):
     Computes pairwise correlation between clusters from different base partitions and
     greedily merges the most similar pairs until k_clusters consensus clusters remain.
  3. Stage 3 (stage3_hard_clustering):
     Normalizes each sample's consensus memberships so each row sums to 1.0. Samples whose
     strongest cluster affinity exceeds alpha_2 are assigned directly; remaining uncertain
     boundary samples are assigned sequentially to whichever cluster's membership variance
     changes the least.
"""
from dataclasses import dataclass
import numpy as np

from src.models import BaseMemberClusterer


def normalized_similarity(theta: np.ndarray) -> np.ndarray:
    """S_x: every row of theta divided by its sum (rows of zeros stay zero)."""
    row_sum = np.sum(theta, axis=1, keepdims=True)
    return theta / np.where(row_sum == 0, 1.0, row_sum)


@dataclass
class _MergeState:
    """Mutable slot buffer for incremental Stage 2 cluster merging."""
    cluster_vectors: np.ndarray  # Shape (max_slots, n_samples); row-major for fast slicing
    cluster_sizes: np.ndarray  # Total membership mass (cardinality) per slot
    is_active: np.ndarray  # True while a cluster slot has not yet been merged
    candidate_scores: np.ndarray  # Upper-triangular valid pairwise correlations; -inf if disallowed
    best_partner_idx: np.ndarray  # Cached slot index of each cluster's best merge partner
    best_partner_score: np.ndarray  # Cached correlation score with `best_partner_idx`
    next_free_slot: int  # Next unused slot index where a merged cluster will be written
    n_active_clusters: int  # Count of currently active (unmerged) clusters
    use_bitmask: bool  # True when n_partitions <= 64 so origin tracking fits in uint64
    source_partition_bits: np.ndarray | None = None  # Bitmask of base partitions inside each slot
    source_partition_flags: np.ndarray | None = None  # Boolean fallback when n_partitions > 64


class AdaptiveClusteringEnsemble:
    """Three-stage ACE: (1) build the ensemble, (2) merge candidate clusters, (3) extract crisp labels."""

    def __init__(self, base_member: BaseMemberClusterer, m_partitions: int, k_clusters: int,
                 variable_k: bool = False, sampling_ratio: float = 0.7, alpha_1: float = 0.8,
                 alpha_1_min: float = 0.6, alpha_2: float = 0.7, delta_alpha: float = 0.1, random_state: int = 42):
        self.base_member = base_member  # Base clusterer wrapper
        self.metrics = base_member.get_metrics_strategy()  # Cardinality & set-correlation formulas
        self.m_partitions = m_partitions  # Number of base clustering runs in the ensemble
        self.k_clusters = k_clusters  # Desired final number of consensus clusters
        self.variable_k = variable_k  # If True, each base run draws k randomly from [k - 2, k + 2]
        self.sampling_ratio = sampling_ratio  # Fraction of instances or features sampled per base run
        self.alpha_1_initial = alpha_1  # Initial correlation threshold required to merge clusters
        self.alpha_1_min = alpha_1_min  # Lowest correlation allowed when relaxing merging to reach k
        self.alpha_2 = alpha_2  # Minimum normalized affinity for a sample to be "certain"
        self.delta_alpha = delta_alpha  # Increment added to merge threshold if < k clusters form
        self.random_state = random_state

        # Diagnostic & state attributes populated during fit_predict / stage calls
        self.partition_ids_ = None  # 1D array mapping each initial Theta_1 column to its base partition index
        self.final_alpha_1_ = None  # Upper merge threshold after any upward delta_alpha adjustments
        self.n_uncertain_ = None  # Count of boundary samples with max(S_x) <= alpha_2 routed to variance assignment
        self.uncertain_ratio_ = None  # Fraction of all samples routed to Stage 3 variance assignment

    def _cluster_certainty(self, theta: np.ndarray, s_x: np.ndarray) -> np.ndarray:
        """
        Computes average normalized affinity rho_g for each cluster g.
        """
        rho = np.zeros(theta.shape[1])
        for cluster_idx in range(theta.shape[1]):
            cluster_mass = self.metrics.cardinality(theta[:, cluster_idx])
            if cluster_mass > 0:
                rho[cluster_idx] = np.sum(s_x[:, cluster_idx]) / cluster_mass
        return rho

    # ------------------------------------------------------------------ Stage 1
    def stage1_transformation(self, X: np.ndarray) -> np.ndarray:
        """Fits m base partitions and stacks their membership matrices into Theta_1 (n x sum of k)."""
        rng = np.random.default_rng(self.random_state)
        n_instances, n_features = X.shape
        n_instance_samples = max(1, int(n_instances * self.sampling_ratio))
        n_feature_samples = max(1, int(n_features * self.sampling_ratio))
        half_m = self.m_partitions // 2  # first half samples instances, second half samples features

        matrices, partition_ids = [], []
        for i in range(self.m_partitions):
            seed = int(rng.integers(0, 10000))
            if self.variable_k:
                k = int(rng.integers(max(2, self.k_clusters - 2), self.k_clusters + 3))
            else:
                k = self.k_clusters

            if i < half_m:
                rows = rng.choice(n_instances, n_instance_samples, replace=False)
                X_train, X_full = X[rows, :], X
            else:
                cols = rng.choice(n_features, n_feature_samples, replace=False)
                X_train = X_full = X[:, cols]

            membership = self.base_member.get_membership_matrix(X_train, X_full, k, seed)
            matrices.append(membership)
            partition_ids.extend([i] * membership.shape[1])

        # Partitions may contribute different numbers of columns (variable k, empty K-Means clusters)
        self.partition_ids_ = np.asarray(partition_ids)
        return np.column_stack(matrices)

    # ------------------------------------------------------------------ Stage 2
    def _pair_scores(self, theta: np.ndarray, n: int) -> np.ndarray:
        """Set correlations between all columns of theta (only the upper triangle i < j is used)."""
        return self.metrics.set_correlation_matrix(theta, theta, n)

    def _init_merge_state(self, theta: np.ndarray, partition_ids, scores: np.ndarray, alpha: float) -> _MergeState:
        """Initializes contiguous slot buffers and initial valid candidate scores >= `alpha`."""
        n_samples, n_initial = theta.shape
        max_slots = 2 * n_initial - 1
        cluster_vectors = np.zeros((max_slots, n_samples), dtype=theta.dtype)
        cluster_vectors[:n_initial] = theta.T
        cluster_sizes = np.zeros(max_slots)
        cluster_sizes[:n_initial] = self.metrics.cardinalities(theta)

        _, partition_indices = np.unique(partition_ids, return_inverse=True)
        n_partitions = int(partition_indices.max()) + 1 if n_initial > 0 else 0
        use_bitmask = n_partitions <= 64
        if use_bitmask:
            # bitmask of base partitions contributing to each cluster slot; 1 bit per partition
            # example: in case of 3 partitions, a cluster from partition 0 and 2 would have bitmask 101
            source_partition_bits = np.zeros(max_slots, dtype=np.uint64)
            source_partition_bits[:n_initial] = np.uint64(1) << partition_indices.astype(np.uint64)
            source_partition_flags = None
        else:
            source_partition_bits = None
            source_partition_flags = np.zeros((max_slots, n_partitions), dtype=bool)
            source_partition_flags[np.arange(n_initial), partition_indices] = True

        is_active = np.zeros(max_slots, dtype=bool) # true while a cluster slot has not yet been merged
        is_active[:n_initial] = True

        from_different_partitions = partition_indices[:, None] != partition_indices[None, :] # compare every pair of initial clusters
        is_valid_pair = from_different_partitions & (scores >= alpha) & (scores > -1)
        candidate_scores = np.full((max_slots, max_slots), -np.inf)
        candidate_scores[:n_initial, :n_initial] = np.where(np.triu(is_valid_pair, k=1), scores, -np.inf)
        best_partner_idx = np.argmax(candidate_scores, axis=1)
        best_partner_score = candidate_scores[np.arange(max_slots), best_partner_idx]

        return _MergeState(
            cluster_vectors=cluster_vectors,
            cluster_sizes=cluster_sizes,
            is_active=is_active,
            candidate_scores=candidate_scores,
            best_partner_idx=best_partner_idx,
            best_partner_score=best_partner_score,
            next_free_slot=n_initial,
            n_active_clusters=n_initial,
            use_bitmask=use_bitmask,
            source_partition_bits=source_partition_bits,
            source_partition_flags=source_partition_flags,
        )

    def _step_merges(self, state: _MergeState, alpha: float, n: int, min_clusters: int = 1) -> None:
        """
        Greedily merges the highest-correlation valid pair (score >= `alpha`) from disjoint
        base partitions until no valid pair remains or `min_clusters` active clusters are left.
        """
        max_slots = state.cluster_vectors.shape[0]
        vectors = state.cluster_vectors
        sizes = state.cluster_sizes
        is_active = state.is_active
        scores = state.candidate_scores
        best_partner = state.best_partner_idx
        best_score = state.best_partner_score

        for merged_slot in range(state.next_free_slot, max_slots):
            if state.n_active_clusters <= min_clusters:
                state.next_free_slot = merged_slot
                return
            left_idx = int(np.argmax(best_score[:merged_slot]))
            if best_score[left_idx] == -np.inf:
                state.next_free_slot = merged_slot
                return
            right_idx = int(best_partner[left_idx])

            merged_vector = vectors[left_idx] + vectors[right_idx]
            is_active[left_idx] = False
            is_active[right_idx] = False
            scores[left_idx, :merged_slot] = -np.inf
            scores[right_idx, :merged_slot] = -np.inf
            scores[:merged_slot, left_idx] = -np.inf
            scores[:merged_slot, right_idx] = -np.inf
            best_score[left_idx] = -np.inf
            best_score[right_idx] = -np.inf

            # Rescan best partner only for active rows whose previous best partner just got merged
            affected_rows = np.where(
                is_active[:merged_slot]
                & ((best_partner[:merged_slot] == left_idx) | (best_partner[:merged_slot] == right_idx))
            )[0]
            if affected_rows.size:
                row_slice = scores[affected_rows, :merged_slot]
                new_best_cols = np.argmax(row_slice, axis=1)
                best_partner[affected_rows] = new_best_cols
                best_score[affected_rows] = row_slice[np.arange(affected_rows.size), new_best_cols]

            vectors[merged_slot] = merged_vector
            sizes[merged_slot] = self.metrics.cardinality(merged_vector)
            is_active[merged_slot] = True

            # Only score against active clusters sharing zero source base partitions
            if state.use_bitmask:
                merged_bits = state.source_partition_bits[left_idx] | state.source_partition_bits[right_idx]
                state.source_partition_bits[merged_slot] = merged_bits
                disjoint_rows = np.where(
                    is_active[:merged_slot] & ((state.source_partition_bits[:merged_slot] & merged_bits) == 0)
                )[0]
            else:
                merged_flags = state.source_partition_flags[left_idx] | state.source_partition_flags[right_idx]
                state.source_partition_flags[merged_slot] = merged_flags
                disjoint_rows = np.where(
                    is_active[:merged_slot] & ~np.any(state.source_partition_flags[:merged_slot] & merged_flags, axis=1)
                )[0]

            if disjoint_rows.size:
                new_pair_scores = self.metrics.set_correlation_matrix(
                    vectors[disjoint_rows].T, merged_vector[:, None], n, sizes[disjoint_rows], sizes[[merged_slot]]
                )[:, 0]
                passes_threshold = (new_pair_scores >= alpha) & (new_pair_scores > -1)
                mergeable_rows = disjoint_rows[passes_threshold]
                if mergeable_rows.size:
                    mergeable_scores = new_pair_scores[passes_threshold]
                    scores[mergeable_rows, merged_slot] = mergeable_scores
                    improved = mergeable_scores > best_score[mergeable_rows]
                    rows_to_update = mergeable_rows[improved]
                    best_score[rows_to_update] = mergeable_scores[improved]
                    best_partner[rows_to_update] = merged_slot

            state.n_active_clusters -= 1
        state.next_free_slot = max_slots

    def _relax_threshold(self, state: _MergeState, alpha_low: float, n: int) -> None:
        """Unlocks remaining active pairs with correlation in [alpha_low, alpha_prev) to continue merging."""
        active_indices = np.where(state.is_active[:state.next_free_slot])[0]
        if active_indices.size <= 1:
            return
        active_vectors = state.cluster_vectors[active_indices].T
        active_sizes = state.cluster_sizes[active_indices]
        active_scores = self.metrics.set_correlation_matrix(
            active_vectors, active_vectors, n, active_sizes, active_sizes
        )
        if state.use_bitmask:
            from_different_partitions = (
                state.source_partition_bits[active_indices, None] & state.source_partition_bits[None, active_indices]
            ) == 0
        else:
            from_different_partitions = ~np.any(
                state.source_partition_flags[active_indices, None] & state.source_partition_flags[None, active_indices],
                axis=2,
            )

        is_valid_pair = np.triu(
            from_different_partitions & (active_scores >= alpha_low) & (active_scores > -1),
            k=1,
        )
        state.candidate_scores[np.ix_(active_indices, active_indices)] = np.where(is_valid_pair, active_scores, -np.inf)
        active_row_slice = state.candidate_scores[active_indices, :state.next_free_slot]
        new_best_cols = np.argmax(active_row_slice, axis=1)
        state.best_partner_idx[active_indices] = new_best_cols
        state.best_partner_score[active_indices] = active_row_slice[np.arange(active_indices.size), new_best_cols]

    def _merge_until_stable(self, theta: np.ndarray, partition_ids, scores: np.ndarray, alpha: float,
                            n: int, min_clusters: int = 1) -> np.ndarray:
        """Merges pairs with correlation >= `alpha` until stable or `min_clusters` remain."""
        state = self._init_merge_state(theta, partition_ids, scores, alpha)
        self._step_merges(state, alpha, n, min_clusters=min_clusters)
        return state.cluster_vectors[state.is_active].T

    def stage2_consensus_merging(self, theta_1_initial: np.ndarray, n_instances: int, partition_ids=None):
        """Merges candidate clusters until k remain. Returns (Theta_1 kept, Theta_2 eliminated)."""
        if partition_ids is None:
            partition_ids = self.partition_ids_
        if partition_ids is None or len(partition_ids) != theta_1_initial.shape[1]:
            raise ValueError(
                "partition_ids must give the source partition of every Theta_1 column; "
                "run stage1_transformation first or pass them explicitly."
            )

        # computing all pairwise scores between clusters
        scores = self._pair_scores(theta_1_initial, n_instances)
        alpha = self.alpha_1_initial
        while True:
            state = self._init_merge_state(theta_1_initial, partition_ids, scores, alpha)
            self._step_merges(state, alpha, n_instances)
            if state.n_active_clusters >= self.k_clusters:
                break
            # too few clusters left -> restarting stage 2 after increasing alpha
            alpha += self.delta_alpha
            if alpha > 1.0:
                raise ValueError("Cannot resolve clusters: Merging threshold exceeded 1.0 limit.")

        # If too many clusters remain, relax threshold down to `alpha_1_min` and continue merging up to k
        if state.n_active_clusters > self.k_clusters and self.alpha_1_min < alpha:
            self._relax_threshold(state, self.alpha_1_min, n_instances)
            self._step_merges(state, self.alpha_1_min, n_instances, min_clusters=self.k_clusters)

        theta_1 = state.cluster_vectors[state.is_active].T  # Surviving consensus cluster matrix (n x n_active)
        n_active = theta_1.shape[1]
        self.final_alpha_1_ = alpha

        if n_active == self.k_clusters:
            return theta_1, np.empty((n_instances, 0))  # Second element is empty theta_2 (no eliminated clusters)

        # Still > k clusters after reaching alpha_1_min: keep top k by cluster certainty rho_g
        certainty = self._cluster_certainty(theta_1, normalized_similarity(theta_1))
        keep = np.argsort(certainty)[-self.k_clusters:][::-1]
        eliminated = [idx for idx in range(n_active) if idx not in keep]
        return theta_1[:, keep], theta_1[:, eliminated]

    # ------------------------------------------------------------------ Stage 3
    def stage3_hard_clustering(self, theta_1: np.ndarray, theta_2: np.ndarray) -> np.ndarray:
        """
        Certain objects (max S_x > alpha_2) go to their best cluster; each uncertain object then goes to
        the cluster whose variance changes least.
        """
        n_instances, k = theta_1.shape
        s_x = normalized_similarity(theta_1)  # Normalized similarity matrix S_x

        # Fallback for crisp samples whose base clusters were all eliminated in Stage 2 (all-zero row in theta_1)
        zero_rows = np.where(np.sum(theta_1, axis=1) == 0)[0]
        if zero_rows.size > 0 and theta_2.shape[1] > 0:
            co_occ = theta_2[zero_rows] @ theta_2.T
            sim_from_t2 = co_occ @ (theta_1 > 0).astype(float)
            row_sums = np.sum(sim_from_t2, axis=1, keepdims=True)
            s_x[zero_rows] = sim_from_t2 / np.where(row_sums == 0, 1.0, row_sums)

        certain = np.max(s_x, axis=1) > self.alpha_2
        self.n_uncertain_ = int(np.sum(~certain))
        self.uncertain_ratio_ = float(np.mean(~certain)) if n_instances > 0 else 0.0

        labels = np.full(n_instances, -1, dtype=int)
        labels[certain] = np.argmax(s_x[certain], axis=1)

        # Compute cluster baseline mean rho_g on the same [0, 1] scale as s_x
        rho = np.zeros(k)
        cluster_counts = np.zeros(k, dtype=int)
        sum_squared_deviations = np.zeros(k)
        cluster_variance = np.zeros(k)

        for cluster_idx in range(k):
            certain_members = np.where(certain & (labels == cluster_idx))[0]
            cluster_counts[cluster_idx] = len(certain_members)
            if cluster_counts[cluster_idx] > 0:
                rho[cluster_idx] = float(np.mean(s_x[certain_members, cluster_idx]))
                deviations = s_x[certain_members, cluster_idx] - rho[cluster_idx]
                sum_squared_deviations[cluster_idx] = float(np.sum(deviations ** 2))
                cluster_variance[cluster_idx] = sum_squared_deviations[cluster_idx] / cluster_counts[cluster_idx]
            else:
                positive_rows = s_x[:, cluster_idx] > 0
                rho[cluster_idx] = float(np.mean(s_x[positive_rows, cluster_idx])) if np.any(positive_rows) else 0.0

        # Process uncertain boundary samples from highest peak affinity to lowest
        uncertain_indices = np.where(~certain)[0]
        if uncertain_indices.size > 0:
            uncertain_indices = uncertain_indices[np.argsort(-np.max(s_x[uncertain_indices], axis=1))]

        uniform_baseline = 1.0 / k if k > 0 else 0.0

        # Assign each uncertain boundary sample to the cluster whose variance changes least
        for sample_idx in uncertain_indices:
            affinities = s_x[sample_idx]
            peak_affinity = float(np.max(affinities))

            # Only clusters competitive with this sample's own best cluster are valid contenders
            if peak_affinity > 0:
                valid = affinities >= self.alpha_2 * peak_affinity
            else:
                valid = np.ones(k, dtype=bool)

            # Seed any still-empty valid cluster with its strongest candidate before variance tie-breaking
            empty_valid = valid & (cluster_counts == 0)
            if np.any(empty_valid):
                empty_candidates = np.where(empty_valid)[0]
                best_cluster = int(empty_candidates[np.argmax(affinities[empty_candidates])])
            else:
                candidate_sum_sq = sum_squared_deviations + (affinities - rho) ** 2
                candidate_variance = candidate_sum_sq / (cluster_counts + 1)
                variance_delta = np.where(valid, np.abs(candidate_variance - cluster_variance), np.inf)
                best_cluster = int(np.argmin(variance_delta))

            labels[sample_idx] = best_cluster
            cluster_counts[best_cluster] += 1
            sum_squared_deviations[best_cluster] += (affinities[best_cluster] - rho[best_cluster]) ** 2
            cluster_variance[best_cluster] = sum_squared_deviations[best_cluster] / cluster_counts[best_cluster]

        return labels

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        theta = self.stage1_transformation(X)
        theta_1, theta_2 = self.stage2_consensus_merging(theta, X.shape[0])
        return self.stage3_hard_clustering(theta_1, theta_2)
