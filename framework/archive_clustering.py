# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

"""
Archive Clustering for ATLAS
==============================

K-medoids clustering of the semantic repertoire with automatic K selection
via Silhouette score, used to identify algorithm families for Layer 2 and Layer 3 search.
"""

from typing import List, Optional, Tuple
import numpy as np

from framework.core_models import CandidateAlgorithm
from framework.similarity_metrics import (
    calculate_similarity_to_pool_gpu,
    calculate_pairwise_similarity_matrix_gpu,
)

try:
    from sklearn_extra.cluster import KMedoids as SklearnKMedoids  # noqa: F401  (availability probe)
    SKLEARN_EXTRA_AVAILABLE = True
except ImportError:
    SKLEARN_EXTRA_AVAILABLE = False
    try:
        import kmedoids
        KMEDOIDS_AVAILABLE = True
    except ImportError:
        KMEDOIDS_AVAILABLE = False

class KMedoids:
    """
    Scikit-learn compatible wrapper for the kmedoids package.
    
    This adapter mimics the API of sklearn_extra.cluster.KMedoids to provide
    drop-in replacement functionality for Python 3.12+ environments where
    scikit-learn-extra is not available.
    
    IMPORTANT: Designed for PRECOMPUTED distance matrices.
    - Receives precomputed distance matrix (1 - similarity)
    - Passes it directly to kmedoids.fasterpam() without additional computation
    - 'build' initialization (PAM BUILD: deterministic greedy medoid selection) uses provided distances
    
    Parameters
    ----------
    n_clusters : int
        The number of clusters to form.
    metric : str, default='precomputed'
        Distance metric. Only 'precomputed' is supported (distance matrix input).
    init : str, default='build'
        Initialization method for medoid selection.
        Options: 'build' (PAM BUILD: deterministic greedy, default), 'random', 'first'
    n_init : int, default=10
        Number of times the k-medoids algorithm will be run with different
        centroid initializations. The final result will be the best output in terms
        of loss.
    max_iter : int, default=300
        Maximum number of iterations for a single run.
    random_state : int or None, default=None
        Random seed for reproducibility.
        
    Attributes
    ----------
    medoid_indices_ : ndarray of shape (n_clusters,)
        Indices of medoid points in the input data.
    labels_ : ndarray of shape (n_samples,)
        Cluster labels for each point.
    inertia_ : float
        Sum of distances of samples to their closest cluster center.
    """
    
    def __init__(
        self,
        n_clusters: int,
        metric: str = "precomputed",
        init: str = "build",
        n_init: int = 10,
        max_iter: int = 300,
        random_state: Optional[int] = None
    ):
        if metric != "precomputed":
            raise ValueError(
                "Only 'precomputed' metric is supported. "
                "Please provide a precomputed distance matrix."
            )
        
        self.n_clusters = n_clusters
        self.metric = metric
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state
        
        # Attributes set after fitting
        self.medoid_indices_ = None
        self.labels_ = None
        self.inertia_ = None
    
    def _map_init_method(self) -> str:
        """Map init names to kmedoids package names.
        
        'build' is the PAM BUILD initialization algorithm (Kaufman & Rousseeuw, 1990),
        a deterministic greedy procedure that successively selects medoids to maximize
        the reduction in total dissimilarity. Unlike the probabilistic D^2-weighted
        sampling of k-means++ (Arthur & Vassilvitskii, 2007), BUILD is fully
        deterministic given the distance matrix.
        """
        init_mapping = {
            "build": "build",          # PAM BUILD: deterministic greedy initialization (default)
            "random": "random",        # Random selection of initial medoids
            "first": "first",          # Use first k points as medoids
            "k-medoids++": "build",    # Deprecated alias for 'build' (kept for backward compatibility)
        }
        return init_mapping.get(self.init, "build")
    
    def fit(self, X: np.ndarray, y=None) -> 'KMedoids':
        """
        Fit K-Medoids clustering.
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_samples)
            Precomputed distance/dissimilarity matrix.
        y : Ignored
            Not used, present for API consistency.
            
        Returns
        -------
        self : KMedoids
            Fitted estimator.
        """
        import kmedoids
        
        if X.shape[0] != X.shape[1]:
            raise ValueError(
                f"Distance matrix must be square. Got shape {X.shape}"
            )
        
        if self.n_clusters > X.shape[0]:
            raise ValueError(
                f"n_clusters ({self.n_clusters}) cannot be larger than "
                f"n_samples ({X.shape[0]})"
            )
        
        # Map initialization method
        init_method = self._map_init_method()
        
        # Run k-medoids multiple times and keep best result
        best_result = None
        best_loss = float('inf')
        
        for run in range(self.n_init):
            # Set random state for this run
            if self.random_state is not None:
                current_seed = self.random_state + run
            else:
                current_seed = None
            
            # Run FasterPAM (most efficient algorithm in the package)
            result = kmedoids.fasterpam(
                diss=X,
                medoids=self.n_clusters,
                max_iter=self.max_iter,
                init=init_method,
                random_state=current_seed,
                n_cpu=1  # Single-threaded for consistency
            )
            
            # Keep track of best result
            if result.loss < best_loss:
                best_loss = result.loss
                best_result = result
        
        # Store results in sklearn-compatible format
        self.medoid_indices_ = np.array(best_result.medoids, dtype=int)
        self.labels_ = np.array(best_result.labels, dtype=int)
        self.inertia_ = float(best_result.loss)
        
        return self
    
    def fit_predict(self, X: np.ndarray, y=None) -> np.ndarray:
        """
        Fit K-Medoids clustering and return cluster labels.
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_samples)
            Precomputed distance/dissimilarity matrix.
        y : Ignored
            Not used, present for API consistency.
            
        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Cluster labels for each point.
        """
        self.fit(X, y)
        return self.labels_
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels for new samples.
        
        Note: For precomputed distances, this requires the distance matrix
        from new samples to the training samples.
        
        Parameters
        ----------
        X : ndarray of shape (n_new_samples, n_samples)
            Distance matrix from new samples to training samples.
            
        Returns
        -------
        labels : ndarray of shape (n_new_samples,)
            Cluster labels for new samples.
        """
        if self.medoid_indices_ is None:
            raise ValueError("Model has not been fitted yet.")
        
        # Assign each new sample to nearest medoid
        distances_to_medoids = X[:, self.medoid_indices_]
        labels = np.argmin(distances_to_medoids, axis=1)
        
        return labels


# ============================================================================
# CLUSTERING
# ============================================================================

def kmedoids_auto_clustering(
    archive: List[CandidateAlgorithm],
    embeddings: np.ndarray,
    elite_group_indices: List[int],
    min_k: int = 5,
    max_k: int = 15,
    min_cluster_size: int = 2,
    n_init: int = 10,
    max_iter: int = 300,
    device: str = "cpu"
) -> Tuple[List[CandidateAlgorithm], List[List[CandidateAlgorithm]]]:
    """Form clusters using k-medoids clustering with automatic K selection via Silhouette score.
    
    Searches over K in [min_k, max_k] and selects the K with highest Silhouette score.
    On ties, prefers smaller K (simpler clustering).
    
    Args:
        archive: All algorithms in archive
        embeddings: Concatenated embeddings (n_algorithms, dim)
        elite_group_indices: Indices to exclude from clustering
        min_k: Minimum number of clusters to try (default: 5)
        max_k: Maximum number of clusters to try (default: 15, capped by sqrt(pool_size))
        min_cluster_size: Minimum cluster size (smaller clusters get merged into the nearest large cluster)
        n_init: Number of different initializations to try per K
        max_iter: Maximum iterations per run
        device: Device for similarity computation
    
    Returns:
        representatives: List of cluster representatives
        all_members: List of lists, members per cluster
    """
    from sklearn.metrics import silhouette_score
    
    # Check kmedoids availability
    try:
        import kmedoids as _  # noqa: F401  (availability probe)
        KMedoidsClass = KMedoids
    except ImportError:
        raise ImportError(
            "kmedoids package is required. Install with: pip install kmedoids"
        )
    
    # Create pool excluding elite group members
    pool_indices = [i for i in range(len(archive)) if i not in elite_group_indices]
    pool_size = len(pool_indices)
    
    if pool_size < min_k:
        print(f"  [K-medoids Auto] Pool size ({pool_size}) < min_k ({min_k}). Clamping min_k to pool_size.")
        min_k = max(2, pool_size)
    
    # Compute dynamic max_k: min(max_k, sqrt(pool_size))
    dynamic_max_k = min(max_k, max(min_k + 1, int(np.sqrt(pool_size))))
    
    # Ensure we have a valid range
    if dynamic_max_k < min_k:
        dynamic_max_k = min_k
    
    print(f"  [K-medoids Auto] Searching K in [{min_k}, {dynamic_max_k}] (pool_size={pool_size})")
    
    # Get pool embeddings
    pool_embeddings = embeddings[pool_indices]
    
    # Compute pairwise distance matrix (1 - similarity)
    similarity_matrix = calculate_pairwise_similarity_matrix_gpu(
        pool_embeddings, device
    )
    distance_matrix = 1 - similarity_matrix
    # Clip to ensure non-negative distances (can have tiny negatives due to floating point)
    distance_matrix = np.clip(distance_matrix, 0, None)
    
    # Search for best K using Silhouette score
    best_k = min_k
    best_silhouette = -1
    best_labels = None
    best_kmedoids = None
    
    for k in range(min_k, dynamic_max_k + 1):
        try:
            km = KMedoidsClass(
                n_clusters=k,
                metric="precomputed",
                init="build",  # PAM BUILD initialization
                n_init=n_init,
                max_iter=max_iter,
                random_state=42
            )
            labels = km.fit_predict(distance_matrix)
            
            # Compute Silhouette score
            sil_score = silhouette_score(distance_matrix, labels, metric="precomputed")
            
            print(f"    K={k}: Silhouette={sil_score:.4f}, Inertia={km.inertia_:.4f}")
            
            # Update best (prefer smaller K on ties)
            if sil_score > best_silhouette:
                best_silhouette = sil_score
                best_k = k
                best_labels = labels
                best_kmedoids = km
                
        except Exception as e:
            print(f"    K={k}: Failed ({e})")
            continue
    
    print(f"  [K-medoids Auto] Selected K={best_k} (Silhouette={best_silhouette:.4f})")
    
    if best_labels is None:
        raise RuntimeError(
            f"K-medoids failed for all K in [{min_k}, {dynamic_max_k}]. "
            f"Check pool_size={pool_size} and distance matrix."
        )
    
    # Finalize clusters
    clusters = {}
    for i, label in enumerate(best_labels):
        if label not in clusters:
            clusters[label] = []
        clusters[label].append(pool_indices[i])
    
    # Handle small clusters by merging to nearest large cluster
    large_clusters = []
    small_cluster_indices = []
    
    for label, indices in clusters.items():
        if len(indices) >= min_cluster_size:
            large_clusters.append((label, indices))
        else:
            small_cluster_indices.extend(indices)
    
    # Merge small clusters into nearest large cluster
    if small_cluster_indices and large_clusters:
        for idx in small_cluster_indices:
            best_cluster = None
            best_sim = -1
            
            for label, cluster_indices in large_clusters:
                cluster_embs = embeddings[cluster_indices]
                
                similarities = calculate_similarity_to_pool_gpu(
                    embeddings[idx:idx+1],
                    cluster_embs,
                    device,
                )
                avg_sim = np.mean(similarities)
                
                if avg_sim > best_sim:
                    best_sim = avg_sim
                    best_cluster = label
            
            for i, (label, indices) in enumerate(large_clusters):
                if label == best_cluster:
                    large_clusters[i] = (label, indices + [idx])
                    break
    
    # Select representatives and create output
    representatives = []
    all_members = []
    
    for label, indices in large_clusters:
        cluster_candidates = [archive[i] for i in indices]
        
        # Always select best objective_value as representative
        cluster_candidates.sort(key=lambda x: x.objective_value)
        representative = cluster_candidates[0]
        
        representatives.append(representative)
        all_members.append(cluster_candidates)
    
    # Log results
    print(f"  [K-medoids Auto] Formed {len(representatives)} clusters (best K={best_k})")
    for i, (representative, members) in enumerate(zip(representatives, all_members)):
        print(f"    Cluster {i}: {len(members)} members, representative: '{representative.algorithm_name}' (objective_value: {representative.objective_value:.4f})")
    
    return representatives, all_members
