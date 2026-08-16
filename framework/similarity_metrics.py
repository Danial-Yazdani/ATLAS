# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

"""
Similarity Metrics for ATLAS
==============================

Computes embedding-based cosine similarity between algorithms.
Each algorithm has a single embedding (concatenation mode); similarity is plain
cosine. Supports CPU and GPU computation with automatic CUDA fallback.
"""
import numpy as np
import torch

# Module-level flag: once CUDA fails, all subsequent calls use CPU automatically
_cuda_failed = False


def _is_cuda_error(error: Exception) -> bool:
    """Check if an exception is CUDA-related."""
    error_str = str(error).lower()
    error_type = type(error).__name__.lower()
    cuda_keywords = ["cuda", "gpu", "accelerator", "nccl", "cublas", "cudnn", "device-side assert"]
    return any(kw in error_str or kw in error_type for kw in cuda_keywords)


# ============================================================================
# COSINE SIMILARITY (single-embedding)
# ============================================================================

def calculate_similarity_to_pool_gpu(
    seed_embedding: np.ndarray,
    pool_embeddings: np.ndarray,
    device: str = "cuda",
) -> np.ndarray:
    """Cosine similarity between a seed embedding and a pool of embeddings.

    Falls back to CPU automatically if a CUDA error occurs.

    Args:
        seed_embedding: (1, dim) or (dim,) seed embedding.
        pool_embeddings: (n_pool, dim) pool of embeddings.
        device: Torch device string ("cuda", "cpu", or torch device).

    Returns:
        Similarities array of shape (n_pool,) as numpy.
    """
    global _cuda_failed
    if _cuda_failed:
        device = "cpu"

    try:
        return _calculate_similarity_to_pool_impl(seed_embedding, pool_embeddings, device)
    except Exception as e:
        if _is_cuda_error(e) and str(device) != "cpu":
            print(f"WARNING: CUDA error in similarity computation — falling back to CPU: {e}")
            _cuda_failed = True
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            return _calculate_similarity_to_pool_impl(seed_embedding, pool_embeddings, "cpu")
        raise


def _calculate_similarity_to_pool_impl(
    seed_embedding: np.ndarray,
    pool_embeddings: np.ndarray,
    device: str,
) -> np.ndarray:
    seed = np.asarray(seed_embedding)
    if seed.ndim == 1:
        seed = seed.reshape(1, -1)

    seed_t = torch.from_numpy(seed).to(device=device, dtype=torch.float32)
    pool_t = torch.from_numpy(pool_embeddings).to(device=device, dtype=torch.float32)

    with torch.no_grad():
        seed_n = torch.nn.functional.normalize(seed_t, p=2, dim=1)
        pool_n = torch.nn.functional.normalize(pool_t, p=2, dim=1)
        sim = (seed_n @ pool_n.T).squeeze(0)

    return sim.cpu().numpy()


def calculate_pairwise_similarity_matrix_gpu(
    embeddings: np.ndarray,
    device: str = "cuda",
) -> np.ndarray:
    """Pairwise cosine similarity matrix for a set of embeddings.

    Falls back to CPU automatically if a CUDA error occurs.

    Args:
        embeddings: (n, dim) embedding matrix.
        device: Torch device string ("cuda", "cpu", or torch device).

    Returns:
        Similarity matrix of shape (n, n) as numpy.
    """
    global _cuda_failed
    if _cuda_failed:
        device = "cpu"

    try:
        return _calculate_pairwise_similarity_impl(embeddings, device)
    except Exception as e:
        if _is_cuda_error(e) and str(device) != "cpu":
            print(f"WARNING: CUDA error in pairwise similarity computation — falling back to CPU: {e}")
            _cuda_failed = True
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            return _calculate_pairwise_similarity_impl(embeddings, "cpu")
        raise


def _calculate_pairwise_similarity_impl(embeddings: np.ndarray, device: str) -> np.ndarray:
    emb_t = torch.from_numpy(embeddings).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        emb_n = torch.nn.functional.normalize(emb_t, p=2, dim=1)
        sim = emb_n @ emb_n.T
    return sim.cpu().numpy()
