# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

"""
Semantic Repertoire for ATLAS
==============================

Coverage-preserving archive that retains distinct algorithm families throughout search.
Uses similarity-based deduplication and objective_value-aware pruning to prevent premature
convergence while bounding memory footprint.
"""
# ============================================================================
# ARCHIVE CLASS
# ============================================================================

import json
import hashlib
from typing import List, Optional, Tuple
import numpy as np

from framework.core_models import CandidateAlgorithm
from framework.similarity_metrics import calculate_pairwise_similarity_matrix_gpu

class Archive:
    """Coverage-preserving semantic repertoire with similarity-based deduplication and objective_value-aware pruning."""
    
    def __init__(self, max_size: int):
        self.algorithms: List[CandidateAlgorithm] = []
        self.max_size = max_size
        
    def __len__(self):
        return len(self.algorithms)
    
    def __iter__(self):
        return iter(self.algorithms)
    
    def add(self, candidate: CandidateAlgorithm) -> bool:
        """Append a new algorithm to the archive.
        
        Returns:
            True if added, False if skipped
        """
        if candidate.objective_value is None or candidate.objective_value == float('inf'):
            return False
        # Ensure the candidate has a stable ID
        try:
            candidate.get_id()
        except Exception:
            pass
        self.algorithms.append(candidate)
        return True
    
    def remove_duplicates(
        self,
        embeddings: np.ndarray,
        similarity_threshold_strict: float,
        similarity_threshold_moderate: float,
        obj_val_threshold: float,
        device: str = "cpu"
    ) -> Tuple[int, List[int]]:
        """Remove near-duplicate algorithms from archive using two-tier logic
        
        Two-tier deduplication:
        - Tier 1 (Strict): Remove if similarity >= strict threshold (objective_value ignored)
        - Tier 2 (Moderate): Remove if similarity >= moderate threshold AND obj_val_diff <= objective_value threshold
        
        When duplicates are found, keeps the one with better objective value;
        exact ties use canonical source hash and persisted identity.
        
        Args:
            embeddings: (n_algorithms, dim) concatenated embeddings
            similarity_threshold_strict: Tier 1 - always remove if similarity >= this (0.0-1.0)
            similarity_threshold_moderate: Tier 2 - require objective_value check if similarity >= this (0.0-1.0)
            obj_val_threshold: Tier 2 - maximum absolute objective_value difference for duplicates
            device: Device for GPU acceleration ("cuda", "cpu", or torch device)
        
        Returns:
            (n_removed, removed_indices): Number of algorithms removed and their original indices
        """
        n = len(self.algorithms)
        if n <= 1:
            return 0, []
        
        # Log header
        print(f"\n[Archive Deduplication] Two-tier near-duplicate removal...")
        print(f"  Tier 1 (Strict): similarity >= {similarity_threshold_strict:.4f} -> remove (objective_value ignored)")
        print(f"  Tier 2 (Moderate): similarity >= {similarity_threshold_moderate:.4f} AND obj_val_diff <= {obj_val_threshold:.4f} -> remove")
        print(f"  Archive size: {n} algorithms")
        
        # Compute pairwise cosine similarity matrix (GPU-accelerated)
        similarity_matrix = calculate_pairwise_similarity_matrix_gpu(embeddings, device)
        
        # Helper to get objective_value value
        def _obj_value(idx: int) -> float:
            ind = self.algorithms[idx]
            if ind.objective_value is None or ind.objective_value == float('inf'):
                return float('inf')
            return ind.objective_value
        
        # Find duplicate pairs (upper triangle, excluding diagonal)
        removed_set = set()
        step = 1
        
        for i in range(n):
            if i in removed_set:
                continue
            
            for j in range(i + 1, n):
                if j in removed_set:
                    continue
                
                # Get similarity
                sim_ij = similarity_matrix[i, j]
                
                # Skip if below moderate threshold
                if sim_ij < similarity_threshold_moderate:
                    continue
                
                # Get objective_value values
                fi = _obj_value(i)
                fj = _obj_value(j)
                
                # Skip if either has inf objective_value (should not happen in archive, but be safe)
                if fi == float('inf') or fj == float('inf'):
                    continue
                
                # Determine if this is a duplicate based on two-tier logic
                is_duplicate = False
                tier = None
                obj_val_diff = None
                
                if sim_ij >= similarity_threshold_strict:
                    # Tier 1: Always remove (too similar, objective_value doesn't matter)
                    is_duplicate = True
                    tier = 1
                elif sim_ij >= similarity_threshold_moderate:
                    # Tier 2: Check absolute objective_value difference
                    obj_val_diff = abs(fi - fj)
                    
                    if obj_val_diff <= obj_val_threshold:
                        is_duplicate = True
                        tier = 2
                
                if not is_duplicate:
                    continue
                
                # Found a duplicate - decide which to remove
                a = self.algorithms[i]
                b = self.algorithms[j]
                
                # Remove the one with worse objective value. Exact fitness ties
                # are resolved by canonical source hash, then persisted ID, so
                # archive contents do not depend on a random coin flip.
                if fi < fj:
                    inferior_idx, superior_idx = j, i
                elif fi > fj:
                    inferior_idx, superior_idx = i, j
                else:
                    key_a = (
                        hashlib.sha256(a.python_code.encode("utf-8")).hexdigest(),
                        a.get_id(),
                    )
                    key_b = (
                        hashlib.sha256(b.python_code.encode("utf-8")).hexdigest(),
                        b.get_id(),
                    )
                    superior_idx, inferior_idx = (
                        (i, j) if key_a <= key_b else (j, i)
                    )
                
                kept = self.algorithms[superior_idx]
                removed = self.algorithms[inferior_idx]
                fi_kept = _obj_value(superior_idx)
                fi_removed = _obj_value(inferior_idx)
                
                # Detailed logging showing the comparison
                print(f"\n[Archive Deduplication] Step {step}: Tier {tier} duplicate detected ->")
                print(f"  '{a.algorithm_name}' (objective_value: {fi:.4f}) vs")
                print(f"  '{b.algorithm_name}' (objective_value: {fj:.4f})")
                print(f"  Similarity: {sim_ij:.4f}", end="")
                if tier == 1:
                    print(f" (>= strict threshold {similarity_threshold_strict:.4f})")
                else:
                    print(f" (>= moderate threshold {similarity_threshold_moderate:.4f})")
                    print(f"  Objective Value diff: {obj_val_diff:.6f} (<= threshold {obj_val_threshold:.6f})")
                print(f"  -> Discard '{removed.algorithm_name}' (objective_value: {fi_removed:.4f}), Keep '{kept.algorithm_name}' (objective_value: {fi_kept:.4f})")
                
                removed_set.add(inferior_idx)
                step += 1
        
        # Get removed indices before applying removals (for embedding cleanup)
        removed_indices = sorted(removed_set)
        
        # Apply removals in descending order to avoid reindexing issues
        for idx in sorted(removed_set, reverse=True):
            self.algorithms.pop(idx)
        
        n_removed = len(removed_set)
        
        # Summary
        print(f"\n[Archive Deduplication] Summary:")
        if n_removed > 0:
            print(f"  Duplicates removed: {n_removed}")
            print(f"  Archive size after: {len(self.algorithms)}")
        else:
            print(f"  No duplicates found")
        
        return n_removed, removed_indices
    
    def prune_by_similarity(
        self,
        embeddings: np.ndarray,
        elite_group_indices: Optional[List[int]] = None,
        device: str = "cpu"
    ):
        """Prune archive by iteratively removing most similar inferior algorithms
        with elite group protection, using cosine similarity on concatenated embeddings.

        Args:
            embeddings: (n_algorithms, dim) concatenated embeddings
            elite_group_indices: optional list of indices (w.r.t. current archive ordering)
                that are elite group members (best + k-NN) and should not be removed when inferior
            device: Device to use for similarity computation ("cuda", "cpu", or torch device)
        """
        n_current = len(self.algorithms)
        if n_current <= self.max_size:
            return

        print(f"\n[Archive Pruning] Size {n_current} > {self.max_size}, pruning...")

        # Use GPU-accelerated pairwise cosine similarity
        similarities = calculate_pairwise_similarity_matrix_gpu(embeddings, device=device)

        # Build all unique pairs (i<j) sorted by similarity desc
        n = similarities.shape[0]
        pairs: List[Tuple[int, int, float]] = []
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append((i, j, float(similarities[i, j])))
        pairs.sort(key=lambda x: x[2], reverse=True)

        # Determine how many to remove
        target_remove = n_current - self.max_size
        removed_set: set = set()
        elite_group_set = set(elite_group_indices or [])

        def _obj_value(idx: int) -> float:
            f = self.algorithms[idx].objective_value
            return float('inf') if (f is None or f == float('inf')) else float(f)

        step = 1
        for i, j, sij in pairs:
            if len(removed_set) >= target_remove:
                break
            # Skip if either already removed via previous decision
            if i in removed_set or j in removed_set:
                continue

            a = self.algorithms[i]
            b = self.algorithms[j]

            # Decide inferior (higher objective_value is worse; inf is worst)
            fa = _obj_value(i)
            fb = _obj_value(j)
            if fa > fb:
                inferior_idx, superior_idx = i, j
            else:
                inferior_idx, superior_idx = j, i

            # Elite group protection: never remove inferior if it is an elite group member
            if inferior_idx in elite_group_set:
                try:
                    fit_a = f"{a.objective_value:.4f}" if (a.objective_value is not None and a.objective_value != float('inf')) else "inf"
                    fit_b = f"{b.objective_value:.4f}" if (b.objective_value is not None and b.objective_value != float('inf')) else "inf"
                    print(
                        f"[Archive Pruning] Step {step}: pair -> "
                        f"'{a.algorithm_name}' (objective_value: {fit_a}) vs "
                        f"'{b.algorithm_name}' (objective_value: {fit_b}), sim={sij:.4f} -> SKIP (inferior is elite group member)"
                    )
                except Exception:
                    print(
                        f"[Archive Pruning] Step {step}: pair -> {a.algorithm_name} vs {b.algorithm_name}, sim={sij:.4f} -> SKIP (inferior is elite group member)"
                    )
                step += 1
                continue

            kept = self.algorithms[superior_idx]
            removed = self.algorithms[inferior_idx]
            # Log removal decision
            try:
                fit_a = f"{a.objective_value:.4f}" if (a.objective_value is not None and a.objective_value != float('inf')) else "inf"
                fit_b = f"{b.objective_value:.4f}" if (b.objective_value is not None and b.objective_value != float('inf')) else "inf"
                print(
                    f"[Archive Pruning] Step {step}: closest pair -> "
                    f"'{a.algorithm_name}' (objective_value: {fit_a}) vs "
                    f"'{b.algorithm_name}' (objective_value: {fit_b}), "
                    f"sim={sij:.4f} -> discard '{removed.algorithm_name}' (kept '{kept.algorithm_name}')"
                )
            except Exception:
                print(
                    f"[Archive Pruning] Step {step}: closest pair -> {a.algorithm_name} vs {b.algorithm_name}, "
                    f"sim={sij:.4f} -> discard {removed.algorithm_name}"
                )

            removed_set.add(inferior_idx)
            step += 1

        # Fallback: if still need to remove, drop worst non-elite-group members by objective_value
        if len(removed_set) < target_remove:
            needed = target_remove - len(removed_set)
            # Candidates are indices not already removed and not elite group members
            candidates = [idx for idx in range(n) if idx not in removed_set and idx not in elite_group_set]
            # Sort by objective_value descending (worse first)
            candidates.sort(key=lambda idx: _obj_value(idx), reverse=True)
            for k in range(min(needed, len(candidates))):
                idx = candidates[k]
                ind = self.algorithms[idx]
                try:
                    fstr = f"{ind.objective_value:.4f}" if (ind.objective_value is not None and ind.objective_value != float('inf')) else "inf"
                    print(f"[Archive Pruning] Fallback: removing '{ind.algorithm_name}' (objective_value: {fstr}) to reach max size")
                except Exception:
                    print(f"[Archive Pruning] Fallback: removing index {idx} to reach max size")
                removed_set.add(idx)

        # Apply removals in descending index order to avoid reindexing issues
        if removed_set:
            for idx in sorted(removed_set, reverse=True):
                self.algorithms.pop(idx)

        print(f"[Archive Pruning] Removed {len(removed_set)} algorithms (most similar pairs, elite-group-protected)")
        print(f"[Archive Pruning] New size: {len(self.algorithms)}")
    
    def get_best(self) -> Optional[CandidateAlgorithm]:
        """Get the deterministically ranked best algorithm in the archive."""
        if not self.algorithms:
            return None
        return min(
            self.algorithms,
            key=lambda candidate: (
                candidate.objective_value,
                hashlib.sha256(
                    candidate.python_code.encode("utf-8")
                ).hexdigest(),
                candidate.get_id(),
            ),
        )
    
    def save(self, filepath: str):
        """Save archive to JSON file"""
        data = []
        for ind in self.algorithms:
            data.append({
                "algorithm_name": ind.algorithm_name,
                "description": ind.description,
                "python_code": ind.python_code,
                "iteration": ind.iteration,
                "generated_by": getattr(ind, "operation", None),
                "avg_cost": ind.avg_cost,
                "std_cost": getattr(ind, "std_cost", None),
                "min_cost": getattr(ind, "min_cost", None),
                "max_cost": getattr(ind, "max_cost", None),
                "valid_instances": getattr(ind, "valid_instances", None),
                "reference_ids": getattr(ind, "reference_ids", []),
                "unique_id": ind.get_id(),
            })

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, filepath: str, max_size: int) -> 'Archive':
        """Load archive from JSON file"""
        archive = cls(max_size)
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        for item in data:
            ind = CandidateAlgorithm(
                algorithm_name=item["algorithm_name"],
                description=item["description"],
                python_code=item["python_code"],
                iteration=item["iteration"],
                objective_value=item.get("objective_value"),
                avg_cost=item.get("avg_cost"),
                reference_ids=item.get("reference_ids", []),
            )
            # Restore optional fields
            if item.get("std_cost") is not None:
                ind.std_cost = item["std_cost"]
            if item.get("min_cost") is not None:
                ind.min_cost = item["min_cost"]
            if item.get("max_cost") is not None:
                ind.max_cost = item["max_cost"]
            if item.get("valid_instances") is not None:
                ind.valid_instances = item["valid_instances"]
            # Restore unique_id if present
            if item.get("unique_id"):
                try:
                    ind.unique_id = item["unique_id"]
                except Exception:
                    pass
            archive.algorithms.append(ind)
        
        return archive
