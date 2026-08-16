# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

"""
Core data models for ATLAS.

Defines the fundamental data structures used throughout the framework:
- CandidateAlgorithm:          An algorithm in the semantic repertoire with its code, embeddings, and objective_value
- AlgorithmResponse:   LLM output schema for generated algorithms
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


# ============================================================================
# LLM OUTPUT MODELS
# ============================================================================

class AlgorithmResponse(BaseModel):
    """Response model for LLM-generated algorithms.
    
    Pydantic model used for structured LLM output parsing. Defines the JSON schema
    that the LLM must follow when generating algorithms. Used by all operator functions
    (create, combine/diverge, improve/tune/simplify/repair) via LangChain's structured output mode.
    """
    python_code: str = Field(description="Complete Python source code containing the required function (function name varies by problem type)")
    algorithm_name: str = Field(description="Descriptive name for the algorithm")
    description: str = Field(description="Explanation of the algorithm's approach, mechanisms, logic, and characteristics.")

class CandidateAlgorithm(BaseModel):
    """Represents a single algorithm in the ATLAS semantic repertoire.
    
    Tracks all information about an algorithm including its code, performance metrics,
    lineage (reference algorithms), and unique identification.
    """
    algorithm_name: str
    """Human-readable name for the algorithm."""
    
    description: str
    """Textual description of the algorithm's strategy and approach."""
    
    python_code: str
    """Complete Python source code for the algorithm."""
    
    objective_value: Optional[float] = None
    """Objective Value value (lower is better for minimization problems).
    None indicates unevaluated, float('inf') indicates failed evaluation."""
    
    avg_cost: Optional[float] = None
    """Average objective value across all evaluated instances."""
    
    std_cost: Optional[float] = None
    """Standard deviation of objective values across instances."""

    min_cost: Optional[float] = None
    """Minimum (best) objective value observed across instances."""

    max_cost: Optional[float] = None
    """Maximum (worst) objective value observed across instances."""

    valid_instances: Optional[int] = None
    """Number of instances successfully solved (out of total attempted)."""
    
    iteration: int = 0
    """Iteration number when this algorithm was created (0 = initialization stage)."""
    
    reference_ids: List[str] = Field(default_factory=list)
    """List of reference algorithm IDs (empty for newly created algorithms, 1+ for derived algorithms)."""
    
    unique_id: Optional[str] = None
    """Unique identifier for tracking this algorithm across iterations."""
    
    error_message: Optional[str] = None
    """Error message if the algorithm failed evaluation (None if successful)."""
    
    error_traceback: Optional[str] = None
    """Full traceback if the algorithm crashed during execution (None if no crash)."""
    
    is_timeout: bool = False
    """True if the algorithm failed due to timeout/excessive complexity."""

    is_memory_limit: bool = False
    """True if the algorithm failed due to exceeding per-process memory limit."""

    embedding: Optional[Any] = Field(None, exclude=True)
    """Single concatenated embedding of name + description + preprocessed code. Excluded from serialization."""
    
    # Failure tracking for partial failures (added for strict all-or-nothing policy)
    total_instances_attempted: Optional[int] = None
    """Total number of instances attempted during evaluation."""
    
    failed_instances_count: Optional[int] = None
    """Number of instances that failed (timeout, error, or constraint violation)."""
    
    failure_breakdown: Optional[Dict[str, int]] = None
    """Breakdown of failure types: {'timeouts': N, 'runtime_errors': N, 'constraint_violations': N}"""
    
    is_partial_failure: bool = False
    """True if algorithm succeeded on some instances but failed on others (indicating unreliability)."""
    
    operation: Optional[str] = None
    """ATLAS operator that created this algorithm: 'create', 'improve', 'tune', 'simplify', 'combine', 'diverge'."""
    
    # ===== Tracking Metadata =====
    llm_call_count: Optional[int] = None
    """LLM-call attempt index when this algorithm was created (includes failed generations)."""
    
    run_number: Optional[int] = None
    """Run number in multi-run experiments (1-indexed). None for single runs."""
    
    def get_id(self) -> str:
        """Generate or retrieve unique identifier for this algorithm.

        ID format: ALG_<6 base36 chars>  (e.g. ``ALG_3kf2a9``)
        Derived from a SHA1 of timestamp + random + name + python_code,
        truncated to 6 base36 chars (~2.2B values; collision probability
        for ~150 algorithms per run is ~5e-6).

        Returns:
            Unique string identifier
        """
        import hashlib
        if self.unique_id is None:
            import time
            import random
            seed = f"{time.time_ns()}_{random.randint(0, 2**32)}_{self.algorithm_name}_{(self.python_code or '')[:1024]}"
            digest = hashlib.sha1(seed.encode()).digest()
            # Convert first 5 bytes (40 bits) to base36, take 6 chars
            n = int.from_bytes(digest[:5], 'big')
            chars = '0123456789abcdefghijklmnopqrstuvwxyz'
            short = ''
            for _ in range(6):
                n, r = divmod(n, 36)
                short = chars[r] + short
            self.unique_id = f"ALG_{short}"
        return self.unique_id
