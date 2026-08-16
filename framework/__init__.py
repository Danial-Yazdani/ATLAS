# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

"""
ATLAS: Archive-based Three-Layer Algorithm Synthesis
=====================================================

An embedding-guided quality-diversity framework that synthesizes complete,
executable algorithms for combinatorial optimization without user-provided scaffolds.

Modules:
--------
- constants:            Shared constants and default values
- core_models:          Core data models (CandidateAlgorithm, AlgorithmResponse)
- problem_definitions:  Supported benchmarks and registry (FSS, CVRP, CVRPTW, QAP)
- evaluation_system:    Persistent evaluator and parallel worker infrastructure
- code_validation:      Required entry-point validation for LLM-generated code
- prompt_system:        Prompt construction for all LLM operators
- llm_operators:        LLM-driven operators (Create, Improve, Tune, Simplify, Combine, Diverge, Repair)
- atlas_config:         ATLAS_config — complete configuration dataclass
- archive_manager:      Coverage-preserving semantic repertoire (Archive)
- similarity_metrics:   Embedding-based similarity computation (CPU/GPU)
- archive_clustering:   K-medoids archive clustering with auto-K selection
- atlas_search:         Three-layer QD search loop (ATLASSearch)
- embedding_system:     Algorithm embedding generation and similarity retrieval
- multi_runner:         Multi-run orchestration, checkpointing, and aggregation (run_multiple_runs)
"""

__version__ = "1.0.0"
__author__ = "Danial Yazdani"
__email__ = "danial.yazdani@gmail.com"
__license__ = "MIT"

# Phase 1: Core Models and Problem Definitions
from .constants import *
from .core_models import CandidateAlgorithm, AlgorithmResponse
from .problem_definitions import ProblemConfig, PROBLEM_REGISTRY

# Phase 2: Evaluation System and Utilities
from .evaluation_system import PersistentEvaluator
from .code_validation import validate_code

# Phase 3: Prompt System and LLM Operators
from .prompt_system import PromptBuilder, print_generated_algorithm
from .llm_operators import (
    create_algorithm,
    combine_algorithms,
    diverge_algorithms,
    improve_algorithm,
    tune_algorithm,
    simplify_algorithm,
    repair_algorithm,
)

# Phase 4: ATLAS Framework Components
from .atlas_config import ATLAS_config
from .archive_manager import Archive
from .similarity_metrics import (
    calculate_similarity_to_pool_gpu,
    calculate_pairwise_similarity_matrix_gpu,
)
from .archive_clustering import (
    KMedoids,
    kmedoids_auto_clustering,
)
from .atlas_search import ATLASSearch
from .embedding_system import EmbeddingConfig, AlgorithmEmbeddingSystem
from .multi_runner import run_multiple_runs

__all__ = [
    # Phase 1: Core Models & Problem Definitions (4 exports)
    "CandidateAlgorithm",
    "AlgorithmResponse",
    "ProblemConfig",
    "PROBLEM_REGISTRY",
    
    # Phase 2: Evaluation & Utilities (2 exports)
    "PersistentEvaluator",
    "validate_code",
    
    # Phase 3: Prompt System & LLM Operators (10 exports)
    "PromptBuilder",
    "print_generated_algorithm",
    "create_algorithm",
    "combine_algorithms",
    "diverge_algorithms",
    "improve_algorithm",
    "tune_algorithm",
    "simplify_algorithm",
    "repair_algorithm",
    
    # Phase 4: ATLAS Framework (10 exports)
    "ATLAS_config",
    "Archive",
    "calculate_similarity_to_pool_gpu",
    "calculate_pairwise_similarity_matrix_gpu",
    "KMedoids",
    "kmedoids_auto_clustering",
    "ATLASSearch",
    "EmbeddingConfig",
    "AlgorithmEmbeddingSystem",
    "run_multiple_runs",
]
