# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

import math
from typing import Optional
from dataclasses import dataclass, field

from .constants import DEFAULT_PERSONA


@dataclass
class ATLAS_config:
    """Complete ATLAS configuration with paper-aligned release defaults."""
    
    # ===== EVOLUTION CONTROL =====
    termination_criterion: str = "evaluations"
    """Termination criterion for the search loop. Options:
        - "evaluations": stop when ``evaluated_alg_count >= max_evaluated_alg``
        - "tokens":      stop when total LLM tokens (input + output, summed across
                         all completed API calls) >= ``max_total_tokens``.
                         Only supported for ``api_provider`` in {"openai", "azure"}
                         in the current version, since token usage is read from
                         OpenAI / Azure response metadata.
    Both budgets are still tracked internally regardless of which criterion is
    active; only the chosen criterion gates termination.
    """

    max_evaluated_alg: int = 500
    """Maximum number of evaluated algorithms before termination
    (active when ``termination_criterion == "evaluations"``).
    This budget counts algorithms that reached objective_value evaluation,
    including failed evaluations recorded as objective_value=inf. It does NOT
    count generation attempts that fail before evaluation.
    """

    max_total_tokens: int = 10_000_000
    """Maximum cumulative LLM tokens (input + output, summed) before termination
    (active when ``termination_criterion == "tokens"``).
    Counted from the global ``TokenUsageTracker``: every API call whose response
    is returned by the provider contributes its prompt + completion tokens to
    the total -- this includes responses that later fail Pydantic / LangChain
    structured-output validation, since the API call still consumed tokens.
    Calls that raise before returning a response (network errors, rate limits,
    timeouts) do NOT contribute. Only supported for OpenAI / Azure providers.
    """

    initial_archive_size: int = 50
    seed: int = 42

    # ===== ARCHIVE MANAGEMENT =====
    max_archive_size: int = 100
    
    # Archive pruning uses similarity-based removal (most similar pairs, keep better objective_value).
    # Elite group members (BEST + k-NN) are always protected from removal.

    # Archive deduplication - two-tier removal of near-duplicates (always enabled).
    # Tier 1 (Strict): Remove if similarity >= strict threshold (regardless of objective_value)
    # Tier 2 (Moderate): Remove if similarity >= moderate threshold AND obj_val_diff <= objective_value threshold
    
    deduplication_similarity_threshold_strict: float = 0.95
    """Tier 1: Strict similarity threshold for automatic duplicate removal (0.0-1.0).
    Algorithms with similarity >= this value are ALWAYS removed (objective_value ignored).
    These are considered clones/copies with no meaningful difference.
    Typical: 0.95-0.99 (default 0.95 removes very similar algorithms)"""
    
    deduplication_similarity_threshold_moderate: float = 0.90
    """Tier 2: Moderate similarity threshold requiring objective_value check (0.0-1.0).
    Algorithms with similarity >= this value (but < strict) are removed only if
    their objective_value difference <= obj_val_threshold.
    Typical: 0.85-0.94 (default 0.90 catches minor variations)"""
    
    deduplication_obj_val_threshold: float = 0.01
    """Tier 2: Objective Value difference threshold for moderate similarity duplicates.
    Used only when similarity is between moderate and strict thresholds.
    Two algorithms are considered duplicates if their absolute objective_value difference
    (|objective_a - objective_b|) is <= this value.
    Typical: 0.01-0.05"""

    # ===== ARCHIVE STRUCTURE =====
    # ATLAS always runs all three stages: L1 elite group refinement,
    # L2 distributed local refinements, and L3 cross-cluster exploration.

    # L1 elite group refinement (best + k nearest neighbors)
    elite_group_size: int = 5
    """Size of the L1 elite group: the best algorithm plus its (elite_group_size - 1) nearest
    neighbours in the archive (by embedding similarity). All members of the elite group
    receive Improve, Tune, Simplify, and Combine operators every iteration."""

    # Cluster Representatives
    min_cluster_size: int = 2
    """Minimum cluster size during k-medoids formation. Clusters smaller than this are merged
    into the nearest larger cluster before any operators are applied. Controls the granularity
    of the cluster structure: lower values allow more, smaller clusters to survive.
    Distinct from min_cluster_size_for_combine_in_layer2, which is a gate applied per-cluster *after*
    formation to decide whether the L2 Combine operator runs."""
    
    # ===== CLUSTERING CONFIGURATION =====
    # K-medoids with automatic K selection via Silhouette score.
    
    kmedoids_n_init: int = 10
    """Number of times to run k-medoids with different initializations. 
    Best result (lowest inertia) is kept. Higher values give more stable results."""
    
    kmedoids_max_iter: int = 300
    """Maximum iterations for k-medoids convergence."""
    
    # Auto-K parameters (Silhouette-score search range)
    auto_k_min: int = 3
    """Minimum number of clusters for auto-K selection."""
    
    auto_k_max: int = 10
    """Maximum number of clusters for auto-K selection. 
    Actual max is min(auto_k_max, sqrt(pool_size))."""
    
    min_cluster_size_for_combine_in_layer2: int = 2
    """Minimum cluster size required to run the L2 local Combine operator.
    Applied after cluster formation (i.e. after min_cluster_size merging): if a cluster
    has fewer members than this, Combine is skipped for that cluster, but other
    L2 operators (Improve, Tune, Simplify) still run on its representative.
    Only has practical effect when min_cluster_size_for_combine_in_layer2 > min_cluster_size."""

    # ===== REFERENCE COUNTS FOR COMBINE / DIVERGE (single global per operator) =====
    combine_num_references: int = 2
    """Number of references for every Combine call (L1, L2, L3 cross-paradigm,
    L3 best-distant). When the call site forces a reference (best in L1/L3-best-distant, cluster
    representative in L2), that forced reference counts toward this total."""

    diverge_num_references: int = 3
    """Number of references for every Diverge call.
    - Initial archive (Phase 2 diversification): all references are random from the bootstrap pool, NO best forced.
    - Layer 3 Diverge: best is always forced as one reference, the rest are random cluster reps."""

    # ===== REFINEMENT PROBABILITIES & OPERATORS =====
    # Operator probabilities are shared across Layer 1 (Elite Group) and Layer 2 (Distributed Local Refiner):
    # the paper applies the same Improve/Tune/Simplify probabilities at both layers.
    improve_prob: float = 0.5
    """Probability of applying the Improve operator at L1 (each elite member) and L2
    (each cluster representative)."""
    tune_prob: float = 0.5
    """Probability of applying the Tune operator at L1 (each elite member) and L2
    (each cluster representative)."""
    simplify_prob: float = 0.2
    """Probability of applying the Simplify operator at L1 (each elite member) and L2
    (each cluster representative)."""
    # Number of combine candidates = elite_group_size (reuses the same field).
    # Intensive refinement of the best algorithm: run each operator multiple times.
    num_intensive_best_refinement: dict = field(default_factory=lambda: {"improve": 2, "tune": 2, "simplify": 2})
    """Additional operator calls on the best algorithm beyond the one forced attempt that is
    always applied. In the paper this is n_intensify - 1: the framework always runs each
    operator once on the best (forced), so the value here equals the *extra* calls on top.
    Example: {"improve": 2, "tune": 2, "simplify": 0} → 3 Improve calls, 3 Tune calls,
    1 Simplify call on the best algorithm per iteration.
    In the paper all three operators share the same n_intensify, but the values here can be
    set independently per operator.
    Paper default: {"improve": 2, "tune": 2, "simplify": 2} — two extra
    calls after the forced call, giving n_intensify=3 for each operator."""
    
    # Layer 2: Distributed Local Refiner operations
    # Improve / Tune / Simplify probabilities are shared with L1 (improve_prob, tune_prob, simplify_prob).
    # Layer 2 Combine always runs (paper-defined); gated only by min_cluster_size_for_combine_in_layer2.
    # Layer 2 Combine always includes the cluster representative (best in cluster) as one reference. Reference count = combine_num_references.
    # Layer 3: Cross-Cluster operations
    # Each Layer 3 stream produces exactly K candidates (K = number of clusters):
    #   - Combine (Cross-Paradigm): combine_num_references random cluster reps (no best)
    #   - Combine WITH Best (Best-Distant): best + (combine_num_references - 1) random cluster reps
    #   - Diverge: best + (diverge_num_references - 1) random reps
    # ===== EMBEDDING CONFIGURATION =====
    # Each algorithm is embedded as one vector from the concatenation
    #   name + concatenation_separator + description + concatenation_separator + preprocessed_code
    # using a single text embedding model (paper-aligned).
    text_embedding_model: str = "Alibaba-NLP/gte-large-en-v1.5"  # Paper default (GTE, free local SentenceTransformer model). Override to "text-embedding-3-small" or "text-embedding-3-large" to use the OpenAI API.

    # Concatenation mode separator
    concatenation_separator: str = "\n\n---\n\n"
    """Separator between name, description, and code in the concatenated input."""

    embedding_device: str = "auto"
    """Device for embedding computation and similarity calculations.
    Options: "auto", "cuda", "cpu"
    - "auto": Use CUDA if available, otherwise CPU
    - "cuda": Force GPU usage (will fail if not available)
    - "cpu": Force CPU usage
    """

    # ===== PROBLEM CONFIGURATION =====
    problem_type: str = "FSS"
    """Optimization problem to solve.
    Options: "FSS", "CVRP", "CVRPTW", "QAP"
    """

    # ========== FSS (Flow Shop Scheduling) ==========
    fss_n_jobs: int = 50
    """Number of jobs to schedule in each FSS instance."""
    
    fss_n_machines: int = 10
    """Number of machines available (jobs processed in same order on all machines)."""
    
    fss_n_instances: int = 31
    """Number of random FSS instances to evaluate per algorithm."""
    
    fss_processing_min: int = 10
    """Minimum processing time for any job on any machine."""
    
    fss_processing_max: int = 100
    """Exclusive upper bound for generated processing times.

    FSS instances use ``np.random.randint(fss_processing_min, fss_processing_max)``,
    so sampled values lie in ``[fss_processing_min, fss_processing_max)``.
    """
    
    # ========== CVRP (Capacitated Vehicle Routing Problem) ==========
    cvrp_n_customers: int = 50
    """Number of customers to serve (depot is added automatically)."""
    
    cvrp_capacity: int = 40
    """Vehicle capacity constraint (sum of demands in route cannot exceed this)."""
    
    cvrp_n_instances: int = 31
    """Number of random CVRP instances to evaluate per algorithm."""
    
    cvrp_coord_min: float = 0.0
    """Minimum coordinate value for customer and depot locations."""
    
    cvrp_coord_max: float = 1.0
    """Maximum coordinate value for customer and depot locations."""
    
    cvrp_demand_min: int = 1
    """Minimum customer demand."""
    
    cvrp_demand_max: int = 9
    """Maximum customer demand."""
    
    
    # ========== CVRPTW (Capacitated Vehicle Routing Problem with Time Windows) ==========
    cvrptw_n_customers: int = 50
    """Number of customers to serve (depot is added automatically)."""
    
    cvrptw_capacity: int = 40
    """Vehicle capacity constraint (sum of demands in route cannot exceed this)."""
    
    cvrptw_n_instances: int = 31
    """Number of random CVRPTW instances to evaluate per algorithm."""
    
    cvrptw_coord_min: float = 0.0
    """Minimum coordinate value for customer and depot locations."""
    
    cvrptw_coord_max: float = 1.0
    """Maximum coordinate value for customer and depot locations."""
    
    cvrptw_demand_min: int = 1
    """Minimum customer demand."""
    
    cvrptw_demand_max: int = 10
    """Maximum customer demand (exclusive, so actual max is 9)."""
    
    cvrptw_max_time: float = 4.6
    """Maximum time horizon for completing all routes."""
    
    cvrptw_service_time_min: float = 0.15
    """Minimum service time at customer locations."""
    
    cvrptw_service_time_max: float = 0.20
    """Upper bound passed to the service-time generator.

    Service times are drawn with
    ``np.random.uniform(cvrptw_service_time_min, cvrptw_service_time_max)``,
    which samples from ``[min, max)``.
    """
    
    cvrptw_time_window_length_min: float = 0.15
    """Minimum time window length (late - early)."""
    
    cvrptw_time_window_length_max: float = 0.20
    """Upper bound passed to the time-window-length generator.

    Lengths are drawn with
    ``np.random.uniform(cvrptw_time_window_length_min, cvrptw_time_window_length_max)``,
    which samples from ``[min, max)``.
    """
    
    # ========== QAP (Quadratic Assignment Problem) ==========
    qap_n_facilities: int = 50
    """Number of facilities (and locations) in QAP instances."""
    
    qap_n_instances: int = 31
    """Number of random QAP instances to evaluate per algorithm."""
    
    qap_matrix_min: int = 1
    """Minimum value for flow and distance matrix elements."""
    
    qap_matrix_max: int = 100
    """Maximum value for flow and distance matrix elements."""
    
    # ===== LLM CONFIGURATION =====
    model: str = "gpt-5-mini"
    """Model or provider deployment used for algorithm generation.
    The paper default is ``gpt-5-mini``. Other supported model names depend on
    the selected API provider.
    """

    llm_model_family: Optional[str] = None
    """Optional explicit capability profile for the configured model/deployment.

    Supported values are ``gpt5_reasoning``, ``openai_chat``,
    ``openai_compatible``, ``claude_standard``,
    ``claude_manual_thinking``, ``claude_adaptive_thinking``, and
    ``claude_adaptive_summarized``. Canonical model names are inferred when
    this is ``None``. Set it explicitly for an Azure deployment whose name does
    not identify the underlying model.
    """

    max_output_tokens: Optional[int] = None
    """Optional positive output-token limit for each LLM request.

    ``None`` uses 128,000 for canonical GPT-5 reasoning models and otherwise
    defers to the provider/model default. An explicit value is recorded in the
    run configuration and is never silently coerced or clamped.
    """
    
    api_provider: str = "azure"
    """API provider for LLM calls.
    Options: "openai", "azure", "together", "anthropic", or "azure_anthropic"
    - "openai": Uses OpenAI API (requires OPENAI_API_KEY in .env)
    - "azure": Uses Azure OpenAI API (requires AZURE_OPENAI_API_KEY and 
               AZURE_OPENAI_ENDPOINT in .env; optional: AZURE_OPENAI_API_VERSION)
               Note: Model parameter should be the deployment name (e.g., "gpt-5-mini")
               Note: Priority tier (use_openai_priority) is NOT supported for Azure
               Note: GPT-5 models on Azure only support temperature=1.0 (ignored if different)
    - "together": Uses Together AI API (requires TOGETHER_API_KEY in .env)
    - "anthropic": Uses Anthropic Claude API (requires ANTHROPIC_API_KEY in .env)
    - "azure_anthropic": Uses Claude via Azure Foundry (requires AZURE_ANTHROPIC_API_KEY
               and AZURE_ANTHROPIC_ENDPOINT in .env)
               Note: Model parameter should be the Azure deployment name (e.g., "claude-haiku-4-5")
    Note: Together AI uses OpenAI-compatible API format.
    """
    
    use_openai_priority: bool = False
    """Enable OpenAI priority processing for faster response times.
    Requires OpenAI account with access to priority tier.
    When True: Adds service_tier="priority" to API calls for reduced latency.
    When False: Uses default processing (no additional cost/requirements).
    Note: Priority processing can significantly reduce latency for GPT-5 models
    (e.g., gpt-5-mini from 60-70s down to 20-30s per call).
    Note: Only supported for OpenAI provider, ignored for Azure, Together AI, and Anthropic.
    """
    
    reasoning_effort: Optional[str] = "low"
    """Reasoning effort for GPT-5, or for Claude diagnostic thinking.

    GPT-5 reasoning models include gpt-5, gpt-5-mini, and gpt-5-nano.
    Options: None, "minimal", "low", "medium", "high"
    - None: Disable reasoning mode (use standard chat completion with temperature)
    - "minimal": Fastest, minimal reasoning tokens, cheapest
    - "low": Fast reasoning, fewer tokens
    - "medium": Balanced reasoning (recommended for most tasks)
    - "high": Thorough reasoning, more tokens, slower
    
    When set AND model is GPT-5, uses OpenAI's Responses API with reasoning={"effort": value}.
    Reasoning models "think before they answer" using internal chain-of-thought.
    Reasoning tokens are billed as output tokens but not visible in response.
    
    For Claude, this parameter controls the manual/adaptive thinking level only
    when ``log_reasoning_summary=True``. It is otherwise ignored for non-GPT-5
    models, including Together-hosted models.
    When reasoning_effort is active, temperature is ignored (controlled by effort level).
    """
    
    # ===== INITIAL ARCHIVE DIVERSIFICATION =====
    init_phase2_fraction: float = 0.6
    """Fraction of the initial archive generated by Phase 2 (Diverge).
    Initial archive generation proceeds in two phases:
      Phase 1 — Bootstrap: the LLM generates algorithms independently from scratch.
      Phase 2 — Diverge:   the Diverge operator is applied to bootstrap algorithms
                            to increase the diversity of the initial pool.
    Range: 0.0 to <1.0
    - 0.0  : No Phase 2; entire initial archive comes from Phase 1 bootstrap.
    - 0.6  : 60% from Phase 2 Diverge, 40% from Phase 1 bootstrap.
             Example: initial_archive_size=100 → 40 bootstrap + 60 Diverge.
    Phase 1 size is always at least diverge_num_references to guarantee enough
    references exist for Phase 2 Diverge calls.
    """
    
    # ========== Evaluation Parameters ==========
    timeout_per_instance: float = 210.0
    """Maximum wall-clock time (seconds) allowed for evaluating an algorithm on a
    single problem instance. This is the only user-tunable evaluation timeout.
    The 210-second default matches the paper's default FSS setting; the paper
    uses 30 seconds for CVRP, 120 for CVRPTW, and 240 for QAP.

    The OUTER timeout (total time for one algorithm across all its instances) is
    derived automatically from this value, the actual worker count, and n_instances:
        algorithm_timeout = ceil(n_instances / actual_workers) * timeout_per_instance * 1.5 + 30
    The 1.5x multiplier and 30s floor are intentionally generous to avoid
    false-positive timeouts when worker batches are uneven; do not tune them."""
    
    # ========== Instance Generation ==========
    training_seed: int = 2024
    """Random seed for generating training set instances.
    All problem instances are generated once at startup using this seed for reproducibility.
    Default: 2024"""

    # ========== Post-search Validation Selection ==========
    validation_selection_enabled: bool = True
    """Select the deployable solver on a disjoint validation set after search.

    Search and archive construction use only the training instances.  At the
    end of the run, the candidate pool is frozen before validation begins;
    validation outcomes cannot restart or otherwise alter the search.

    This stage is a post-publication addition.  The reported experiments used a
    plain train/test protocol with no validation split, which is reproduced by
    ``validation_set_n_instances=0`` (equivalently, setting this flag to
    ``False``).  The two fields are kept consistent automatically: zeroing the
    count clears the flag, and clearing the flag zeroes the count.
    """

    validation_set_seed: int = 2025
    """Random seed for the disjoint validation instances.

    Ignored when the validation split is disabled.
    """

    validation_set_n_instances: int = 100
    """Number of validation instances used for post-search selection.

    ``0`` disables the validation split entirely, reducing the protocol to the
    train/test setup used for the reported experiments.  Every other split-size
    field must be strictly positive; this is the only one that may be zero.
    """

    validation_elite_neighbors: int = 4
    """Number of final-embedding neighbours added beside the training best.

    This post-search parameter is independent of the synthesis-time Layer 1
    group size, making the frozen validation-pool rule explicit.
    """

    validation_reference: str = "deterministic_problem_reference"
    """Fixed reference used to normalize validation objectives per instance.

    The current protocol uses the evaluator's deterministic problem-specific
    reference objective vector.  It is fixed independently of the synthesized
    candidates and before their validation scores are computed.
    """

    validation_tie_tolerance_pp: float = 0.0
    """Tie margin in percentage points for validation deviation.

    Candidates whose mean relative-deviation scores are within this margin of
    the best score are tied. Training rank and then SHA-256 of the exact UTF-8
    source resolve the tie deterministically.

    The default is ``0.0``, so selection is the plain minimum of the validation
    score and the tiebreak fires only on exact numerical equality, where it
    serves reproducibility rather than statistics. A positive margin would let
    training rank override a strictly better validation score, which
    double-counts the training evidence that already determined pool
    membership; it is left configurable but is not the recommended default.
    """

    validation_fail_fast: bool = False
    """Validation always evaluates the full frozen pool and writes a full ledger.

    This setting is deliberately fixed at ``False``.  A failure on any
    validation instance makes that candidate ineligible for selection, but it
    does not stop evaluation of the remaining candidates or instances.
    """

    evaluation_random_seed: int = 2027
    """Base seed for deterministic, common-random-number solver executions.

    Candidate identity is excluded when deriving per-instance execution seeds,
    so candidates evaluated on the same split and instance receive the same
    Python-global ``random`` and NumPy-legacy-global RNG states. Independently
    created RNG objects are not controlled.
    """
    
    # ========== Test Set Evaluation ==========
    test_set_seed: int = 42
    """Random seed for generating test set instances.
    Must differ from both training and validation split seeds.
    Default: 42"""
    
    test_set_n_instances: int = 31
    """Number of fresh, locked test instances evaluated after selection.

    Kept equal to the training-set size (31) rather than the 100-instance
    validation size. Every method under comparison -- ATLAS and every
    classical/component baseline -- is evaluated on the locked test set, so
    its size multiplies directly across the whole comparison; the 100-instance
    validation set is only ever evaluated on ATLAS and EoH-Full and does not
    carry that multiplier. Robustness against an unrepresentative test split
    is instead provided by the large validation set used for selection.

    Problem configurations (size, capacity, and other generator parameters)
    are inherited from the training problem definition.
    """

    evaluate_frozen_repertoire_on_test: bool = False
    """Optionally evaluate the prespecified frozen repertoire on the test set.

    Disabled by default.  When enabled, this produces a secondary diagnostic
    analysis only: it cannot change the validation-selected solver or primary
    test outcome.
    """
    
    # ========== Failure Handling ==========
    repair_max_attempts: int = 1
    """Maximum number of Repair attempts on a failed algorithm before discarding.
    Applies to both initial archive generation and search operators (single fixed policy:
    discard on failure, attempt up to N repairs, then discard if repair also fails)."""
    # ========== Parallel Processing ==========
    max_workers: Optional[int] = 31
    """Number of parallel worker processes for instance evaluation.
    
    Behavior:
    - None: Auto-detect optimal workers = min(CPU cores, number of instances)
      Example: 16 CPU cores, 100 instances => uses 16 workers
      Example: 16 CPU cores, 5 instances => uses 5 workers (no waste)
    
    - Specific number (e.g., 8): Use that many workers, but capped at:
      * Available CPU cores (prevents oversubscription)
      * Number of instances (prevents idle workers)
      Example: max_workers=8, 16 cores, 100 instances => uses 8 workers
      Example: max_workers=32, 16 cores, 100 instances => uses 16 workers (capped at CPU count)
      Example: max_workers=8, 16 cores, 5 instances => uses 5 workers (capped at instance count)
    
    The paper default is 31 workers, matching the 31-instance training and
    locked-test sets evaluated during search and final evaluation (one full
    batch per candidate). The 100-instance validation split runs in
    ceil(100/31) = 4 batches per candidate.
    Set this to None for automatic resource selection on other machines.
    """
    
    max_memory_per_worker_mb: int = 1024
    """Additional virtual-address-space allowance for each worker process.

    On required Linux/WSL execution, ``RLIMIT_AS`` is set to the worker's
    inherited virtual-memory footprint plus this allowance. When a worker
    exceeds the limit, Python raises ``MemoryError`` and the framework marks
    the algorithm as ``is_memory_limit=True`` for targeted repair.
    
    - 0: No memory limit (unlimited).
    - >0: Additional allocation allowance in MB.
      Workers that exceed this will fail with MemoryError.
    
    The paper default is 1024 MB (1 GB) per worker.
    """

    # ===== LLM SYSTEM MESSAGE =====
    system_message: str = DEFAULT_PERSONA
    """LLM system-message text (the role-framing "persona") prepended to every
    operator prompt.  The default points to `DEFAULT_PERSONA` defined in
    `framework.constants`.  Set to any string to customise the framing."""

    # ===== LOGGING & OUTPUT =====
    log_dir: str = "./LOG"
    run_tag: str = ""
    """Optional user-defined tag to attach to run folder names.
    Useful for tagging experiments, ablations, or configurations.
    Examples: "TestX", "AblationY", "CVRP_baseline", "high_temperature_test"
    The tag will be appended to folder names like: atlas_FSS_TestX_20240101_120000
    If empty (default), no tag is added."""
    
    save_code: bool = True  # Gates selected_on_<split>_<id>.{py,json}; save_best_code only works when this is True.
    verbose: int = 2
    plot_results: bool = True
    show_prompts: bool = False
    show_generated_algorithms: bool = False

    log_reasoning_summary: bool = False
    """Enable reasoning diagnostics for debugging or education only.

    This increases output-token use and may change generation. It must remain
    ``False`` for every experiment whose results will be reported.
    """

    # Granular output controls
    save_run_logs: bool = True
    save_convergence_data: bool = True
    periodic_archive_every: Optional[int] = 1  # Save archive every N iterations; None/0 disables
    export_algorithm_repository: bool = True  # Write evaluated algorithms to Algorithm_repository
    export_final_archive_repository: bool = True   # Write per-run Final_archive_repository (and Final_archive_representatives)
    save_best_code: bool = True               # Save selected_on_<split>_<id>.py/.json in the run folder
    
    # ===== CHECKPOINT / RESUME =====
    enable_checkpointing: bool = True
    """Enable automatic checkpointing for crash recovery.
    When enabled, the system saves a complete checkpoint at the beginning of each
    iteration, around validation selection and the locked held-out evaluation, and between runs (for
    multi-run experiments). ATLAS's checkpoint files are automatically deleted
    only after experiment aggregation completes successfully.
    The checkpoint contains all state needed to resume: archive, counters, histories,
    token tracker, random states, completed run results, and a full config snapshot."""

    resume_from_checkpoint: bool = True
    """Whether to resume from an existing checkpoint on startup.
    When True (default): if a valid checkpoint exists, the experiment resumes.
    When False: any existing checkpoint is deleted and the experiment starts fresh.
    Useful after terminating a faulty run that you don't want to continue.
    Note: this only affects startup behavior. Checkpoints are still saved during
    the run (controlled by ``enable_checkpointing``)."""

    checkpoint_dir: str = "./CHECKPOINT"
    """Directory for the checkpoint file (``checkpoint.json``). On successful
    completion ATLAS deletes only its checkpoint files and removes this directory
    only if it is empty."""

    def __post_init__(self) -> None:
        """Reject configurations that would invalidate the split protocol."""

        self.validate()

    def validate(self) -> None:
        """Validate split sizes, identities, and fixed protocol invariants."""

        for field_name in (
            "validation_selection_enabled",
            "validation_fail_fast",
            "evaluate_frozen_repertoire_on_test",
            "log_reasoning_summary",
        ):
            if type(getattr(self, field_name)) is not bool:
                raise ValueError(f"{field_name} must be a Boolean value")

        if (
            self.max_output_tokens is not None
            and (
                isinstance(self.max_output_tokens, bool)
                or not isinstance(self.max_output_tokens, int)
                or self.max_output_tokens <= 0
            )
        ):
            raise ValueError(
                "max_output_tokens must be None or a positive integer "
                "(bool is not accepted)"
            )

        allowed_model_families = {
            "gpt5_reasoning",
            "openai_chat",
            "openai_compatible",
            "claude_standard",
            "claude_manual_thinking",
            "claude_adaptive_thinking",
            "claude_adaptive_summarized",
        }
        if self.llm_model_family is not None:
            if (
                not isinstance(self.llm_model_family, str)
                or self.llm_model_family not in allowed_model_families
            ):
                raise ValueError(
                    "llm_model_family must be None or one of "
                    f"{sorted(allowed_model_families)}"
                )

        if self.reasoning_effort not in {None, "minimal", "low", "medium", "high"}:
            raise ValueError(
                "reasoning_effort must be None, 'minimal', 'low', 'medium', or 'high'"
            )

        if self.log_reasoning_summary and not self.save_run_logs:
            raise ValueError(
                "log_reasoning_summary=True requires save_run_logs=True so "
                "diagnostic attempts are persisted"
            )

        count_fields = (
            "fss_n_instances",
            "cvrp_n_instances",
            "cvrptw_n_instances",
            "qap_n_instances",
            "test_set_n_instances",
        )
        for field_name in count_fields:
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"{field_name} must be a positive integer (bool is not accepted)"
                )

        # validation_set_n_instances is the one count allowed to be zero: zero
        # means "no validation split", which reduces the protocol to plain
        # train/test.  Normalizing it into validation_selection_enabled here
        # keeps a single source of truth, so every downstream consumer that
        # already branches on validation_selection_enabled needs no change.
        if (
            isinstance(self.validation_set_n_instances, bool)
            or not isinstance(self.validation_set_n_instances, int)
            or self.validation_set_n_instances < 0
        ):
            raise ValueError(
                "validation_set_n_instances must be a non-negative integer "
                "(bool is not accepted); 0 disables the validation split"
            )
        if self.validation_set_n_instances == 0:
            self.validation_selection_enabled = False
        elif not self.validation_selection_enabled:
            self.validation_set_n_instances = 0

        split_seeds = {
            "training_seed": self.training_seed,
            "test_set_seed": self.test_set_seed,
        }
        if self.validation_selection_enabled:
            split_seeds["validation_set_seed"] = self.validation_set_seed
        for field_name, value in split_seeds.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{field_name} must be an integer (bool is not accepted)")
        if isinstance(self.validation_set_seed, bool) or not isinstance(
            self.validation_set_seed, int
        ):
            raise ValueError(
                "validation_set_seed must be an integer (bool is not accepted)"
            )
        if len(set(split_seeds.values())) != len(split_seeds):
            raise ValueError(
                f"{', '.join(sorted(split_seeds))} must be pairwise distinct"
            )

        if (
            isinstance(self.evaluation_random_seed, bool)
            or not isinstance(self.evaluation_random_seed, int)
        ):
            raise ValueError(
                "evaluation_random_seed must be an integer (bool is not accepted)"
            )

        if (
            isinstance(self.validation_tie_tolerance_pp, bool)
            or not isinstance(self.validation_tie_tolerance_pp, (int, float))
            or not math.isfinite(float(self.validation_tie_tolerance_pp))
            or self.validation_tie_tolerance_pp < 0
        ):
            raise ValueError(
                "validation_tie_tolerance_pp must be finite and non-negative"
            )

        if self.validation_fail_fast is not False:
            raise ValueError(
                "validation_fail_fast is fixed at False so the complete "
                "candidate-by-instance validation ledger is always recorded"
            )

        if self.validation_selection_enabled and not self.enable_checkpointing:
            raise ValueError(
                "enable_checkpointing must be True when validation selection "
                "is enabled so the locked-test start marker is durable"
            )

        if self.validation_reference != "deterministic_problem_reference":
            raise ValueError(
                "validation_reference must be 'deterministic_problem_reference'"
            )

        if (
            isinstance(self.validation_elite_neighbors, bool)
            or not isinstance(self.validation_elite_neighbors, int)
            or self.validation_elite_neighbors < 0
        ):
            raise ValueError(
                "validation_elite_neighbors must be a non-negative integer"
            )

        if (
            isinstance(self.elite_group_size, bool)
            or not isinstance(self.elite_group_size, int)
            or self.elite_group_size <= 0
        ):
            raise ValueError("elite_group_size must be a positive integer")

        if (
            isinstance(self.max_memory_per_worker_mb, bool)
            or not isinstance(self.max_memory_per_worker_mb, int)
            or self.max_memory_per_worker_mb < 0
        ):
            raise ValueError(
                "max_memory_per_worker_mb must be a non-negative integer"
            )
