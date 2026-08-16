# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

"""
ATLAS: Archive-based Three-Layer Algorithm Synthesis
=====================================================

ATLAS is an embedding-guided quality-diversity framework that automatically
synthesizes complete, executable optimization algorithms from scratch using
large language models (LLMs), without requiring any user-provided algorithmic
scaffold.

Unlike component-based LLM-driven search methods (e.g., FunSearch, EoH, ReEvo)
that evolve sub-components within a fixed user-defined structure, ATLAS targets
full algorithm synthesis: the LLM generates standalone programs that handle
problem I/O, constraint satisfaction, and end-to-end solution construction.
This lifts the architectural constraints imposed by scaffolds and enables
the discovery of fundamentally distinct algorithm families — including greedy
construction, local search, metaheuristics, and hybrid pipelines — within a
single run.

To prevent diversity collapse in this large, multi-modal search space, ATLAS
maintains a coverage-preserving archive (semantic repertoire) organized in a
pretrained embedding space.  Similarity-based deduplication and objective_value-aware
pruning keep the archive compact while retaining structurally distinct families.

Search is driven by a hierarchical three-layer strategy:
  - Layer 1  Elite Group  — refines the best algorithm and its nearest neighbours
                          via Improve, Tune, and Simplify operators.
  - Layer 2  Distributed Local Refiner — refines each cluster representative in isolation
                          via local Combine and refinement (improve/tune/simplify) operators.
  - Layer 3  Cross-Cluster — performs cross-cluster discovery via cross-cluster
                          Combine, Best-Distant Combine, and Diverge operators,
                          generating structurally novel hybrids.

Supported benchmarks
--------------------
  FSS    Flow Shop Scheduling
  CVRP   Capacitated Vehicle Routing Problem
  CVRPTW CVRP with Time Windows
  QAP    Quadratic Assignment Problem

Usage
-----
    python run_ATLAS.py

Configure the ``ATLAS_config`` block in the ``if __name__ == "__main__"`` section
to select the problem, LLM provider, and search hyperparameters.
Both single-run and multi-run (aggregated statistics) modes are supported.
"""
# ============================================================================
# ATLAS - Main Entry Point
# ============================================================================

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Silence fork warning from HuggingFace tokenizers
# Prevent fork-deadlock: limit BLAS/OMP internal threads to 1.
# These threads hold mutexes that, if locked during fork(), cause permanent
# deadlocks in child worker processes (futex_wait_queue).  Must be set BEFORE
# numpy/torch are imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from dotenv import load_dotenv, find_dotenv
from framework import ATLAS_config
from framework.multi_runner import run_multiple_runs

# Load .env file for API keys (OPENAI_API_KEY, AZURE_OPENAI_API_KEY, TOGETHER_API_KEY, ANTHROPIC_API_KEY)
load_dotenv(find_dotenv())


# ============================================================================
# Configuration
# ============================================================================

if __name__ == "__main__":
    # Paper-aligned default configuration with ALL parameters explicitly listed
    # ===== Multi-Run Configuration =====
    n_runs = 5 # Number of independent runs (1 = single run, >1 = aggregate statistics)
    
    config = ATLAS_config(
        # ===== Checkpoint / Resume =====
        enable_checkpointing=True,  # Save search, validation-selection, and locked-test state
        resume_from_checkpoint=True,  # True=resume from existing checkpoint, False=delete old checkpoint and start fresh
        # checkpoint_dir="./CHECKPOINT",  # ATLAS checkpoint files are removed after successful aggregation
        
        # ===== Run Tagging (for organizing experiments) =====
        run_tag="",  # Optional tag for folder names (e.g., "Ablation_NoRepair", "TestX", "CVRP_baseline")
        
        # ===== Evolution Control =====
        termination_criterion="evaluations",  # "evaluations" (count algorithms) or "tokens" (sum input+output tokens; OpenAI/Azure only)
        max_evaluated_alg=500,  # Used when termination_criterion="evaluations": stop after this many Evaluated Algorithms (objective_value evaluations)
        max_total_tokens=10_000_000,  # Used when termination_criterion="tokens": stop when cumulative input+output tokens >= this value
        initial_archive_size=50,
        seed=42,
        
        # ===== Archive Management =====
        max_archive_size=100,
        
        # Archive deduplication (two-tier logic)
        # Two-tier deduplication:
        # - Tier 1 (Strict): similarity >= strict_threshold -> always remove (objective_value ignored)
        # - Tier 2 (Moderate): similarity >= moderate_threshold AND obj_val_diff <= obj_val_threshold -> remove
        deduplication_similarity_threshold_strict=0.95,  # Tier 1: always remove if >= this 
        deduplication_similarity_threshold_moderate=0.90,  # Tier 2: require objective_value check if >= this 
        deduplication_obj_val_threshold=0.01,  # Tier 2 only: max absolute objective_value difference to consider two algorithms duplicates. Keep this conservatively small relative to the objective value range.

        # ===== Initial Archive Diversification =====
        # Phase 1 (bootstrap): LLM generates algorithms from scratch.
        # Phase 2 (Diverge):   Diverge operator is applied to bootstrap algorithms to increase initial pool diversity.
        # init_phase2_fraction controls the split: 0.6 → 40% Phase 1, 60% Phase 2.
        init_phase2_fraction=0.6,  # 0.0-<1.0: fraction of initial pop from Phase 2 Diverge
        
        # ===== Archive Structure =====
        # L1 elite group: best algorithm + (elite_group_size - 1) nearest neighbours in the archive
        elite_group_size=5,
        
        min_cluster_size=2,  # Min cluster size during k-medoids formation; smaller clusters are merged into the nearest larger cluster
        
        # ===== Clustering Configuration =====
        # K-medoids with automatic K via Silhouette score in [auto_k_min, auto_k_max].
        kmedoids_n_init=10,  # Number of k-medoids runs with different seeds
        kmedoids_max_iter=300,  # Max iterations per k-medoids run
        auto_k_min=3,  # Minimum K (Silhouette search)
        auto_k_max=10,  # Upper bound on K; capped at runtime to min(auto_k_max, sqrt(pool_size)) each iteration
        min_cluster_size_for_combine_in_layer2=2,  # Min cluster size for Combine operator. If the cluster is smaller, combine is skipped for that cluster and candidates are generated by single-reference operators only.
        
        # ===== Single Reference Operator Probabilities =====
        # Improve / Tune / Simplify probabilities are shared across Layer 1 and Layer 2
        improve_prob=0.5,
        tune_prob=0.5,
        simplify_prob=0.2,
        
        # Extra calls on the best per operator beyond the forced first (paper's n_intensify - 1);
        # values can differ per operator but are equal in the paper.
        num_intensive_best_refinement={"improve": 2, "tune": 2, "simplify": 2},

        
        # Layer 3: Cross-Cluster operations
        # Each of the 3 streams (cross-cluster Combine, Best-Distant Combine, Diverge) produces K candidate,
        # where K = number of clusters (auto-determined). Best inclusion is hardcoded per the paper.
        # Reference counts come from the global combine_num_references / diverge_num_references below.

        # ===== Multi-reference Operators' Reference Counts =====
        combine_num_references=2,  # Number of references for every Combine call (L1, L2, L3 cross-cluster, L3 best-distant)
        diverge_num_references=3,  # Number of references for every Diverge call (init phase 2 + L3)

        # ===== Embedding Configuration =====
        # Single embedding per algorithm: concat(name, description, preprocessed_code) through one embedding model.
        #
        # Model options:
        #   "Alibaba-NLP/gte-large-en-v1.5"  (default) — free, runs locally on GPU/CPU via SentenceTransformers
        #   "text-embedding-3-small"           — OpenAI API (requires OPENAI_API_KEY in .env); 1536-dim, faster/cheaper
        #   "text-embedding-3-large"           — OpenAI API (requires OPENAI_API_KEY in .env); 3072-dim, higher quality
        #
        # To switch models: change text_embedding_model below.
        # For OpenAI, also set embedding_device="cpu" (the API call is remote).
        text_embedding_model="Alibaba-NLP/gte-large-en-v1.5",
        concatenation_separator="\n\n---\n\n",  # Separator between name, description, and code
        embedding_device="auto",  # Options: auto|cuda|cpu (auto uses GPU if available; ignored for OpenAI API embedding models)
        
        # ===== LLM Configuration =====
        # Checked-in experiment deployment. When changing models, update the
        # provider, capability family, output cap, and reasoning settings together.
        model="gpt-5-mini",
        api_provider="azure",  # Options: openai|azure|together|anthropic|azure_anthropic
        # Explicit capability profile is important when an Azure deployment has
        # an arbitrary name. Use None only when the canonical model name can be inferred.
        llm_model_family=None,
        max_output_tokens=None,
        use_openai_priority=False,  # Note: Only works with api_provider="openai"
        
        # ===== GPT-5 Reasoning Configuration =====
        # For GPT-5 models (gpt-5, gpt-5-mini, gpt-5-nano), enable reasoning mode
        reasoning_effort="low",  # Options: None|"minimal"|"low"|"medium"|"high"
        # - None: Standard chat completion
        # - "minimal": Fastest reasoning, minimal tokens
        # - "low": Fast reasoning, fewer tokens
        # - "medium": Balanced reasoning
        # - "high": Thorough reasoning, more tokens, slower
        # For Claude this setting is used only when diagnostic thinking is enabled;
        # otherwise it is ignored for non-GPT-5 models.

        # ===== Reasoning diagnostics =====
        # Debugging/education only. This increases token use and may change
        # generation; keep False for every reported experiment.
        log_reasoning_summary=False,

        # ===== Prompt Configuration =====
        # LLM system message (the role-framing "persona") prepended to every operator prompt.
        # Edit this sentence to change how the LLM frames itself.
        system_message="You are an expert computer scientist specializing in algorithm design for combinatorial optimization problems.",

        # ===== Evaluation Configuration =====
        # Parallel evaluation: each algorithm is evaluated on `n_instances` problem
        # instances, distributed across `max_workers` worker processes (one fork per
        # worker, persistent pool). Two timeouts protect the run from hung code.
        max_workers=31,
        # Number of parallel worker processes for instance evaluation.
        #   None  : auto = min(CPU threads, n_instances) — recommended.
        #   int N : capped internally to min(N, CPU threads, n_instances), so it is
        #           always safe to over-request (e.g. 64 on a 16-thread machine just
        #           uses 16). Setting it BELOW n_instances makes evaluation slower
        #           because instances are processed in batches of `max_workers`.

        max_memory_per_worker_mb=1024,
        # Additional per-worker virtual-address-space allowance above the
        # inherited footprint, enforced on Linux/WSL2 via RLIMIT_AS.
        # on Linux/WSL. When a worker exceeds the limit the OS raises MemoryError, the
        # algorithm is flagged `is_memory_limit=True`, and the framework can target it
        # for Repair. 0 = unlimited. Recommended: 1024–4096 MB. Ignored on Windows.

        timeout_per_instance=210.0,  # Paper caps: FSS=210, CVRP=30, CVRPTW=120, QAP=240 seconds
        # Per-instance wall-clock cap (seconds) for a single (algorithm, instance)
        # evaluation. Workers exceeding this are killed and the instance is marked
        # failed; the algorithm continues with its remaining instances. Scale this
        # with problem type and size. The OUTER per-algorithm deadline is derived 
        # automatically as ceil(n_instances / actual_workers) * timeout_per_instance * 1.5 + 30
        # so over-/under-subscribed workers never cause false-positive timeouts.

        # ===== Logging & Output =====
        log_dir="./LOG",  # Root output directory; each run creates a timestamped subfolder inside
        save_code=True,  # Master code-saving switch; must be True for save_best_code to take effect
        verbose=2,  # Console verbosity: 0=silent, 1=standard progress (iteration summaries, key events), 2=extra debug (export warnings, per-operator detail)
        show_prompts=False,  # Print LLM operator prompts to stdout during the run (debug only; no file output)
        show_generated_algorithms=False,  # Print generated algorithm code to stdout when returned by the LLM (debug only; no file output)
        # Granular output controls (what to store)
        save_run_logs=True,  # Write atlas_run.log: full config header + detailed per-algorithm generation records (operator, prompt used, evaluation results, code)
        save_convergence_data=True,  # Write convergence CSVs and convergence_data.json: convergence_by_evaluated_alg.csv, convergence_by_iteration.csv and archive_size_per_iteration.csv, and combined JSON with run metadata
        plot_results=True,  # Generate plots.pdf in the run folder at end of run: 3-panel chart (LLM calls vs best-so-far, iteration vs best objective_value on training set, archive size over iterations)
        periodic_archive_every=1,  # Save a snapshot archive_iter{N}.json to the run folder every N iterations during the run; set to None or 0 to disable
        export_algorithm_repository=True,  # Export every successfully evaluated algorithm as a standalone JSON to Algorithm_repository/<ProblemType>/ (cumulative dataset written during the run)
        export_final_archive_repository=True,  # Export the final archive (surviving algorithms) to Final_archive_repository/<ProblemType>/<run_id>/ at end of run, plus the representatives subset to Final_archive_representatives/<ProblemType>/<run_id>/
        save_best_code=True,  # Requires save_code=True; writes selected_on_validation_<ID>.py/.json and its held-out records

        # ===== Problem Configuration =====
        problem_type="FSS",  # Options: FSS|CVRP|CVRPTW|QAP
        
        # ===== FSS (Flow Shop Scheduling) =====
        fss_n_jobs=50,
        fss_n_machines=10,
        fss_n_instances=31,
        fss_processing_min=10,
        fss_processing_max=100,
        
        # ===== CVRP (Capacitated Vehicle Routing Problem) =====
        cvrp_n_customers=50,
        cvrp_capacity=40,
        cvrp_n_instances=31,
        cvrp_coord_min=0.0,
        cvrp_coord_max=1.0,
        cvrp_demand_min=1,
        cvrp_demand_max=9,

        # ===== CVRPTW (Capacitated Vehicle Routing Problem with Time Windows) =====
        cvrptw_n_customers=50,
        cvrptw_capacity=40,
        cvrptw_n_instances=31,
        cvrptw_coord_min=0.0,
        cvrptw_coord_max=1.0,
        cvrptw_demand_min=1,
        cvrptw_demand_max=10,
        cvrptw_max_time=4.6,
        cvrptw_service_time_min=0.15,
        cvrptw_service_time_max=0.20,
        cvrptw_time_window_length_min=0.15,
        cvrptw_time_window_length_max=0.20,
        
        # ===== QAP (Quadratic Assignment Problem) =====
        qap_n_facilities=50,
        qap_n_instances=31,
        qap_matrix_min=1,
        qap_matrix_max=100,

        # ===== Training / Validation / Test Protocol =====
        # Search uses only the training split. After search, the candidate pool
        # is frozen and fully evaluated on validation; any candidate with an
        # instance failure is ineligible. Selection minimizes mean per-instance
        # relative deviation from the built-in deterministic problem reference.
        # Candidates with exactly equal validation scores are tied and resolved by
        # training rank, then SHA-256 of the exact UTF-8 source. The winner is frozen
        # before one evaluation on the fresh test split, with no fallback.
        #
        # The validation stage is a post-publication addition and is DISABLED by
        # default here so this runner reproduces the published experiments: a plain
        # train/test protocol with 31 training instances (seed 2024) and 31 locked
        # test instances (seed 42), no validation split, selecting the
        # training-best algorithm directly. To enable the validation stage instead,
        # set validation_selection_enabled=True and validation_set_n_instances>0
        # (e.g. 100); the remaining validation_* settings below then take effect.
        training_seed=2024,
        validation_selection_enabled=False,
        validation_set_seed=2025,
        validation_set_n_instances=0,  # 0 = published train/test protocol; >0 enables validation
        validation_elite_neighbors=4,
        validation_reference="deterministic_problem_reference",
        validation_tie_tolerance_pp=0.0,  # 0 = plain validation-mean argmin; see README
        validation_fail_fast=False,  # Fixed: complete candidate-by-instance ledger
        evaluation_random_seed=2027,  # Common per-split/instance execution RNG base
        test_set_seed=42,
        test_set_n_instances=31,  # Matches training size; every comparator method is evaluated on
        # this split, so its size multiplies across the full comparison.
        # Secondary, prespecified repertoire diagnostic only. It cannot alter
        # the selected solver or primary result and is disabled by default.
        evaluate_frozen_repertoire_on_test=False,
    )
    
    print("\n" + "="*80)
    print("ATLAS: Archive-based Three-Layer Algorithm Synthesis")
    print("="*80)
    print(f"\nConfiguration:")
    if config.problem_type == "FSS":
        print(f"  Problem: {config.problem_type} with {config.fss_n_jobs}x{config.fss_n_machines}")
        print(f"  Training Instances: {config.fss_n_instances}")
    elif config.problem_type == "CVRP":
        print(f"  Problem: {config.problem_type} with {config.cvrp_n_customers} customers")
        print(f"  Training Instances: {config.cvrp_n_instances}")
    elif config.problem_type == "CVRPTW":
        print(f"  Problem: {config.problem_type} with {config.cvrptw_n_customers} customers")
        print(f"  Training Instances: {config.cvrptw_n_instances}")
    elif config.problem_type == "QAP":
        print(f"  Problem: {config.problem_type} with {config.qap_n_facilities} facilities")
        print(f"  Training Instances: {config.qap_n_instances}")
    else:
        print(f"  Problem: {config.problem_type}")
        print(f"  Training Instances: see problem-specific settings")
    print(f"  Training Split: seed={config.training_seed}")
    if config.validation_selection_enabled:
        print(
            "  Validation Selection: "
            f"{config.validation_set_n_instances} instances "
            f"(seed={config.validation_set_seed}, "
            f"tie margin={config.validation_tie_tolerance_pp:g} pp)"
        )
        print(
            "    Final elite neighbours: "
            f"{config.validation_elite_neighbors}"
        )
        print(
            "    Full validation ledger: enabled "
            "(fail-fast disabled; any instance failure disqualifies candidate)"
        )
        print(f"    Reference: {config.validation_reference}")
    else:
        print("  Validation Selection: disabled")
    print(
        "  Locked Test Split: "
        f"{config.test_set_n_instances} instances (seed={config.test_set_seed})"
    )
    print(f"  Evaluation RNG Base Seed: {config.evaluation_random_seed}")
    print(
        "  Frozen Repertoire Test Diagnostic: "
        f"{'enabled' if config.evaluate_frozen_repertoire_on_test else 'disabled'}"
    )
    print(f"  Max Evaluated Algorithms: {config.max_evaluated_alg}")
    if getattr(config, "termination_criterion", "evaluations") == "tokens":
        print(f"  Termination Criterion: tokens (cap = {config.max_total_tokens:,} input+output)")
    else:
        print(f"  Termination Criterion: evaluations (cap = {config.max_evaluated_alg})")
    print(f"  Initial Archive: {config.initial_archive_size}")
    if config.init_phase2_fraction > 0:
        bootstrap = max(config.diverge_num_references, int(config.initial_archive_size * (1.0 - config.init_phase2_fraction)))
        diverge_count = config.initial_archive_size - bootstrap
        print(f"    Bootstrap (Phase 1): {bootstrap}, Diverge (Phase 2): {diverge_count} ({config.init_phase2_fraction*100:.1f}%)")        
        print(f"    Diverge References: {config.diverge_num_references}")
    print(f"  Elite group members: {config.elite_group_size}")
    print(f"  Reference Counts: Combine={config.combine_num_references}, Diverge={config.diverge_num_references}")
    print(
        f"  Refinement Operator Probabilities: "
        f"Improve={config.improve_prob}, Tune={config.tune_prob}, Simplify={config.simplify_prob}"
    )
    print(f"  Clustering: kmedoids_auto (Silhouette score)")
    print(f"    Auto-K Range: [{config.auto_k_min}, {config.auto_k_max}]")
    print(f"    K-medoids Runs: {config.kmedoids_n_init}")
    print(f"  Model: {config.model}")
    print(f"  Archive Size: {config.max_archive_size}")
    print(f"  Repair Max Attempts: {config.repair_max_attempts}")
    print("="*80 + "\n")
    
    # ===== Run Mode Selection =====
    if n_runs > 1:
        # Multi-run mode: aggregate statistics across runs
        results = run_multiple_runs(
            config=config,
            n_runs=n_runs,
            base_seed=config.seed,
            output_dir=config.log_dir
        )
        
        print(f"\n{'='*80}")
        print(f"MULTI-RUN EXPERIMENT COMPLETE!")
        print(f"{'='*80}")
        _stats = results.get('statistics', {})
        _test_summary = _stats.get('test_evaluation_summary') or {}
        if _test_summary:
            print(
                "Locked Test Validity: "
                f"{_test_summary.get('successful_runs', 0)}/"
                f"{_stats.get('n_runs', n_runs)} synthesis runs test-valid; "
                f"{_test_summary.get('attempted_failed_runs', 0)} "
                "attempted-and-failed; "
                f"{_test_summary.get('not_attempted_runs', 0)} not attempted; "
                f"{_test_summary.get('unknown_attempt_runs', 0)} "
                "interrupted/unknown-attempt"
            )
            _yield_wilson = _test_summary.get(
                'end_to_end_deployable_yield_wilson_95'
            ) or {}
            if _yield_wilson:
                print(
                    "  End-to-end deployable-run yield, Wilson 95% CI: "
                    f"[{100.0 * _yield_wilson['lower']:.1f}%, "
                    f"{100.0 * _yield_wilson['upper']:.1f}%]"
                )
            _conditional_wilson = _test_summary.get(
                'conditional_validity_wilson_95'
            ) or {}
            if _conditional_wilson:
                print(
                    "  Conditional locked-test validity among known attempted "
                    "outcomes, Wilson 95% CI: "
                    f"[{100.0 * _conditional_wilson['lower']:.1f}%, "
                    f"{100.0 * _conditional_wilson['upper']:.1f}%]"
                )
        if _stats.get('best_test_obj_val_mean') is not None:
            print(
                "Test Objective Value (successful runs only): "
                f"{_stats['best_test_obj_val_mean']:.4f} ± "
                f"{_stats['best_test_obj_val_std']:.4f}"
            )
        if _stats.get('best_training_obj_val_mean') is not None:
            print(f"Best Training Objective Value: {_stats['best_training_obj_val_mean']:.4f} ± {_stats['best_training_obj_val_std']:.4f}")
        print(f"{'='*80}\n")
    else:
        # Single run mode — use multi-run infrastructure with n_runs=1 for checkpoint support
        results = run_multiple_runs(
            config=config,
            n_runs=1,
            base_seed=config.seed,
            output_dir=config.log_dir
        )
        
        print(f"\n{'='*80}")
        print(f"EVOLUTION COMPLETE!")
        print(f"{'='*80}")
        if results.get('per_run_results'):
            rr = results['per_run_results'][0]
            selection_success = bool(rr.get('selection_success'))
            if selection_success:
                print("=== VALIDATION-SELECTED ALGORITHM "
                      "(locked test evaluation; no fallback) ===")
                algorithm_name = rr.get('best_algorithm_name') or (
                    "N/A (selection artifact has no algorithm name)"
                )
                print(f"  Algorithm:        {algorithm_name}")
                tf = rr.get('best_training_fitness')
                print(
                    f"  Training Objective Value: {tf:.4f}"
                    if isinstance(tf, (int, float))
                    else "  Training Objective Value: N/A"
                )
                validation_score = rr.get('best_validation_score_pct')
                if isinstance(validation_score, (int, float)):
                    print(
                        "  Validation Deviation:     "
                        f"{validation_score:.4f}%"
                    )
            else:
                print("=== VALIDATION SELECTION FAILED "
                      "(no algorithm selected; no fallback) ===")
                print("  Algorithm:                 NOT SELECTED")
                print(
                    "  Selection failure:         "
                    f"{rr.get('validation_selection_error') or 'No eligible validation candidate'}"
                )

            if rr.get('validation_pool_audit_available'):
                print(
                    "  Validation pool:           "
                    f"{rr.get('validation_pool_size')} candidates; "
                    f"{rr.get('validation_eligible_count')} eligible; "
                    f"{rr.get('validation_ineligible_count')} ineligible"
                )
                for reason, count in (
                    rr.get('validation_ineligibility_reason_counts') or {}
                ).items():
                    print(f"    Ineligible [{reason}]: {count}")

            if rr.get('test_success'):
                test_deviation = rr.get('test_mean_deviation_pct')
                if isinstance(test_deviation, (int, float)):
                    print(f"  Test Deviation:           {test_deviation:.4f}%")
                tef = rr.get('test_fitness')
                print(f"  Test Objective Value:     {tef:.4f}")
            else:
                test_attempted = rr.get('test_evaluation_attempted')
                test_state = str(rr.get('test_evaluation_state') or '').lower()
                if test_attempted is False or test_state == 'not_attempted':
                    test_status = "NOT ATTEMPTED"
                elif test_attempted is True:
                    test_status = "FAILED"
                else:
                    test_status = "INTERRUPTED/UNKNOWN"
                print(f"  Test evaluation:          {test_status}")
                print(
                    "  Test outcome detail:       "
                    f"{rr.get('test_error') or 'Unknown test evaluation failure'}"
                )
                for instance_idx, info in sorted(
                    (rr.get('test_instance_errors') or {}).items(),
                    key=lambda item: str(item[0]),
                ):
                    if not isinstance(info, dict):
                        info = {'error': str(info)}
                    print(
                        f"    Test instance {instance_idx}: "
                        f"{info.get('error', 'Unknown error')}"
                    )
            print(f"Results saved to: {rr.get('run_dir', 'N/A')}")
        print(f"{'='*80}\n")
