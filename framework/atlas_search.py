# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

"""
Three-Layer Search Loop for ATLAS
==================================

Implements the main ATLAS search loop: initialization, candidate processing,
archive management, and hierarchical three-layer resource allocation
(Layer 1: local refinement, Layer 2: cluster-level exploration, Layer 3: cross-cluster synthesis).
"""
import os
import json
import time
import random
import math
import hashlib
import uuid
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import torch
import matplotlib.pyplot as plt
from datetime import datetime

from framework.core_models import CandidateAlgorithm
from framework.problem_definitions import PROBLEM_REGISTRY
from framework.evaluation_system import PersistentEvaluator
from framework.code_validation import validate_code
from framework.llm_operators import (
    create_algorithm,
    combine_algorithms,
    diverge_algorithms,
    improve_algorithm,
    tune_algorithm,
    simplify_algorithm,
    repair_algorithm,
    get_token_tracker,
    reset_token_tracker,
    resolve_llm_profile,
)
from framework.constants import LLM_TEMPERATURE
from framework.atlas_config import ATLAS_config
from framework.archive_manager import Archive
from framework.archive_clustering import (
    kmedoids_auto_clustering,
)
from framework.embedding_system import EmbeddingConfig, AlgorithmEmbeddingSystem
from framework.validation_protocol import (
    ValidationProtocolError,
    code_sha256,
    relative_deviations_pct,
    select_validation_winner,
    to_strict_json_value,
)

# Console echo of a reasoning summary is truncated to this many characters so a
# long summary cannot bury the run output.  The full text always goes to
# atlas_run.log.
REASONING_CONSOLE_MAX_CHARS = 1200


class ATLASSearch:
    """Main ATLAS search loop implementing the three-layer strategy over the semantic repertoire."""
    
    def __init__(self, config: ATLAS_config, run_number: int = None, total_runs: int = None):  # ATLASSearch
        self.config = config
        # Validate termination criterion early so misconfiguration fails fast.
        criterion = getattr(config, "termination_criterion", "evaluations")
        if criterion not in ("evaluations", "tokens"):
            raise ValueError(
                f"Invalid termination_criterion={criterion!r}; "
                f"expected one of: 'evaluations', 'tokens'."
            )
        if criterion == "tokens":
            provider = getattr(config, "api_provider", "openai").lower()
            if provider not in ("openai", "azure"):
                raise ValueError(
                    f"termination_criterion='tokens' is only supported for "
                    f"api_provider in {{'openai', 'azure'}} (got {provider!r}). "
                    f"Token usage is read from OpenAI/Azure response metadata; "
                    f"other providers do not populate the token tracker."
                )
            if not getattr(config, "max_total_tokens", 0) or config.max_total_tokens <= 0:
                raise ValueError(
                    "termination_criterion='tokens' requires max_total_tokens > 0."
                )

        # Resolve model capabilities once before any paid request. This catches
        # ambiguous Azure aliases and invalid output limits at startup.
        self.llm_profile = resolve_llm_profile(
            api_provider=config.api_provider,
            model=config.model,
            model_family=getattr(config, "llm_model_family", None),
            max_output_tokens=getattr(config, "max_output_tokens", None),
            reasoning_effort=config.reasoning_effort,
            log_reasoning_summary=config.log_reasoning_summary,
        )
        self._token_budget_announced = False
        self.archive = Archive(config.max_archive_size)
        self.iteration = 0
        # Global counter of algorithm generations across all operators and retries
        # Used to label prompts with a running index (Algorithm #N)
        self.algorithm_generation_counter = 0

        # ===== EVALUATION-BUDGET TRACKING =====
        # evaluated_alg_count: number of algorithms that completed objective-value evaluation
        #                      (success + valid eval failure). Tracked against config.max_evaluated_alg.
        # llm_call_count:      every LLM generation attempt (includes pre-evaluation failures and repair).
        self.evaluated_alg_count = 0  # Counts toward max_evaluated_alg termination budget
        self.best_obj_val_so_far = float('inf')  # Best objective_value seen so far (monotonically non-increasing)
        self.convergence_history = []  # List of (evaluated_alg_count, best_obj_val_so_far) for plotting

        # Per-iteration tracking
        self.convergence_counter = 0
        self.best_obj_val_history = []  # Best objective_value per iteration
        self.archive_size_history = []

        # Run tracking metadata
        self.run_number = run_number  # Run number in multi-run experiments (1-indexed, None for single runs)
        self.total_runs = total_runs  # Total runs in the experiment (None if unknown)
        self.llm_call_count = 0  # Total LLM call attempts (includes failed generations, resets per run)
        
        # Algorithm generation timeline tracking (for Excel/CSV export)
        # List of dicts: {'iteration': int, 'algorithm_name': str, 'objective_value': float, 'operator': str, 'timestamp': str}
        self.algorithm_generation_log = []
        
        # Store last prompts for logging (pragmatic solution to capture prompts without refactoring all method signatures)
        self.last_generation_prompt = None
        self.last_evaluation_results = None
        # Reasoning context of the most recent LLM call (see _capture_reasoning).
        self.last_reasoning_summary = None
        self.last_reasoning_tokens = None
        self._diagnostic_execution_id = str(uuid.uuid4())
        self._last_llm_call_id = None
        self._diagnostic_log_warning_emitted = False
        
        # Repair operator statistics
        self.repair_attempts = 0  # Total number of times repair was called
        self.repair_successes = 0  # Number of times repair produced a working algorithm
        # Per-error-class repair counters (granular breakdown).
        # Keys: 'memory_limit', 'timeout', 'partial_failure',
        #       'constraint_violation', 'runtime_error', 'unknown'.
        self.repair_stats_by_class: Dict[str, Dict[str, int]] = {
            cls: {"attempts": 0, "successes": 0}
            for cls in (
                "memory_limit",
                "timeout",
                "partial_failure",
                "constraint_violation",
                "runtime_error",
                "unknown",
            )
        }

        # Durable post-search validation state.  The pool is derived only from
        # the final training archive and frozen before any validation outcome is
        # inspected.  Candidate results are kept outside CandidateAlgorithm so
        # training fitness is never overwritten by held-out information.
        self._validation_state: Optional[str] = None
        self._validation_pool_spec: List[Dict[str, Any]] = []
        self._validation_pool_context: Dict[str, Any] = {}
        self._validation_results: Dict[str, Dict[str, Any]] = {}
        self._validation_selection: Optional[Dict[str, Any]] = None
        self._evaluation_ledger: List[Dict[str, Any]] = []
        self._split_manifests: Dict[str, Dict[str, Any]] = {}
        self._secondary_test_results: Dict[str, Dict[str, Any]] = {}
        self.final_run_outcome: Optional[Dict[str, Any]] = None

        # Durable state for the one locked primary-test evaluation. ``started``
        # is checkpointed before execution and ``completed`` with the full
        # result afterward, preventing resume from silently evaluating it twice.
        self._locked_test_algorithm_id: Optional[str] = None
        self._locked_test_state: Optional[str] = None
        self._locked_test_results: Optional[Dict[str, Any]] = None
        
        # Detect and configure device for embeddings and similarity computations
        if config.embedding_device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            print(f"[Device] Auto-detected: {self.device} ({device_name})")
        elif config.embedding_device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but not available. Set embedding_device='auto' or 'cpu'")
            self.device = torch.device("cuda")
            print(f"[Device] Using: {self.device} ({torch.cuda.get_device_name(0)})")
        else:
            self.device = torch.device("cpu")
            print(f"[Device] Using: CPU")
        
        # Initialize embedding system
        embedding_config = EmbeddingConfig(
            text_model=config.text_embedding_model,
            text_device=str(self.device),  # Use detected device for embeddings
            # Concatenation mode separator
            concatenation_separator=getattr(config, 'concatenation_separator', '\n\n---\n\n'),
        )
        self.embedding_system = AlgorithmEmbeddingSystem(embedding_config)
        
        # Get problem config
        self.problem_config = PROBLEM_REGISTRY.get(config.problem_type)
        if not self.problem_config:
            raise ValueError(f"Unknown problem type: {config.problem_type}")
        
        # Initialize persistent evaluator (reuses process pool for efficiency).
        # PersistentEvaluator reads instance/timeout/worker fields directly from ATLAS_config.
        self.persistent_evaluator = PersistentEvaluator(config)
        
        # Store instances reference for logging (evaluator has cached instances)
        if config.problem_type == "FSS":
            self.instances = self.persistent_evaluator.fss_instances_cache
        elif config.problem_type == "CVRP":
            self.instances = self.persistent_evaluator.cvrp_instances_cache
        elif config.problem_type == "CVRPTW":
            self.instances = self.persistent_evaluator.cvrptw_instances_cache
        elif config.problem_type == "QAP":
            self.instances = self.persistent_evaluator.qap_instances_cache
        else:
            raise ValueError(f"Unsupported problem type: {config.problem_type}")

        # Set random seeds for search reproducibility AFTER instance generation
        # This ensures ATLAS operators (selection, refinement) use consistent random stream
        if config.seed is not None:
            random.seed(config.seed)
            np.random.seed(config.seed)
            print(f"[Configuration] Random seed set to {config.seed} for search reproducibility")
        
        # Create log directory
        os.makedirs(config.log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Build run folder name with optional user tag
        if config.run_tag:
            run_folder_name = f"atlas_{config.problem_type}_{config.run_tag}_{timestamp}"
        else:
            run_folder_name = f"atlas_{config.problem_type}_{timestamp}"
        self.run_dir = os.path.join(config.log_dir, run_folder_name)
        os.makedirs(self.run_dir, exist_ok=True)
        # Algorithm repository export folder
        base_repo = "Algorithm_repository"
        self.json_export_folder = os.path.join(base_repo, config.problem_type)
        os.makedirs(self.json_export_folder, exist_ok=True)
        # Initialize per-run logs and tracking artifacts
        self.run_log_file = os.path.join(self.run_dir, f"atlas_run.log")
        self.llm_calls_file = os.path.join(self.run_dir, "llm_calls.jsonl")
        self.best_log_file = os.path.join(self.run_dir, f"atlas_best.log")  # legacy attr; not used
        self.best_per_iteration = []
        # Initialize logs only if enabled
        if self.config.save_run_logs:
            self._init_run_logs()
        if self.config.log_reasoning_summary:
            print(
                "[DIAGNOSTIC MODE] Reasoning logging is enabled. This run is "
                "for debugging/education and its results must not be reported."
            )
        if getattr(self.config, 'verbose', 0) >= 1:
            print(f"  Run directory: {self.run_dir}")

        # Initialize Final Archive Repository directories for post-run persistence
        try:
            self.final_archive_repo_root = os.path.join("./Final_archive_repository", config.problem_type)
            # Use run folder name to keep archive grouped per run
            run_folder_name = os.path.basename(self.run_dir.rstrip(os.sep))
            self.final_archive_run_dir = os.path.join(self.final_archive_repo_root, run_folder_name)
            os.makedirs(self.final_archive_run_dir, exist_ok=True)
            # Sibling folder for representative algorithms (subset of final archive)
            self.final_archive_reps_root = os.path.join("./Final_archive_representatives", config.problem_type)
            self.final_archive_reps_run_dir = os.path.join(self.final_archive_reps_root, run_folder_name)
            os.makedirs(self.final_archive_reps_run_dir, exist_ok=True)
        except Exception as _e:
            # Non-fatal: export can recreate later
            if self.config.verbose:
                print(f"[FinalArchive] Warning creating directories: {_e}")

    def _next_algorithm_number(self) -> int:
        """Return a monotonically increasing algorithm number for prompt labeling.

        Increments the global counter and returns the new value. Count includes
        all generation attempts (create, improve/tune/simplify/repair, combine/diverge), so it
        reflects the total number of LLM generations attempted so far.
        """
        self.algorithm_generation_counter += 1
        return self.algorithm_generation_counter
    
    def _increment_llm_call_count(self) -> int:
        """Increment and return the LLM-call attempt counter.

        Called each time an LLM operator is invoked (including attempts
        that fail before reaching evaluation).
        """
        self.llm_call_count += 1
        return self.llm_call_count

    def _record_llm_call(self, objective_value: float) -> None:
        """Record one evaluated algorithm against the budget.

        Called after EVERY algorithm that reached the evaluator (success or
        valid evaluation failure). Use ``objective_value=float('inf')`` for
        failed evaluations.

        Updates:
        - evaluated_alg_count: Incremented by 1
        - best_obj_val_so_far: Updated if objective_value is better (lower)
        - convergence_history: Appends (evaluated_alg_count, best_obj_val_so_far)
        """
        self.evaluated_alg_count += 1

        # Update best objective_value (minimization: lower is better)
        if objective_value is not None and objective_value < self.best_obj_val_so_far:
            self.best_obj_val_so_far = objective_value

        # Record convergence point
        self.convergence_history.append((self.evaluated_alg_count, self.best_obj_val_so_far))

    def _check_llm_budget_exceeded(self) -> bool:
        """Check whether the configured search budget has been exhausted.

        Honours ``self.config.termination_criterion``:
          - "evaluations": True when ``evaluated_alg_count >= max_evaluated_alg``.
          - "tokens":      True when the global token tracker's ``total_tokens``
                           (input + output, summed across all completed API
                           calls) >= ``max_total_tokens``. Only meaningful for
                           OpenAI / Azure providers; for other providers the
                           tracker stays at zero and this check never fires.

        On the first call that reports the token budget exceeded, a one-shot
        diagnostic line is printed so the operator knows WHY the run is being
        stopped (the per-site ``[BUDGET EXCEEDED]`` prints at call sites still
        show the evaluation counter, which is useful additional context).
        """
        criterion = getattr(self.config, "termination_criterion", "evaluations")
        if criterion == "tokens":
            total = get_token_tracker().get_summary()['total_tokens']
            cap = getattr(self.config, "max_total_tokens", 0) or 0
            exceeded = cap > 0 and total >= cap
            if exceeded and not getattr(self, "_token_budget_announced", False):
                print(
                    f"\n  [TOKEN BUDGET EXCEEDED] total_tokens={total:,} >= "
                    f"max_total_tokens={cap:,} -- search will terminate."
                )
                self._token_budget_announced = True
            return exceeded
        # Default: evaluations criterion.
        return self.evaluated_alg_count >= self.config.max_evaluated_alg

    def _set_tracking_metadata(self, ind: CandidateAlgorithm) -> None:
        """Stamp tracking metadata onto a CandidateAlgorithm.

        Sets:
        - llm_call_count: LLM-call attempt index when this algorithm was created
        - run_number:     Current run number (1-indexed, None for single runs)
        - iteration:      Current iteration (already set during CandidateAlgorithm creation)
        """
        ind.llm_call_count = self.llm_call_count
        ind.run_number = self.run_number

    def _format_tracking_info(self, ind: CandidateAlgorithm = None) -> str:
        """Format the bracketed tracking header for console output.

        Example::

            [run 1/3, Iteration: 0, LLM Call 5, Evaluated Algorithm 3/100]

        - Iteration:          search iteration index (0 during initialization)
        - LLM Call:           every LLM generation attempt (includes failures)
        - Evaluated Algorithm: count toward the budget (config.max_evaluated_alg)

        If ``ind`` is provided, the Iteration and LLM Call values are taken
        from the candidate's stamped attributes (so the displayed numbers
        match the algorithm being reported); otherwise the live counters are
        used.
        """
        run_num = getattr(ind, 'run_number', self.run_number) if ind else self.run_number
        llm_call = getattr(ind, 'llm_call_count', self.llm_call_count) if ind else self.llm_call_count
        iteration = getattr(ind, 'iteration', self.iteration) if ind else self.iteration

        if run_num is not None and self.total_runs is not None:
            run_str = f"run {run_num}/{self.total_runs}"
        elif run_num is not None:
            run_str = f"run {run_num}"
        else:
            run_str = "run -"

        # Append the active termination-criterion progress so the operator can
        # see how close the run is to stopping. With "evaluations" we show the
        # eval count vs. cap; with "tokens" we additionally show the token cap.
        criterion = getattr(self.config, "termination_criterion", "evaluations")
        eval_str = f"Evaluated Algorithm {self.evaluated_alg_count}/{self.config.max_evaluated_alg}"
        if criterion == "tokens":
            total = get_token_tracker().get_summary()['total_tokens']
            cap = getattr(self.config, "max_total_tokens", 0) or 0
            eval_str = (
                f"Evaluated Algorithm {self.evaluated_alg_count}, "
                f"tokens {total:,}/{cap:,}"
            )
        return f"[{run_str}, Iteration: {iteration}, LLM Call {llm_call}, {eval_str}]"

    def _format_token_info(self) -> str:
        """Format token usage info for console output (OpenAI/Azure only).
        
        Returns string like: " | tokens: 150/300" (input/output)
        Returns empty string if not using OpenAI or Azure.
        """
        if self.config.api_provider.lower() not in ("openai", "azure"):
            return ""
        
        tracker = get_token_tracker()
        input_tok, output_tok = tracker.get_last_call_tokens()
        total = tracker.get_summary()['total_tokens']
        reasoning_tok, _ = tracker.get_last_reasoning()

        if input_tok > 0 or output_tok > 0:
            # Reasoning tokens are a subset of output_tok, shown for context.
            reasoning_str = f", reasoning {reasoning_tok:,}" if reasoning_tok else ""
            return f" | tokens: {input_tok}/{output_tok}{reasoning_str} (total: {total:,})"
        return ""

    def _capture_reasoning(self, operator: str):
        """Capture the reasoning context of the LLM call that just returned.

        Reads the last-call reasoning off the global token tracker and stores it
        for ``log_algorithm_generation``.  This last-call handoff is only well
        defined because ATLAS issues LLM calls strictly sequentially; it would
        need per-call plumbing under concurrent generation.

        When diagnostics are enabled, the full provider-returned text goes to
        ``atlas_run.log``. The console echo is truncated and only happens at
        high verbosity (``verbose >= 2``).

        Args:
            operator: Operator label for the console header (e.g. "improve").
        """
        tracker = get_token_tracker()
        tokens, summary = tracker.get_last_reasoning()
        self.last_reasoning_tokens = tokens
        if not getattr(self.config, 'log_reasoning_summary', False):
            self.last_reasoning_summary = None
            return
        self.last_reasoning_summary = summary
        if self.config.verbose < 2:
            return
        if not self.last_reasoning_summary and self.last_reasoning_tokens is None:
            return

        max_chars = REASONING_CONSOLE_MAX_CHARS
        summary = self.last_reasoning_summary or "(no summary returned by provider)"
        shown = summary
        if max_chars > 0 and len(summary) > max_chars:
            shown = (
                f"{summary[:max_chars]}\n"
                f"[truncated: {max_chars}/{len(summary)} chars - full text in atlas_run.log]"
            )

        print(f"\n{'='*80}")
        print(f"REASONING DIAGNOSTIC ({operator.upper()})")
        print(f"{'='*80}")
        if self.last_reasoning_tokens is not None:
            print(f"Reasoning tokens: {self.last_reasoning_tokens:,}")
        print(shown)
        print(f"{'='*80}\n")

    def _finalize_evaluation(
        self,
        ind: CandidateAlgorithm,
        operator: str,
        indent: str = "    ",
        success_prefix: str = "[SUCCESS] Generated:",
        failure_prefix: str = "[FAILED]",
    ) -> bool:
        """Log an evaluated algorithm and print its tracking-info + status block.

        Increments ``evaluated_alg_count`` exactly once and prints the
        ``[run X/Y, Iteration N, LLM Call M, Evaluated Algorithm K/MAX]``
        header followed by either a success or failure line. The displayed
        K reflects the post-increment count for ``ind``.

        Args:
            ind: The evaluated CandidateAlgorithm (objective_value already set,
                ``float('inf')`` indicates failure).
            operator: Operator label for logging (e.g. ``"create"``,
                ``"diverge"``, ``"combine"``, ``"improve"``, ``"repair"``).
            indent: Leading whitespace applied to both printed lines.
            success_prefix: Prefix for the success status line.
            failure_prefix: Prefix for the failure status line.

        Returns:
            True if the evaluation was successful (objective_value finite),
            False otherwise.
        """
        # Log first so the tracking-info shows the post-increment eval count
        self._log_algorithm_generation(ind, operator)
        success = (
            ind.objective_value is not None
            and ind.objective_value != float('inf')
        )
        if self._last_llm_call_id is not None:
            self._append_llm_diagnostic({
                "schema_version": 1,
                "event": "candidate_evaluated",
                "timestamp_utc": datetime.utcnow().isoformat() + "Z",
                "call_id": self._last_llm_call_id,
                "operator": operator,
                "candidate_id": ind.get_id(),
                "candidate_name": ind.algorithm_name,
                "evaluation_success": success,
                "objective_value": (
                    float(ind.objective_value) if success else None
                ),
                "evaluation_error": (
                    None if success else getattr(ind, "error_message", None)
                ),
            })
            self._last_llm_call_id = None
        print(f"{indent}{self._format_tracking_info(ind)}")
        if success:
            print(
                f"{indent}{success_prefix} {ind.algorithm_name} "
                f"(Objective Value: {ind.objective_value:.4f})\n"
            )
        else:
            err = getattr(ind, 'error_message', None) or "Unknown error"
            print(f"{indent}{failure_prefix} {err}\n")
        # Universal export: every successfully evaluated algorithm is
        # persisted to Algorithm_repository exactly once. Guarded by
        # ind._exported to prevent duplicate writes when callers also
        # invoke the export explicitly (e.g. evaluate_active_set,
        # initial create/repair sites).
        if success and getattr(self.config, 'export_algorithm_repository', True) \
                and not getattr(ind, '_exported', False):
            try:
                self._export_algorithm_to_json(ind, operator, None)
                ind._exported = True
            except Exception as _e:
                if self.config.verbose:
                    print(f"[Export] Skipped export for {ind.algorithm_name}: {_e}")
        return success

    def _init_run_logs(self):
        """Create initial run logs with configuration headers."""
        try:
            from datetime import datetime as _dt
            config_text = json.dumps({
                "problem_settings": self._get_problem_settings(),
                "atlas_configuration": self._get_atlas_configuration(),
            }, indent=2)
            start_line = f"Started: {_dt.now().strftime('%d%m%Y_%H%M%S')}\n"
            header = "="*80 + "\n" + "ATLAS RUN LOG\n" + start_line + "="*80 + "\n\n"
            if self.config.save_run_logs:
                with open(self.run_log_file, 'w', encoding='utf-8') as f:
                    f.write(header)
                    f.write(config_text)
                    f.write("\n" + "="*80 + "\n\n")
        except Exception as e:
            print(f"[Logs] Warning: could not initialize run logs: {e}")

    def _append_best_log(self, best_candidate: CandidateAlgorithm):
        """No-op stub kept for backwards compatibility (atlas_best.log retired)."""
        return

    def _save_convergence_artifacts(self):
        """Save CSV/JSON convergence data and convergence plots in run folder.
        
        Saves:
        - convergence_by_evaluated_alg.csv: Evaluated-algorithm number vs best-so-far objective_value (training set)
        - convergence_by_evaluated_alg.pdf: Primary convergence plot (x=evaluated algorithms)
        - convergence_by_iteration.csv: Per-iteration best record (training set)
        - archive_size_per_iteration.csv: Archive size per iteration
        - convergence_data.json: Combined data and metadata
        """
        import csv
        from datetime import datetime as _dt
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        try:
            save_data = getattr(self.config, 'save_convergence_data', True)
            if not save_data:
                return
            
            # ===== PRIMARY: evaluated-algorithm convergence =====
            # CSV: evaluated algorithm count vs best-so-far objective_value
            if save_data and self.convergence_history:
                conv_path = os.path.join(self.run_dir, 'convergence_by_evaluated_alg.csv')
                with open(conv_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['Evaluated_Algorithm', 'Best_Objective_Value_So_Far'])
                    for llm_call, best_obj in self.convergence_history:
                        v = None if best_obj is None or best_obj == float('inf') else float(best_obj)
                        writer.writerow([llm_call, v])
            
            # Per-iteration data
            # CSV: best objective_value per iteration
            if save_data and self.best_obj_val_history:
                bf_path = os.path.join(self.run_dir, 'convergence_by_iteration.csv')
                with open(bf_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['Iteration', 'Best_Training_Objective_Value'])
                    for i, val in enumerate(self.best_obj_val_history):
                        v = None if val is None or val == float('inf') else float(val)
                        writer.writerow([i, v])

            # CSV: archive size per iteration
            if save_data and self.archive_size_history:
                as_path = os.path.join(self.run_dir, 'archive_size_per_iteration.csv')
                with open(as_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['Iteration', 'Archive_Size'])
                    for i, val in enumerate(self.archive_size_history):
                        writer.writerow([i, int(val)])

            # JSON: combined convergence data and metadata
            if save_data:
                combined = {
                    'metadata': {
                        'timestamp': _dt.now().strftime('%Y%m%d_%H%M%S'),
                        'problem_type': self.config.problem_type,
                        'total_evaluated_alg': self.evaluated_alg_count,
                        'total_iterations': self.iteration,
                        'final_best_obj_val': None if not self.archive.get_best() or self.archive.get_best().objective_value == float('inf') else float(self.archive.get_best().objective_value),
                        'final_best_algorithm': self.archive.get_best().algorithm_name if self.archive.get_best() else None,
                        'problem_settings': self._get_problem_settings(),
                        'atlas_configuration': self._get_atlas_configuration(),
                    },
                    # Primary: evaluated-algorithm convergence history
                    'convergence_history': [
                        {'evaluated_alg': c, 'best_obj': None if f == float('inf') else float(f)}
                        for c, f in self.convergence_history
                    ],
                    # Per-iteration history
                    'best_obj_val_history': [None if v is None or v == float('inf') else float(v) for v in self.best_obj_val_history],
                    'archive_size_history': [int(v) for v in self.archive_size_history],
                }
                with open(os.path.join(self.run_dir, 'convergence_data.json'), 'w', encoding='utf-8') as f:
                    json.dump(combined, f, indent=2)

            # JSON: details for best per iteration (if tracked)
            if save_data and self.best_per_iteration:
                gen_details = []
                for gen_idx, ind in enumerate(self.best_per_iteration):
                    if ind is None:
                        continue
                    item = {
                        'iteration': gen_idx,
                        'algorithm_id': ind.get_id(),
                        'algorithm_name': ind.algorithm_name,
                        'description': getattr(ind, 'description', ''),
                        'generated_by': getattr(ind, 'operation', None),
                        'avg_training_cost': None if getattr(ind, 'avg_cost', None) in (None, float('inf')) else float(ind.avg_cost),
                        'std_training_cost': None if getattr(ind, 'std_cost', None) in (None, float('inf')) else float(ind.std_cost),
                    }
                    gen_details.append(item)
                with open(os.path.join(self.run_dir, 'best_per_iteration.json'), 'w', encoding='utf-8') as f:
                    json.dump(gen_details, f, indent=2)

            # NOTE: Standalone per-axis PDFs are intentionally not written here.
            # They are produced as panels of plots.pdf by plot_results() to
            # avoid duplicate artifacts.
        except Exception as e:
            print(f"[Logs] Warning: could not save convergence artifacts: {e}")

    def _log_algorithm_generation(self, candidate: CandidateAlgorithm, operator: str):
        """Log algorithm generation to timeline for Excel/CSV export.
        
        Also records the LLM call for convergence tracking (objective_value evaluation based).
        
        Args:
            candidate: The generated algorithm
            operator: Operator type (create, diverge, combine, repair, improve, tune, simplify)
        """
        from datetime import datetime
        
        # Record LLM call for convergence tracking
        # Failed algorithms (objective_value=inf) still count as LLM calls
        objective_value = candidate.objective_value if candidate.objective_value is not None else float('inf')
        self._record_llm_call(objective_value)
        
        self.algorithm_generation_log.append({
            'iteration': self.iteration,
            'evaluated_alg': self.evaluated_alg_count,  # Add Evaluated-Algorithm number for tracking
            'algorithm_id': candidate.get_id(),
            'algorithm_name': candidate.algorithm_name,
            'objective_value': float(candidate.objective_value) if candidate.objective_value is not None and candidate.objective_value != float('inf') else None,
            'operator': operator,
            'timestamp': datetime.now().strftime('%d%m%Y_%H%M%S')
        })
        
        # Also log to run log file with full details if prompt is available
        if self.last_generation_prompt is not None and getattr(self.config, 'save_run_logs', True):
            success = candidate.objective_value is not None and candidate.objective_value != float('inf')
            error = candidate.error_message if not success else None
            references = None
            if hasattr(candidate, 'reference_ids') and candidate.reference_ids:
                # Try to find reference algorithms from the archive
                references = []
                for pid in candidate.reference_ids:
                    # Search in archive
                    for arch_ind in self.archive.algorithms:
                        if arch_ind.get_id() == pid:
                            references.append(arch_ind)
                            break
            self.log_algorithm_generation(
                operator, candidate, success, error=error,
                prompt=self.last_generation_prompt,
                references=references,
                evaluation_results=self.last_evaluation_results,
                reasoning_summary=self.last_reasoning_summary,
                reasoning_tokens=self.last_reasoning_tokens
            )
            # Clear stored prompts
            self.last_generation_prompt = None
            self.last_evaluation_results = None
            self.last_reasoning_summary = None
            self.last_reasoning_tokens = None
    
    def _log_to_file(self, message: str):
        """Write message to main run log file.
        
        Args:
            message: Text to write to log
        """
        try:
            if getattr(self.config, 'save_run_logs', True):
                with open(self.run_log_file, 'a', encoding='utf-8') as f:
                    f.write(f"{message}\n")
        except Exception as e:
            if self.config.verbose >= 2:
                print(f"Warning: Could not write to log: {e}")

    def _append_llm_diagnostic(self, record: Dict[str, Any]) -> None:
        """Append one application-level invocation event to the JSONL ledger.

        The ledger is enabled only with ``log_reasoning_summary=True``. Unlike
        ``atlas_run.log``, it is never truncated during checkpoint recovery: a
        started application-level invocation without a terminal event honestly
        records a call whose outcome became unknown when the process stopped.
        """
        if not getattr(self.config, "log_reasoning_summary", False):
            return
        if not getattr(self.config, "save_run_logs", True):
            return

        payload = {
            "run_id": os.path.basename(self.run_dir.rstrip(os.sep)),
            "execution_id": self._diagnostic_execution_id,
            "iteration": self.iteration,
            "logical_llm_call": self.llm_call_count,
            "evaluated_algorithm_count": self.evaluated_alg_count,
        }
        payload.update(record)

        # Association state follows the application event, not filesystem
        # success. Otherwise a transient write failure could leave a stale call
        # ID and attach the next evaluated candidate to the wrong request.
        event = record.get("event")
        if event == "call_started" and record.get("api_attempt") == 1:
            self._last_llm_call_id = None
        elif event == "call_completed":
            self._last_llm_call_id = record.get("call_id")

        try:
            with open(self.llm_calls_file, "a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(payload, ensure_ascii=False, default=str) + "\n"
                )
                handle.flush()
                os.fsync(handle.fileno())
        except Exception as error:
            if not self._diagnostic_log_warning_emitted:
                print(f"[Diagnostics] Warning: could not write llm_calls.jsonl: {error}")
                self._diagnostic_log_warning_emitted = True
            return
    
    def log_algorithm_generation(self, algorithm_type: str, candidate: CandidateAlgorithm,
                               success: bool, error: str = None, prompt: str = None,
                               references: List[CandidateAlgorithm] = None, evaluation_results: Dict = None,
                               reasoning_summary: str = None, reasoning_tokens: int = None):
        """Log detailed information about algorithm generation to run log file.

        Args:
            algorithm_type: Type of generation (create, diverge, combine, repair, improve, tune, simplify)
            candidate: The generated candidate
            success: Whether generation was successful
            error: Error message summary (if failed)
            prompt: The prompt used for generation
            references: Reference algorithms (for combine/diverge) or reference algorithm (for improve/tune/simplify/repair)
            evaluation_results: Full evaluation result dict including instance_errors
            reasoning_summary: Provider-returned reasoning diagnostic, logged in
                full between the input prompt and generated algorithm. It is
                never used in search or selection.
            reasoning_tokens: Reasoning tokens consumed by the call, when reported
        """
        import time
        from datetime import datetime
        
        timestamp = datetime.now().strftime('%d%m%Y_%H%M%S')
        algo_id = candidate.get_id() if candidate else f"FAILED_{int(time.time() * 1000000) % 100000}"
        
        log_msg = f"\n{'='*60}\n"
        log_msg += f"ALGORITHM GENERATION - {algorithm_type.upper()}\n"
        log_msg += f"Timestamp: {timestamp}\n"
        log_msg += f"Algorithm ID: {algo_id}\n"
        log_msg += f"Iteration: {self.iteration}\n"
        log_msg += f"Success: {success}\n"
        
        # Add reference information for multi-reference operators (show context before prompt)
        if algorithm_type in ["diverge", "combine"] and references:
            for i, reference in enumerate(references, 1):
                if reference:
                    reference_objective_str = f"{reference.objective_value:.4f}" if reference.objective_value is not None and reference.objective_value < float("inf") else "N/A"
                    log_msg += f"\nREFERENCE {i}: {reference.get_id()} - {reference.algorithm_name}\n"
                    log_msg += f"  Objective Value: {reference_objective_str}\n"
        
        # Log the prompt first (INPUT to LLM)
        if prompt:
            log_msg += f"\n{'='*60}\n"
            log_msg += f"INPUT PROMPT:\n"
            log_msg += f"{'-'*60}\n"
            log_msg += f"{prompt}\n"
            log_msg += f"{'-'*60}\n"

        # Then the reasoning context, so each record reads input -> reasoning ->
        # output in causal order.  Logged in full here; the console echo is the
        # truncated one.
        if (
            getattr(self.config, "log_reasoning_summary", False)
            and (reasoning_summary or reasoning_tokens is not None)
        ):
            log_msg += f"\n{'='*60}\n"
            log_msg += "REASONING DIAGNOSTIC (provider-returned):\n"
            log_msg += f"{'-'*60}\n"
            if reasoning_tokens is not None:
                log_msg += f"Reasoning tokens: {reasoning_tokens:,}\n"
            log_msg += f"{reasoning_summary}\n" if reasoning_summary else "(no summary returned by provider)\n"
            log_msg += f"{'-'*60}\n"

        # Then log the generated algorithm (OUTPUT from LLM)
        if candidate:
            log_msg += f"\n{'='*60}\n"
            log_msg += f"GENERATED ALGORITHM:\n"
            log_msg += f"{'-'*60}\n"
            log_msg += f"Name: {candidate.algorithm_name}\n"
            log_msg += f"Description: {candidate.description}\n"
            if candidate.objective_value is not None:
                objective_str = f"{candidate.objective_value:.4f}" if candidate.objective_value < float("inf") else "inf"
                avg_cost_str = f"{candidate.avg_cost:.4f}" if candidate.avg_cost is not None and candidate.avg_cost < float("inf") else "N/A"
                std_cost_str = f"{candidate.std_cost:.4f}" if candidate.std_cost is not None and candidate.std_cost < float("inf") else "N/A"
                
                log_msg += f"Objective Value: {objective_str}\n"
                log_msg += f"Avg Cost: {avg_cost_str}\n"
                log_msg += f"Std Cost: {std_cost_str}\n"
                log_msg += f"Valid Instances: {candidate.valid_instances}\n"
        
        if error:
            log_msg += f"\nERROR: {error}\n"
        
        # CRITICAL: Log code for BOTH successful AND failed algorithms
        # This is essential for debugging failures and improving prompts
        if candidate and candidate.python_code:
            log_msg += f"\nCode:\n{candidate.python_code}\n"
            log_msg += f"{'-'*60}\n"
        
        # Log evaluation results
        if evaluation_results and success:
            total_instances = evaluation_results.get("total_attempted", 0)
            valid_instances = evaluation_results.get("instances", 0)
            if total_instances > valid_instances:
                failed_count = total_instances - valid_instances
                log_msg += f"\nWARNING - PARTIAL SUCCESS: {valid_instances}/{total_instances} instances succeeded\n"
                log_msg += f"  ({failed_count} instances failed - see details below)\n"
        
        # Log instance-level errors if available
        if evaluation_results and "instance_errors" in evaluation_results:
            instance_errors = evaluation_results["instance_errors"]
            if instance_errors:
                log_msg += f"\nINSTANCE-LEVEL ERRORS ({len(instance_errors)} instances failed):\n"
                log_msg += f"{'-'*40}\n"
                
                for idx, err_info in sorted(instance_errors.items()):
                    log_msg += f"\nInstance {idx}:\n"
                    log_msg += f"  Error: {err_info.get('error', 'Unknown')}\n"
                    if err_info.get('traceback'):
                        log_msg += f"  Traceback:\n"
                        # Indent each line of traceback for readability
                        for line in err_info['traceback'].split('\n'):
                            if line.strip():  # Skip empty lines
                                log_msg += f"    {line}\n"
                
                log_msg += f"{'-'*40}\n"
        
        self._log_to_file(log_msg)

    def _export_algorithm_to_json(self, candidate: CandidateAlgorithm, algorithm_type: str, references: Optional[List[CandidateAlgorithm]] = None):
        """Export candidate algorithm JSON using the same schema as the Base framework.
        Note: framework_name is "ATLAS"; fields and nesting mirror the base structure.
        """
        try:
            import json
            from datetime import datetime as _dt

            # Match base structure: problem_settings + atlas_configuration helpers
            problem_settings = self._get_problem_settings()
            atlas_cfg = self._get_atlas_configuration()

            data = {
                "algorithm_id": candidate.get_id(),
                "algorithm_name": candidate.algorithm_name,
                "description": getattr(candidate, "description", ""),
                "python_code": candidate.python_code,
                "framework_name": "ATLAS",
                "llm_model": getattr(self.config, "model", None),
                "problem_name": self.config.problem_type,
                "generated_by": getattr(candidate, "operation", None) or algorithm_type,
                "iteration": getattr(self, "iteration", getattr(candidate, "iteration", 0)),
                "objective_metrics": {
                    "avg_cost": float(getattr(candidate, "avg_cost", None)) if getattr(candidate, "avg_cost", None) not in (None, float('inf')) else None,
                    "std_cost": float(getattr(candidate, "std_cost", None)) if getattr(candidate, "std_cost", None) not in (None, float('inf')) else None,
                },
                "problem_settings": problem_settings,
                "atlas_configuration": atlas_cfg,
                "timestamp": _dt.now().strftime('%d%m%Y_%H%M%S'),
                "reference_ids": [p.get_id() for p in references] if references else []
            }

            # Fall back to candidate.reference_ids when explicit references
            # are not provided (e.g. when called from _finalize_evaluation).
            if not references and getattr(candidate, 'reference_ids', None):
                data['reference_ids'] = list(candidate.reference_ids)

            dt_str = _dt.now().strftime('%Y%m%d_%H%M%S')
            alg_id = candidate.get_id()
            safe_name = "".join(c for c in candidate.algorithm_name if c.isalnum() or c in (' ', '-', '_')).strip()
            safe_name = safe_name.replace(' ', '_')[:50]
            out_path = os.path.join(self.json_export_folder, f"{dt_str}_{alg_id}_{safe_name}.json")

            with open(out_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            # Mark the candidate as exported so _finalize_evaluation does
            # not write a duplicate file when it processes the same instance.
            try:
                candidate._exported = True
            except Exception:
                pass
        except Exception as e:
            print(f"Warning: Could not export algorithm to JSON: {e}")

    def _export_final_archive_repository(self):
        """Persist the final archive snapshot for the current run.

        Output structure:
          Final_archive_repository/<ProblemType>/<run_id>/
            - archive_index.json     (run-level metadata + config + item list)
            - <algorithm_id>.json    (one per archive algorithm: name, code,
                                      description, references, training metrics)
        """
        try:
            if not getattr(self.config, 'export_final_archive_repository', True):
                return
            import json
            from datetime import datetime as _dt
            # Ensure directory exists
            os.makedirs(self.final_archive_run_dir, exist_ok=True)

            candidates = list(self.archive)
            if not candidates:
                print("[FinalArchive] No algorithms in archive to export")
                return

            # Build run-level index with configuration snapshots
            problem_settings = self._get_problem_settings()
            atlas_cfg = self._get_atlas_configuration()

            index = {
                "framework_name": "ATLAS",
                "problem_name": self.config.problem_type,
                "timestamp": _dt.now().strftime('%d%m%Y_%H%M%S'),
                "run_dir": self.run_dir,
                "n_algorithms": len(candidates),
                "problem_settings": problem_settings,
                "atlas_configuration": atlas_cfg,
                "items": []
            }

            # Export per-algorithm files (slim: no embedding, no redundant fields)
            for ind in candidates:
                try:
                    uid = ind.get_id()
                    fname = f"{uid}.json"
                    fpath = os.path.join(self.final_archive_run_dir, fname)

                    avg_cost = getattr(ind, "avg_cost", None)
                    std_cost = getattr(ind, "std_cost", None)
                    avg_cost = float(avg_cost) if avg_cost not in (None, float('inf')) else None
                    std_cost = float(std_cost) if std_cost not in (None, float('inf')) else None

                    item = {
                        "algorithm_id": uid,
                        "algorithm_name": ind.algorithm_name,
                        "description": getattr(ind, "description", ""),
                        "python_code": ind.python_code,
                        "iteration": getattr(ind, "iteration", 0),
                        "generated_by": getattr(ind, "operation", None),
                        "reference_ids": getattr(ind, "reference_ids", []),
                        "avg_cost": avg_cost,
                        "std_cost": std_cost,
                        "timestamp": _dt.now().strftime('%d%m%Y_%H%M%S'),
                    }

                    with open(fpath, 'w', encoding='utf-8') as f:
                        json.dump(item, f, indent=2)

                    index["items"].append({
                        "algorithm_id": uid,
                        "file": fname,
                        "algorithm_name": ind.algorithm_name,
                        "avg_cost": avg_cost,
                        "std_cost": std_cost,
                    })
                except Exception as _e:
                    if self.config.verbose:
                        print(f"[FinalArchive] Skipped one item export: {_e}")

            # Write index file
            index_path = os.path.join(self.final_archive_run_dir, "archive_index.json")
            with open(index_path, 'w', encoding='utf-8') as f:
                json.dump(index, f, indent=2)
            print(f"[FinalArchive] Exported final archive: {index_path}")

        except Exception as e:
            print(f"[FinalArchive] Export error: {e}")

    def _get_problem_settings(self) -> dict:
        """Return ATLAS problem settings for logs and exported metadata."""
        settings = {
            "problem_type": self.config.problem_type,
            "initial_archive_size": getattr(self.config, "initial_archive_size", None),
            "max_evaluated_alg": getattr(self.config, "max_evaluated_alg", None),
            "timeout_per_instance": getattr(self.config, "timeout_per_instance", None),
            "training_seed": getattr(self.config, "training_seed", None),
            "validation_set_seed": getattr(self.config, "validation_set_seed", None),
            "validation_set_n_instances": getattr(
                self.config, "validation_set_n_instances", None
            ),
            "test_set_seed": getattr(self.config, "test_set_seed", None),
            "test_set_n_instances": getattr(
                self.config, "test_set_n_instances", None
            ),
            "evaluation_random_seed": getattr(
                self.config, "evaluation_random_seed", None
            ),
        }

        pt = self.config.problem_type
        if pt == "FSS":
            settings.update({
                "fss_n_jobs": self.config.fss_n_jobs,
                "fss_n_machines": self.config.fss_n_machines,
                "fss_n_instances": self.config.fss_n_instances,
            })
        elif pt == "CVRP":
            settings.update({
                "cvrp_n_customers": self.config.cvrp_n_customers,
                "cvrp_n_instances": self.config.cvrp_n_instances,
                "cvrp_capacity": getattr(self.config, "cvrp_capacity", None),
            })
        elif pt == "CVRPTW":
            settings.update({
                "cvrptw_n_customers": self.config.cvrptw_n_customers,
                "cvrptw_n_instances": self.config.cvrptw_n_instances,
                "cvrptw_capacity": getattr(self.config, "cvrptw_capacity", None),
            })
        elif pt == "QAP":
            settings.update({
                "qap_n_facilities": self.config.qap_n_facilities,
                "qap_n_instances": self.config.qap_n_instances,
            })
        return settings

    def _get_atlas_configuration(self) -> dict:
        """Provide a base-compatible config view from ATLAS settings"""
        ec = {
            "initial_archive_size": getattr(self.config, "initial_archive_size", None),
            "max_evaluated_alg": getattr(self.config, "max_evaluated_alg", None),
            "llm": {
                "provider": self.llm_profile["provider"],
                "model_or_deployment": self.llm_profile["model"],
                "configured_model_family": getattr(
                    self.config, "llm_model_family", None
                ),
                "resolved_model_family": self.llm_profile["model_family"],
                "requested_max_output_tokens": self.llm_profile[
                    "requested_max_output_tokens"
                ],
                "effective_max_output_tokens": self.llm_profile[
                    "effective_max_output_tokens"
                ],
                "reasoning_effort": self.llm_profile["reasoning_effort"],
                "reasoning_diagnostics": self.llm_profile[
                    "reasoning_diagnostics"
                ],
                "results_reportable": not self.llm_profile[
                    "reasoning_diagnostics"
                ],
            },
            "refinement_operators": {
                "improve_probability": getattr(self.config, "improve_prob", None),
                "tune_probability": getattr(self.config, "tune_prob", None),
                "simplify_probability": getattr(self.config, "simplify_prob", None),
                "force_on_best": True,
                "note": "Failed algorithms receive only repair operator",
            },
            "post_search_selection": {
                "enabled": getattr(
                    self.config, "validation_selection_enabled", True
                ),
                "pool": (
                    "final elite group union training-best representatives of "
                    "every final semantic cluster except the training-best "
                    "algorithm's cluster"
                ),
                "elite_neighbor_count": getattr(
                    self.config, "validation_elite_neighbors", 4
                ),
                "reference": "deterministic problem-specific reference solver",
                "metric": "mean per-instance relative deviation (percent)",
                "tie_tolerance_pp": getattr(
                    self.config, "validation_tie_tolerance_pp", None
                ),
                "validation_fail_fast": getattr(
                    self.config, "validation_fail_fast", False
                ),
                "evaluate_frozen_repertoire_on_test": getattr(
                    self.config, "evaluate_frozen_repertoire_on_test", False
                ),
            },
        }
        return ec

    def compute_and_store_embeddings(self, candidates: List[CandidateAlgorithm], force_recompute: bool = False):
        """Compute and cache the concatenated embedding on each CandidateAlgorithm.

        Args:
            candidates: A list of CandidateAlgorithm objects to process.
            force_recompute: If True, re-calculate embeddings even if they exist.
        """
        to_compute = []
        indices_to_update = []

        for i, ind in enumerate(candidates):
            if force_recompute or ind.embedding is None:
                to_compute.append({
                    "name": ind.algorithm_name,
                    "description": ind.description,
                    "code": ind.python_code,
                })
                indices_to_update.append(i)

        if to_compute:
            if self.config.verbose:
                print(f"[Embed] Computing embeddings for {len(to_compute)} candidates...")
            new_embeddings = [self.embedding_system.generate_embedding(alg) for alg in to_compute]
            for i, original_idx in enumerate(indices_to_update):
                candidates[original_idx].embedding = new_embeddings[i]

    def get_embeddings_from_candidates(self, candidates: List[CandidateAlgorithm]) -> np.ndarray:
        """Extract concatenated embeddings from a list of candidates.

        Assumes that `compute_and_store_embeddings` has already been called.

        Args:
            candidates: A list of CandidateAlgorithm objects.

        Returns:
            Embedding matrix of shape (n, dim) as a numpy array.
        """
        if not candidates:
            return np.empty((0, 0))

        # Get dimension from the first candidate that has an embedding
        dim = 0
        for ind in candidates:
            if ind.embedding is not None:
                dim = ind.embedding.shape[0]
                break

        # Fallback to a common dimension if no embedding is available (rare edge case)
        if dim == 0:
            dim = 1024

        embeddings = np.zeros((len(candidates), dim))
        for i, ind in enumerate(candidates):
            if ind.embedding is not None:
                embeddings[i] = ind.embedding
            # else: zero vector (neutral contribution)

        return embeddings

    def _classify_repair_error(self, candidate: CandidateAlgorithm) -> str:
        """Classify a failed candidate into a repair error class.

        Class priority (highest first): memory_limit > partial_failure > timeout
        > constraint_violation > runtime_error > unknown. Mirrors the branch
        order used by ``PromptBuilder.build_repair_prompt`` so per-class
        counters stay consistent with the prompt the LLM actually receives.
        """
        try:
            if bool(getattr(candidate, "is_memory_limit", False)):
                return "memory_limit"
            err_msg_raw = getattr(candidate, "error_message", None) or ""
            err_msg = err_msg_raw.lower()
            if "memoryerror" in err_msg:
                return "memory_limit"
            if bool(getattr(candidate, "is_partial_failure", False)):
                return "partial_failure"
            if bool(getattr(candidate, "is_timeout", False)):
                return "timeout"
            if "timeout" in err_msg or "timeouterror" in err_msg:
                return "timeout"

            constraint_keywords = (
                "exceeds capacity", "capacity constraint", "over capacity",
                "not all customers visited", "not all items packed",
                "missing jobs", "missing items", "missing customers",
                "visited multiple times", "appears in multiple bins",
                "duplicate", "appears multiple times",
                "not a valid permutation", "job sequence length",
                "invalid permutation", "sequence length",
                "constraint violation", "invalid solution",
                "feasibility", "infeasible",
                "out of range", "invalid index",
                "invalid customer", "invalid item",
            )
            if any(kw in err_msg for kw in constraint_keywords):
                return "constraint_violation"

            # Runtime errors: prompt checks for "Error:"/"Exception:"/"Traceback"
            # in the original-cased message.
            if any(tok in err_msg_raw for tok in ("Error:", "Exception:", "Traceback")):
                return "runtime_error"
            if err_msg:
                return "runtime_error"
            return "unknown"
        except Exception:
            return "unknown"

    def _record_repair_attempt(self, error_class: str) -> None:
        """Increment per-class attempts counter (creates bucket if missing)."""
        bucket = self.repair_stats_by_class.setdefault(
            error_class, {"attempts": 0, "successes": 0}
        )
        bucket["attempts"] += 1

    def _record_repair_success(self, error_class: str) -> None:
        """Increment per-class successes counter (creates bucket if missing)."""
        bucket = self.repair_stats_by_class.setdefault(
            error_class, {"attempts": 0, "successes": 0}
        )
        bucket["successes"] += 1

    def _build_repair_statistics(self) -> Dict[str, Any]:
        """Build a structured repair-statistics dict (per-run snapshot)."""
        attempts = int(self.repair_attempts)
        successes = int(self.repair_successes)
        failures = max(0, attempts - successes)
        success_rate = (successes / attempts) if attempts > 0 else None

        by_class: Dict[str, Dict[str, Any]] = {}
        for cls, bucket in self.repair_stats_by_class.items():
            a = int(bucket.get("attempts", 0))
            s = int(bucket.get("successes", 0))
            f = max(0, a - s)
            by_class[cls] = {
                "attempts": a,
                "successes": s,
                "failures": f,
                "success_rate": (s / a) if a > 0 else None,
            }

        return {
            "total": {
                "attempts": attempts,
                "successes": successes,
                "failures": failures,
                "success_rate": success_rate,
            },
            "by_class": by_class,
        }

    def _save_repair_statistics(self) -> None:
        """Write ``repair_statistics.json`` to ``self.run_dir``."""
        try:
            payload = self._build_repair_statistics()
            path = os.path.join(self.run_dir, "repair_statistics.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception as e:
            if getattr(self.config, "verbose", 0):
                print(f"[Repair] Warning: could not save repair_statistics.json: {e}")

    def _attempt_repair(self, failed_cand: CandidateAlgorithm) -> Optional[CandidateAlgorithm]:
        """Attempt a single Repair on a failed algorithm using the Base repair operator.

        Args:
            failed_cand: The failed CandidateAlgorithm (already has python_code and error info set)

        Returns:
            A repaired, successfully evaluated CandidateAlgorithm if repair succeeds; otherwise None.
        """
        
        # Track repair attempt
        self.repair_attempts += 1
        # Per-class attempt counter (classified at the moment repair is invoked)
        _repair_error_class = self._classify_repair_error(failed_cand)
        self._record_repair_attempt(_repair_error_class)
        # Increment operator count for tracking
        self._increment_llm_call_count()
        
        try:
            # Build error info object expected by Base repair operator
            error_info = {
                "error": getattr(failed_cand, "error_message", None) or "Unknown error",
                "traceback": getattr(failed_cand, "error_traceback", None),
                "is_timeout": bool(getattr(failed_cand, "is_timeout", False)),
                "is_memory_limit": bool(getattr(failed_cand, "is_memory_limit", False)),
                "memory_limit_mb": getattr(self.config, 'max_memory_per_worker_mb', 0),
            }

            # Timer: LLM generation for repair
            llm_start_time = time.time()
            algo, prompt = repair_algorithm(
                failed_cand,
                error_info,
                temperature=LLM_TEMPERATURE,
                problem_type=self.config.problem_type,
                llm_model=self.config.model,
                system_message=self.config.system_message,
                show_prompt=self.config.show_prompts,
                show_generated_algorithms=self.config.show_generated_algorithms,
                use_openai_priority=self.config.use_openai_priority,
                api_provider=self.config.api_provider,
                reasoning_effort=self.config.reasoning_effort,
                log_reasoning_summary=self.config.log_reasoning_summary,
                model_family=self.config.llm_model_family,
                max_output_tokens=self.config.max_output_tokens,
                diagnostic_sink=(
                    self._append_llm_diagnostic
                    if self.config.log_reasoning_summary else None
                ),
            )
            llm_time = time.time() - llm_start_time
            print(f"      [Repair] LLM time: {llm_time:.2f}s (temp={LLM_TEMPERATURE:.2f}){self._format_token_info()}")

            # Store prompt for logging
            self.last_generation_prompt = prompt
            self._capture_reasoning("repair")

            code = validate_code(algo.python_code, self.config.problem_type)
            repaired = CandidateAlgorithm(
                algorithm_name=algo.algorithm_name,
                description=algo.description,
                python_code=code,
                iteration=self.iteration,
                # Keep lineage of the original operation (single-reference: improve/tune/simplify/repair, multi-reference: combine/diverge)
                reference_ids=list(getattr(failed_cand, "reference_ids", []) or []),
            )
            # Tag as repair operation
            repaired.operation = "repair"
            # Set tracking metadata
            self._set_tracking_metadata(repaired)

            # Evaluate repaired algorithm
            results = self.persistent_evaluator.evaluate(repaired.python_code)
            self.last_evaluation_results = results
            if results.get("success") and results.get("instances", 0) > 0:
                repaired.objective_value = results.get("objective_value", float("inf"))
                repaired.avg_cost = results.get("avg", float("inf"))
                repaired.std_cost = results.get("std", 0.0)
                repaired.min_cost = results.get("min")
                repaired.max_cost = results.get("max")
                repaired.valid_instances = results.get("instances", 0)
                repaired.is_partial_failure = results.get("is_partial_failure", False)
                repaired.error_message = None
                repaired.error_traceback = None
                repaired.is_timeout = False
                repaired.is_memory_limit = False
                # Track successful repair
                self.repair_successes += 1
                self._record_repair_success(_repair_error_class)
                # Optional: export repaired algorithm
                if getattr(self.config, 'export_algorithm_repository', True):
                    try:
                        self._export_algorithm_to_json(repaired, "repair", None)
                    except Exception:
                        pass
                # Log + print repaired algorithm (success)
                self._finalize_evaluation(
                    repaired, "repair", indent="      ",
                    success_prefix="[REPAIR SUCCESS] Generated:",
                    failure_prefix="[REPAIR FAILED]",
                )
                return repaired
            else:
                # Repair failed - log + print with error
                repaired.error_message = results.get("error", "Repair evaluation failed")
                repaired.objective_value = float("inf")
                self._finalize_evaluation(
                    repaired, "repair", indent="      ",
                    success_prefix="[REPAIR SUCCESS] Generated:",
                    failure_prefix="[REPAIR FAILED]",
                )
                return None
        except Exception as _e:
            if self.config.verbose >= 2:
                print(f"      [Repair] Error attempting repair: {_e}")
            return None

    # =============================
    # Reference selection utilities
    # =============================
    def select_references(self, pool: List[CandidateAlgorithm], n_parents: int) -> List[CandidateAlgorithm]:
        """Uniform random reference selection without replacement (ATLAS strategy)."""
        if not pool:
            return []
        n = min(max(1, n_parents), len(pool))
        return random.sample(pool, n)

    def evaluate_active_set(self, candidates: List[CandidateAlgorithm]):
        """Evaluate objective_value of candidates using persistent evaluator"""
        print(f"Evaluating {len(candidates)} algorithms...")
        
        for idx, ind in enumerate(candidates, 1):
            # Use the persistent evaluator for batched algorithm assessment.
            results = self.persistent_evaluator.evaluate(ind.python_code)
            
            if results.get("success") and results.get("instances", 0) > 0:
                # SUCCESSFUL EVALUATION
                ind.objective_value = results.get("objective_value", float("inf"))
                ind.avg_cost = results.get("avg", float("inf"))
                ind.std_cost = results.get("std", 0.0)
                ind.min_cost = results.get("min")
                ind.max_cost = results.get("max")
                ind.valid_instances = results.get("instances", 0)
                
                # Store instance attempt tracking
                ind.total_instances_attempted = results.get("total_attempted", 0)
                ind.failed_instances_count = results.get("failed_instances", 0)
                ind.failure_breakdown = results.get("failure_breakdown", {})
                ind.is_partial_failure = results.get("is_partial_failure", False)
                
                # Clear error information for successful evaluation
                ind.error_message = None
                ind.error_traceback = None
                ind.is_timeout = False
                ind.is_memory_limit = False
                if getattr(self.config, 'export_algorithm_repository', True):
                    try:
                        op = "create"
                        if getattr(ind, "reference_ids", None):
                            op = "single_reference" if len(ind.reference_ids) == 1 else "multi_reference"
                        self._export_algorithm_to_json(ind, op, None)
                    except Exception as _e:
                        if self.config.verbose:
                            print(f"[Export] Skipped export for {ind.algorithm_name}: {_e}")
                
                # Print objective_value after evaluation
                print(f"  [{idx}/{len(candidates)}] {ind.algorithm_name}: objective_value={ind.objective_value:.4f}")
            else:
                # FAILED EVALUATION
                ind.objective_value = float("inf")
                ind.avg_cost = float("inf")
                ind.valid_instances = 0
                
                # Print failure
                print(f"  [{idx}/{len(candidates)}] {ind.algorithm_name}: FAILED")
                
                # Store detailed error information
                ind.error_message = results.get("error", "Unknown error")
                ind.error_traceback = results.get("traceback")
                ind.is_timeout = "timeout" in str(results.get("error", "")).lower()
                ind.is_memory_limit = bool(results.get("is_memory_limit", False)) or "memoryerror" in str(results.get("error", "")).lower()
                
                # Store failure details
                ind.total_instances_attempted = results.get("total_attempted", 0)
                ind.failed_instances_count = results.get("failed_instances", 0)
                ind.failure_breakdown = results.get("failure_breakdown", {})
                ind.is_partial_failure = results.get("is_partial_failure", False)
    
    def generate_initial_set(self) -> List[CandidateAlgorithm]:
        """Generate the initial archive using a two-phase approach:
        Phase 1: Bootstrap via standard initialization
        Phase 2: Diversification via diverge on bootstrap
        """
        print(f"\n{'='*80}")
        print(f"ITERATION 0: CREATE")
        print(f"{'='*80}")
        
        # Calculate bootstrap and diverge sizes
        total_size = self.config.initial_archive_size
        diverge_pct = self.config.init_phase2_fraction
        num_references = self.config.diverge_num_references
        
        # Ensure minimum bootstrap for diverge references
        bootstrap_size = max(num_references, int(total_size * (1.0 - diverge_pct)))
        diverge_size = total_size - bootstrap_size
        
        print(f"Initial archive size: {total_size}")
        print(f"  Phase 1 (Bootstrap): {bootstrap_size} via create operator")
        print(f"  Phase 2 (Diversification): {diverge_size} via diverge ({diverge_pct*100:.1f}%)")
        print(f"Create: repair on failure (1 repair attempt, then discard)")
        
        # Single fixed failure policy: discard on failure, attempt up to N repairs, then discard.
        max_repairs = max(1, int(getattr(self.config, 'repair_max_attempts', 1)))
        print("Operators used in this stage:")
        print("  Create")
        if diverge_size > 0:
            print("  Diverge")
        print(f"Repair policy for generated operators: repair on failure (repair attempts: {max_repairs})")
        
        # ===== PHASE 1: Bootstrap Generation =====
        print(f"\n{'='*60}")
        print(f"PHASE 1: STANDARD CREATE ({bootstrap_size} algorithms)")
        print(f"{'='*60}")
        active_set = []
        for i in range(bootstrap_size):
            print(f"\n  [Initial Algorithm {i+1}/{bootstrap_size}]")
            
            print(f"    Generating...")
            
            ind = None
            try:
                # Increment operator count for tracking
                self._increment_llm_call_count()
                
                # Timer: LLM generation
                llm_start_time = time.time()
                algo, prompt = create_algorithm(
                    temperature=LLM_TEMPERATURE,
                    problem_type=self.config.problem_type,
                    llm_model=self.config.model,
                    system_message=self.config.system_message,
                    show_prompt=self.config.show_prompts,
                    show_generated_algorithms=self.config.show_generated_algorithms,
                    algorithm_number=self._next_algorithm_number(),
                    use_openai_priority=self.config.use_openai_priority,
                    api_provider=self.config.api_provider,
                    reasoning_effort=self.config.reasoning_effort,
                    log_reasoning_summary=self.config.log_reasoning_summary,
                    model_family=self.config.llm_model_family,
                    max_output_tokens=self.config.max_output_tokens,
                    diagnostic_sink=(
                        self._append_llm_diagnostic
                        if self.config.log_reasoning_summary else None
                    ),
                )
                llm_time = time.time() - llm_start_time
                print(f"    LLM generation time: {llm_time:.2f}s{self._format_token_info()}")

                # Store prompt for detailed run logging
                self.last_generation_prompt = prompt
                self._capture_reasoning("create")
                
                code = validate_code(algo.python_code, self.config.problem_type)
                
                ind = CandidateAlgorithm(
                    algorithm_name=algo.algorithm_name,
                    description=algo.description,
                    python_code=code,
                    iteration=0,
                )
                # Tag with specific operation for logging
                ind.operation = "create"  # Initial algorithm generation
                # Set tracking metadata
                self._set_tracking_metadata(ind)
                eval_start_time = time.time()
                results = self.persistent_evaluator.evaluate(ind.python_code)
                eval_time = time.time() - eval_start_time
                print(f"    Evaluation time: {eval_time:.2f}s")
                
                # Store evaluation results for detailed run logging
                self.last_evaluation_results = results
                
                if results.get("success") and results.get("instances", 0) > 0:
                    # SUCCESS
                    ind.objective_value = results.get("objective_value", float("inf"))
                    ind.avg_cost = results.get("avg", float("inf"))
                    ind.std_cost = results.get("std", 0.0)
                    ind.min_cost = results.get("min")
                    ind.max_cost = results.get("max")
                    ind.valid_instances = results.get("instances", 0)
                    ind.total_instances_attempted = results.get("total_attempted", 0)
                    ind.failed_instances_count = results.get("failed_instances", 0)
                    ind.failure_breakdown = results.get("failure_breakdown", {})
                    ind.is_partial_failure = results.get("is_partial_failure", False)
                    # Export successful initial algorithm to repository (no references)
                    if getattr(self.config, 'export_algorithm_repository', True):
                        self._export_algorithm_to_json(ind, "create", None)
                    active_set.append(ind)
                    self._finalize_evaluation(ind, "create")
                else:
                    # FAILED - Record as LLM call, then try repair
                    ind.objective_value = float("inf")
                    ind.avg_cost = float("inf")
                    ind.valid_instances = 0
                    ind.error_message = results.get("error", "Unknown error")
                    ind.error_traceback = results.get("traceback")
                    ind.is_timeout = "timeout" in str(results.get("error", "")).lower()
                    ind.is_memory_limit = bool(results.get("is_memory_limit", False)) or "memoryerror" in str(results.get("error", "")).lower()
                    ind.total_instances_attempted = results.get("total_attempted", 0)
                    ind.failed_instances_count = results.get("failed_instances", 0)
                    ind.failure_breakdown = results.get("failure_breakdown", {})
                    ind.is_partial_failure = results.get("is_partial_failure", False)
                    
                    # Finalize the failed initial evaluation (logs + prints tracking line)
                    self._finalize_evaluation(ind, "create_failed")
                    # Attempt repair once (repair self-finalizes inside _attempt_repair)
                    print(f"    Attempting repair...")
                    repaired = self._attempt_repair(ind)
                    if repaired is not None:
                        if getattr(self.config, 'export_algorithm_repository', True):
                            self._export_algorithm_to_json(repaired, "initial_repair", None)
                        active_set.append(repaired)
                    else:
                        print(f"    Discarding initial algorithm {i+1} (repair failed)")
                
            except Exception as e:
                error_msg = str(e)[:200]
                print(f"    [FAIL] Generation failed: {error_msg}")
                
                # If we have a partial candidate, try repair
                if ind is not None and hasattr(ind, 'python_code') and ind.python_code and ind.python_code != "# Generation failed":
                    # Finalize the failed initial generation (logs + prints)
                    ind.objective_value = float("inf")
                    ind.error_message = error_msg
                    self._finalize_evaluation(ind, "create_failed")

                    print(f"    Attempting repair on partial candidate...")
                    ind.error_traceback = None
                    ind.is_timeout = False
                    repaired = self._attempt_repair(ind)
                    if repaired is not None:
                        active_set.append(repaired)
                    else:
                        print(f"    Discarding initial algorithm {i+1} (repair failed)")
                else:
                    # LLM call failed before producing any code: the generation
                    # attempt is already counted via _increment_llm_call_count
                    # at the top of the try block. Do NOT increment
                    # evaluated_alg_count - nothing reached the evaluator.
                    print(f"    Discarding initial algorithm {i+1} (generation failed, nothing to repair)")
        
        print(f"\nPhase 1 complete: {len(active_set)} algorithms generated")
        
        # ===== PHASE 2: Diverge Diversification =====
        if diverge_size > 0:
            print(f"\n{'='*60}")
            print(f"PHASE 2: DIVERSIFICATION ({diverge_size} algorithms)")
            print(f"{'='*60}")
            print(f"Using diverge with {num_references} random references per candidate")
            
            # Initial reference pool: successful Phase 1 algorithms only.
            # Per paper: as Phase 2 produces new successful algorithms, they are
            # added to the pool and become eligible references for subsequent
            # diverge calls within Phase 2.
            reference_pool = [ind for ind in active_set if ind.objective_value != float('inf')]
            if len(reference_pool) < num_references:
                print(f"\nWARNING: Only {len(reference_pool)} successful bootstrap algorithms available.")
                print(f"         Need at least {num_references} for diverge.")
                print(f"         Skipping diversification phase.")
            else:
                import random
                for i in range(diverge_size):
                    print(f"\n  [Diversification Algorithm {i+1}/{diverge_size}]")

                    # Select random references from the current pool
                    # (Phase 1 successes + any Phase 2 successes generated so far)
                    references = random.sample(reference_pool, num_references)
                    reference_names = [p.algorithm_name for p in references]
                    print(f"    References (pool size {len(reference_pool)}): {reference_names}")

                    print(f"    Generating...")

                    # Call diverge operator (always uses repair-on-failure policy)
                    child = self.apply_diverge(references, operator_label="diverge")

                    if child is None:
                        # No usable candidate (initial + all repairs failed, or exception).
                        # Status was already reported by apply_diverge / _attempt_repair.
                        print(f"    Discarded: no usable diversification candidate")
                    else:
                        # Successful evaluation - already reported by apply_diverge.
                        if getattr(self.config, 'export_algorithm_repository', True):
                            self._export_algorithm_to_json(child, "diverge_init", references)
                        active_set.append(child)
                        # Grow the reference pool so subsequent diverge calls can
                        # cite this new algorithm (matches paper's growing pool).
                        reference_pool.append(child)

                print(f"\nPhase 2 complete: {diverge_size} diversification attempts completed")
        
        # Count actual successful algorithms
        successful_count = len([ind for ind in active_set if ind.objective_value != float('inf')])
        print(f"\n{'='*80}")
        print(f"CREATE COMPLETE: {successful_count} successful algorithms (of {len(active_set)} total)")
        print(f"{'='*80}")
        
        # Filter for successful candidates to compute embeddings
        successful_set = [ind for ind in active_set if ind.objective_value is not None and ind.objective_value != float('inf')]
        if successful_set:
            print(f"\nComputing initial embeddings for {len(successful_set)} successful algorithms...")
            self.compute_and_store_embeddings(successful_set)
            print("Initial embeddings computed.")

        return active_set

    def select_elite_group(self, embeddings: np.ndarray) -> Tuple[List[CandidateAlgorithm], List[int]]:
        """Select elite group members as BEST + (n-1) k-NN by cosine embedding similarity.
        
        Returns:
            elite_group_members: List of elite group member candidates
            elite_group_indices: List of their indices in archive
        """
        best = self.archive.get_best()
        if not best:
            return [], []
        
        n = self.config.elite_group_size
        
        # Find best's index by persisted identity. Algorithm names are not
        # guaranteed to be unique across LLM generations.
        best_id = best.get_id()
        best_idx = next(
            i for i, ind in enumerate(self.archive) if ind.get_id() == best_id
        )
        
        # Find k-NN to best using cosine similarity (GPU-accelerated)
        from framework.similarity_metrics import calculate_similarity_to_pool_gpu
        best_emb = embeddings[best_idx:best_idx+1]
        similarities = calculate_similarity_to_pool_gpu(
            best_emb, embeddings, device=self.device,
        )
        
        # Put BEST first explicitly, then take the nearest distinct archive
        # members. Similarity ties are resolved by persisted identity so the
        # elite group is stable and Layer 1's first element is always BEST.
        other_indices = [i for i in range(len(self.archive)) if i != best_idx]
        other_indices.sort(
            key=lambda i: (
                -float(similarities[i]),
                float(self.archive.algorithms[i].objective_value),
                code_sha256(self.archive.algorithms[i].python_code),
                self.archive.algorithms[i].get_id(),
            )
        )
        top_indices = [best_idx] + other_indices[:max(0, n - 1)]
        
        elite_group_members = [self.archive.algorithms[i] for i in top_indices]
        
        print(f"\n[Elite Group Selection] Embedding k-NN: BEST + {n-1} nearest neighbors")
        return elite_group_members, list(top_indices)

    def select_cluster_representatives(self, embeddings: np.ndarray, elite_group_indices: List[int]) -> Tuple[List[CandidateAlgorithm], List[List[CandidateAlgorithm]]]:
        """Select cluster representatives via k-medoids clustering with auto-K (Silhouette score).
        
        ATLAS strategy: cluster the FULL archive (including elite group members), then
        post-hoc remove the cluster containing BEST and any leftover k-NN elite group members
        from the remaining clusters. This guarantees Layer 2/3 operate on paradigms
        distinct from the elite group.
        
        Args:
            embeddings: Concatenated embedding matrix for all archive algorithms
            elite_group_indices: Indices of elite group members (BEST + k-NN) — used post-hoc
        
        Returns:
            representatives: Cluster representatives
            all_members: All members per cluster
        """
        print(f"\n[Clustering] K-medoids Auto-K via Silhouette score "
              f"(range [{self.config.auto_k_min}, {self.config.auto_k_max}]) on FULL archive")
        representatives, all_members = kmedoids_auto_clustering(
            self.archive.algorithms,
            embeddings,
            elite_group_indices=[],  # Cluster the FULL archive
            min_k=self.config.auto_k_min,
            max_k=self.config.auto_k_max,
            min_cluster_size=self.config.min_cluster_size,
            n_init=self.config.kmedoids_n_init,
            max_iter=self.config.kmedoids_max_iter,
            device=self.device,
        )
        # Post-process: drop BEST's cluster, remove k-NN from remaining clusters
        representatives, all_members = self._postprocess_full_archive_clusters(
            representatives, all_members, elite_group_indices
        )
        return representatives, all_members
    
    def _postprocess_full_archive_clusters(
        self,
        representatives: List[CandidateAlgorithm],
        all_members: List[List[CandidateAlgorithm]],
        elite_group_indices: List[int],
    ) -> Tuple[List[CandidateAlgorithm], List[List[CandidateAlgorithm]]]:
        """Post-process clusters for the ATLAS full-archive clustering strategy.
        
        After clustering the FULL archive, this method:
        1. Identifies the cluster containing the BEST algorithm
        2. Removes that entire cluster
        3. Removes any leftover k-NN (elite group member) candidates from other clusters
        4. Re-selects representatives (best objective_value) for affected clusters
        
        Args:
            representatives: List of cluster representatives
            all_members: List of member lists for each cluster
            elite_group_indices: Indices of elite group members (BEST + k-NN) in archive
        
        Returns:
            Updated (representatives, all_members) after removals and re-selection
        """
        if not representatives or not all_members:
            return representatives, all_members
        
        # Get the BEST algorithm (first elite group member is always the best)
        best = self.archive.get_best()
        if not best:
            return representatives, all_members
        
        # Build set of persisted elite identities for quick lookup. Names are
        # descriptive labels and need not be unique across LLM generations.
        # Also build a list for ordered display
        elite_group_member_ids = set()
        elite_group_list = []  # (name, objective_value, is_best)
        best_id = best.get_id()
        for idx in elite_group_indices:
            if 0 <= idx < len(self.archive.algorithms):
                alg = self.archive.algorithms[idx]
                elite_group_member_ids.add(alg.get_id())
                is_best = alg.get_id() == best_id
                elite_group_list.append((alg.algorithm_name, alg.objective_value, is_best))
        
        print(f"\n{'='*80}")
        print(f"[Full-Archive Post-Processing] Clustering Mode: FULL ARCHIVE WITH EXCLUSION")
        print(f"{'='*80}")
        print(f"\n  Elite Group Members (Layer 1 - excluded from Layer 2/3):")
        print(f"  {'-'*60}")
        for i, (name, objective_value, is_best) in enumerate(elite_group_list, 1):
            role = "BEST" if is_best else "k-NN"
            fit_str = f"{objective_value:.4f}" if objective_value is not None else "N/A"
            print(f"    {i}. [{role:4}] {name} (objective_value: {fit_str})")
        print(f"  {'-'*60}")
        print(f"  Total elite group members: {len(elite_group_member_ids)}")
        
        # Step 1: Find which cluster contains the BEST
        best_cluster_idx = None
        for cluster_idx, members in enumerate(all_members):
            for member in members:
                if member.get_id() == best_id:
                    best_cluster_idx = cluster_idx
                    break
            if best_cluster_idx is not None:
                break
        
        if best_cluster_idx is not None:
            removed_cluster = all_members[best_cluster_idx]
            removed_representative = representatives[best_cluster_idx]
            print(f"\n  Cluster containing BEST (Cluster {best_cluster_idx + 1}) - WILL BE REMOVED:")
            print(f"  {'-'*60}")
            print(f"    Cluster representative: {removed_representative.algorithm_name} (objective_value: {removed_representative.objective_value:.4f})")
            print(f"    Cluster size: {len(removed_cluster)} members")
            print(f"    Members:")
            for i, member in enumerate(removed_cluster, 1):
                is_best = member.get_id() == best_id
                is_knn = member.get_id() in elite_group_member_ids and not is_best
                if is_best:
                    marker = "[BEST]"
                elif is_knn:
                    marker = "[k-NN]"
                else:
                    marker = "      "
                fit_str = f"{member.objective_value:.4f}" if member.objective_value is not None else "N/A"
                print(f"      {marker} {i}. {member.algorithm_name} (objective_value: {fit_str})")
            print(f"  {'-'*60}")
        else:
            print(f"\n  WARNING: BEST algorithm not found in any cluster!")
            best_cluster_idx = -1  # Mark as not found
        
        # Step 2: Build new cluster lists, excluding best's cluster and removing k-NN from others
        new_representatives = []
        new_all_members = []
        clusters_needing_new_rep = []  # Track clusters where we removed the representative
        knn_removed_from_other_clusters = []  # Track k-NN removed from other clusters
        
        print(f"\n  Processing remaining clusters:")
        print(f"  {'-'*60}")
        
        for cluster_idx, (representative, members) in enumerate(zip(representatives, all_members)):
            # Skip the cluster containing BEST entirely
            if cluster_idx == best_cluster_idx:
                print(f"    Cluster {cluster_idx + 1}: EXCLUDED (contains BEST)")
                continue
            
            # For other clusters, remove any elite group member (k-NN) members
            filtered_members = []
            removed_knn_in_this_cluster = []
            representative_was_removed = False
            
            for member in members:
                if member.get_id() in elite_group_member_ids:
                    removed_knn_in_this_cluster.append((member.algorithm_name, member.objective_value))
                    knn_removed_from_other_clusters.append((cluster_idx + 1, member.algorithm_name, member.objective_value))
                    if member.get_id() == representative.get_id():
                        representative_was_removed = True
                else:
                    filtered_members.append(member)
            
            # Only keep cluster if it has at least 1 member after removal
            if filtered_members:
                new_all_members.append(filtered_members)
                
                if representative_was_removed:
                    # Need to re-select representative
                    new_representatives.append(None)  # Placeholder
                    clusters_needing_new_rep.append((len(new_representatives) - 1, cluster_idx + 1))  # (new_idx, original_cluster_num)
                    print(f"    Cluster {cluster_idx + 1}: KEPT with {len(filtered_members)}/{len(members)} members")
                    print(f"               Removed {len(removed_knn_in_this_cluster)} k-NN (including representative - needs re-selection)")
                else:
                    new_representatives.append(representative)
                    if removed_knn_in_this_cluster:
                        print(f"    Cluster {cluster_idx + 1}: KEPT with {len(filtered_members)}/{len(members)} members")
                        print(f"               Removed {len(removed_knn_in_this_cluster)} k-NN")
                    else:
                        print(f"    Cluster {cluster_idx + 1}: KEPT with {len(filtered_members)} members (no k-NN found)")
            else:
                print(f"    Cluster {cluster_idx + 1}: EXCLUDED (all {len(members)} members were k-NN)")
        
        print(f"  {'-'*60}")
        
        # Show k-NN that were removed from other clusters
        if knn_removed_from_other_clusters:
            print(f"\n  k-NN members removed from non-BEST clusters:")
            print(f"  {'-'*60}")
            for orig_cluster, name, objective_value in knn_removed_from_other_clusters:
                fit_str = f"{objective_value:.4f}" if objective_value is not None else "N/A"
                print(f"    - {name} (objective_value: {fit_str}) was in Cluster {orig_cluster}")
            print(f"  {'-'*60}")
            print(f"  Total k-NN removed from other clusters: {len(knn_removed_from_other_clusters)}")
        
        # Step 3: Re-select representatives for clusters that lost their representative (always best objective_value)
        if clusters_needing_new_rep:
            print(f"\n  Re-selecting representatives for {len(clusters_needing_new_rep)} clusters:")
            print(f"  {'-'*60}")
            for new_idx, orig_cluster_num in clusters_needing_new_rep:
                members = new_all_members[new_idx]
                new_rep = min(members, key=lambda m: m.objective_value if m.objective_value is not None else float('inf'))
                new_representatives[new_idx] = new_rep
                print(f"    Cluster {orig_cluster_num} -> New representative (best objective_value): {new_rep.algorithm_name} (objective_value: {new_rep.objective_value:.4f})")
            print(f"  {'-'*60}")
        
        print(f"\n  {'='*60}")
        print(f"  SUMMARY: {len(new_representatives)} clusters remaining for Layer 2/3 (from {len(representatives)} original)")
        print(f"           1 cluster removed (BEST's cluster with {len(all_members[best_cluster_idx]) if best_cluster_idx >= 0 else 0} members)")
        print(f"           {len(knn_removed_from_other_clusters)} k-NN removed from other clusters")
        print(f"  {'='*60}")
        
        return new_representatives, new_all_members
    


    def apply_refinement_to_candidate(self, candidate: CandidateAlgorithm, operator: str) -> Optional[CandidateAlgorithm]:
        """Apply a single-reference refinement operator (improve/tune/simplify) to a candidate with retry logic
        
        Args:
            candidate: CandidateAlgorithm to vary
            operator: One of "improve", "tune", "simplify"
        
        Returns:
            New candidate or None if all attempts failed
        """
        # Increment operator count for tracking (includes failed attempts)
        self._increment_llm_call_count()
        
        # Helper to generate one refinement attempt
        def _generate_once() -> Optional[CandidateAlgorithm]:
            # Timer: LLM generation
            llm_start_time = time.time()
            if operator == "improve":
                algo, prompt = improve_algorithm(
                    candidate,
                    temperature=LLM_TEMPERATURE,
                    problem_type=self.config.problem_type,
                    llm_model=self.config.model,
                    system_message=self.config.system_message,
                    show_prompt=self.config.show_prompts,
                    show_generated_algorithms=self.config.show_generated_algorithms,
                    use_openai_priority=self.config.use_openai_priority,
                    api_provider=self.config.api_provider,
                    reasoning_effort=self.config.reasoning_effort,
                    log_reasoning_summary=self.config.log_reasoning_summary,
                    model_family=self.config.llm_model_family,
                    max_output_tokens=self.config.max_output_tokens,
                    diagnostic_sink=(
                        self._append_llm_diagnostic
                        if self.config.log_reasoning_summary else None
                    ),
                )
            elif operator == "tune":
                algo, prompt = tune_algorithm(
                    candidate,
                    temperature=LLM_TEMPERATURE,
                    problem_type=self.config.problem_type,
                    llm_model=self.config.model,
                    system_message=self.config.system_message,
                    show_prompt=self.config.show_prompts,
                    show_generated_algorithms=self.config.show_generated_algorithms,
                    use_openai_priority=self.config.use_openai_priority,
                    api_provider=self.config.api_provider,
                    reasoning_effort=self.config.reasoning_effort,
                    log_reasoning_summary=self.config.log_reasoning_summary,
                    model_family=self.config.llm_model_family,
                    max_output_tokens=self.config.max_output_tokens,
                    diagnostic_sink=(
                        self._append_llm_diagnostic
                        if self.config.log_reasoning_summary else None
                    ),
                )
            elif operator == "simplify":
                algo, prompt = simplify_algorithm(
                    candidate,
                    temperature=LLM_TEMPERATURE,
                    problem_type=self.config.problem_type,
                    llm_model=self.config.model,
                    system_message=self.config.system_message,
                    show_prompt=self.config.show_prompts,
                    show_generated_algorithms=self.config.show_generated_algorithms,
                    use_openai_priority=self.config.use_openai_priority,
                    api_provider=self.config.api_provider,
                    reasoning_effort=self.config.reasoning_effort,
                    log_reasoning_summary=self.config.log_reasoning_summary,
                    model_family=self.config.llm_model_family,
                    max_output_tokens=self.config.max_output_tokens,
                    diagnostic_sink=(
                        self._append_llm_diagnostic
                        if self.config.log_reasoning_summary else None
                    ),
                )
            else:
                raise ValueError(f"Unknown operator: {operator}")
            llm_time = time.time() - llm_start_time
            print(f"      LLM time: {llm_time:.2f}s{self._format_token_info()}")

            # Store prompt for logging
            self.last_generation_prompt = prompt
            self._capture_reasoning(operator)

            code = validate_code(algo.python_code, self.config.problem_type)
            new_ind = CandidateAlgorithm(
                algorithm_name=algo.algorithm_name,
                description=algo.description,
                python_code=code,
                iteration=self.iteration,
                reference_ids=[candidate.get_id()],
            )
            # Tag with specific operation for logging
            new_ind.operation = operator  # "improve", "tune", or "simplify"
            # Set tracking metadata
            self._set_tracking_metadata(new_ind)
            
            # Timer: Evaluation
            eval_start_time = time.time()
            results = self.persistent_evaluator.evaluate(new_ind.python_code)
            eval_time = time.time() - eval_start_time
            print(f"      Eval time: {eval_time:.2f}s")
            self.last_evaluation_results = results
            if results.get("success") and results.get("instances", 0) > 0:
                new_ind.objective_value = results.get("objective_value", float("inf"))
                new_ind.avg_cost = results.get("avg", float("inf"))
                new_ind.std_cost = results.get("std", 0.0)
                new_ind.min_cost = results.get("min")
                new_ind.max_cost = results.get("max")
                new_ind.valid_instances = results.get("instances", 0)
                new_ind.is_partial_failure = results.get("is_partial_failure", False)
                new_ind.error_message = None
                new_ind.error_traceback = None
                new_ind.is_timeout = False
                new_ind.is_memory_limit = False
                return new_ind
            else:
                new_ind.objective_value = float("inf")
                new_ind.avg_cost = float("inf")
                new_ind.valid_instances = 0
                new_ind.error_message = results.get("error", "Unknown error")
                new_ind.error_traceback = results.get("traceback")
                new_ind.is_timeout = "timeout" in str(results.get("error", "")).lower()
                new_ind.is_memory_limit = bool(results.get("is_memory_limit", False)) or "memoryerror" in str(results.get("error", "")).lower()
                new_ind.total_instances_attempted = results.get("total_attempted", 0)
                new_ind.failed_instances_count = results.get("failed_instances", 0)
                new_ind.failure_breakdown = results.get("failure_breakdown", {})
                new_ind.is_partial_failure = results.get("is_partial_failure", False)
                return new_ind

        # Single policy: try once, on failure attempt up to repair_max_attempts repairs, then discard.
        try:
            child = _generate_once()
        except Exception as e:
            if self.config.verbose >= 1:
                print(f"    {operator} generation failed before evaluation (LLM produced invalid output). Repair not applicable: {e}")
            return None

        # Finalize the initial generation (logs + prints) so failures are
        # visible BEFORE any repair attempt and the eval count is incremented
        # exactly once for this evaluation.
        if self._finalize_evaluation(child, operator):
            return child

        # Failed evaluation: attempt repairs (each repair self-finalizes)
        max_repairs = max(1, int(getattr(self.config, 'repair_max_attempts', 1)))
        for r in range(max_repairs):
            repaired = self._attempt_repair(child)
            if repaired is not None:
                return repaired
        # All repair attempts exhausted - discard failed child so callers
        # don't append objective_value=inf candidates into per-layer lists.
        return None

    def apply_combine(self, references: List[CandidateAlgorithm], operator_label: str = "combine") -> Optional[CandidateAlgorithm]:
        """Apply combine operator (exploitation-focused) with retry logic
        
        Args:
            references: Reference algorithms
        
        Returns:
            New candidate or None if all attempts failed
        """
        # Increment operator count for tracking (includes failed attempts)
        self._increment_llm_call_count()
        
        def _generate_once() -> Optional[CandidateAlgorithm]:
            # Timer: LLM generation
            llm_start_time = time.time()
            algo, prompt = combine_algorithms(
                references,
                temperature=LLM_TEMPERATURE,
                problem_type=self.config.problem_type,
                llm_model=self.config.model,
                system_message=self.config.system_message,
                show_prompt=self.config.show_prompts,
                show_generated_algorithms=self.config.show_generated_algorithms,
                algorithm_number=self._next_algorithm_number(),
                use_openai_priority=self.config.use_openai_priority,
                api_provider=self.config.api_provider,
                reasoning_effort=self.config.reasoning_effort,
                log_reasoning_summary=self.config.log_reasoning_summary,
                model_family=self.config.llm_model_family,
                max_output_tokens=self.config.max_output_tokens,
                diagnostic_sink=(
                    self._append_llm_diagnostic
                    if self.config.log_reasoning_summary else None
                ),
                diagnostic_operator=operator_label,
            )
            llm_time = time.time() - llm_start_time
            print(f"      LLM time: {llm_time:.2f}s{self._format_token_info()}")

            # Store prompt for logging
            self.last_generation_prompt = prompt
            self._capture_reasoning(operator_label)

            code = validate_code(algo.python_code, self.config.problem_type)
            new_ind = CandidateAlgorithm(
                algorithm_name=algo.algorithm_name,
                description=algo.description,
                python_code=code,
                iteration=self.iteration,
                reference_ids=[p.get_id() for p in references],
            )
            # Tag with specific operation for logging
            new_ind.operation = "combine"  # Combine best features
            # Set tracking metadata
            self._set_tracking_metadata(new_ind)
            
            # Timer: Evaluation
            eval_start_time = time.time()
            results = self.persistent_evaluator.evaluate(new_ind.python_code)
            eval_time = time.time() - eval_start_time
            print(f"      Eval time: {eval_time:.2f}s")
            self.last_evaluation_results = results
            if results.get("success") and results.get("instances", 0) > 0:
                new_ind.objective_value = results.get("objective_value", float("inf"))
                new_ind.avg_cost = results.get("avg", float("inf"))
                new_ind.std_cost = results.get("std", 0.0)
                new_ind.min_cost = results.get("min")
                new_ind.max_cost = results.get("max")
                new_ind.valid_instances = results.get("instances", 0)
                new_ind.is_partial_failure = results.get("is_partial_failure", False)
                new_ind.error_message = None
                new_ind.error_traceback = None
                new_ind.is_timeout = False
                new_ind.is_memory_limit = False
                return new_ind
            else:
                new_ind.objective_value = float("inf")
                new_ind.avg_cost = float("inf")
                new_ind.valid_instances = 0
                new_ind.error_message = results.get("error", "Unknown error")
                new_ind.error_traceback = results.get("traceback")
                new_ind.is_timeout = "timeout" in str(results.get("error", "")).lower()
                new_ind.is_memory_limit = bool(results.get("is_memory_limit", False)) or "memoryerror" in str(results.get("error", "")).lower()
                new_ind.total_instances_attempted = results.get("total_attempted", 0)
                new_ind.failed_instances_count = results.get("failed_instances", 0)
                new_ind.failure_breakdown = results.get("failure_breakdown", {})
                new_ind.is_partial_failure = results.get("is_partial_failure", False)
                return new_ind

        # Single policy: try once, on failure attempt up to repair_max_attempts repairs, then discard.
        try:
            child = _generate_once()
        except Exception as e:
            if self.config.verbose >= 1:
                print(f"    combine generation failed before evaluation (LLM produced invalid output). Repair not applicable: {e}")
            return None

        # Finalize initial generation (success/fail visible before repair)
        if self._finalize_evaluation(child, operator_label):
            return child

        # Failed evaluation: attempt repairs (each repair self-finalizes)
        max_repairs = max(1, int(getattr(self.config, 'repair_max_attempts', 1)))
        for r in range(max_repairs):
            repaired = self._attempt_repair(child)
            if repaired is not None:
                return repaired
        # All repair attempts exhausted - discard failed child so callers
        # don't append objective_value=inf candidates into per-layer lists.
        return None

    def apply_diverge(self, references: List[CandidateAlgorithm], operator_label: str = "diverge") -> Optional[CandidateAlgorithm]:
        """Apply diverge operator (exploration-focused) with repair-on-failure logic
        
        Args:
            references: Reference algorithms
        
        Returns:
            New candidate or None if all attempts failed
        """
        # Increment operator count for tracking (includes failed attempts)
        self._increment_llm_call_count()

        def _generate_once() -> Optional[CandidateAlgorithm]:
            # Timer: LLM generation
            llm_start_time = time.time()
            algo, prompt = diverge_algorithms(
                references,
                temperature=LLM_TEMPERATURE,
                problem_type=self.config.problem_type,
                llm_model=self.config.model,
                system_message=self.config.system_message,
                show_prompt=self.config.show_prompts,
                show_generated_algorithms=self.config.show_generated_algorithms,
                algorithm_number=self._next_algorithm_number(),
                use_openai_priority=self.config.use_openai_priority,
                api_provider=self.config.api_provider,
                reasoning_effort=self.config.reasoning_effort,
                log_reasoning_summary=self.config.log_reasoning_summary,
                model_family=self.config.llm_model_family,
                max_output_tokens=self.config.max_output_tokens,
                diagnostic_sink=(
                    self._append_llm_diagnostic
                    if self.config.log_reasoning_summary else None
                ),
            )
            llm_time = time.time() - llm_start_time
            print(f"      LLM time: {llm_time:.2f}s{self._format_token_info()}")

            # Store prompt for logging
            self.last_generation_prompt = prompt
            self._capture_reasoning("diverge")

            code = validate_code(algo.python_code, self.config.problem_type)
            new_ind = CandidateAlgorithm(
                algorithm_name=algo.algorithm_name,
                description=algo.description,
                python_code=code,
                iteration=self.iteration,
                reference_ids=[p.get_id() for p in references],
            )
            # Tag with specific operation for logging
            new_ind.operation = "diverge"  # Explore new directions
            # Set tracking metadata
            self._set_tracking_metadata(new_ind)
            
            eval_start_time = time.time()
            results = self.persistent_evaluator.evaluate(new_ind.python_code)
            eval_time = time.time() - eval_start_time
            print(f"      Eval time: {eval_time:.2f}s")
            self.last_evaluation_results = results
            if results.get("success") and results.get("instances", 0) > 0:
                new_ind.objective_value = results.get("objective_value", float("inf"))
                new_ind.avg_cost = results.get("avg", float("inf"))
                new_ind.std_cost = results.get("std", 0.0)
                new_ind.min_cost = results.get("min")
                new_ind.max_cost = results.get("max")
                new_ind.valid_instances = results.get("instances", 0)
                new_ind.is_partial_failure = results.get("is_partial_failure", False)
                new_ind.error_message = None
                new_ind.error_traceback = None
                new_ind.is_timeout = False
                new_ind.is_memory_limit = False
                return new_ind
            else:
                new_ind.objective_value = float("inf")
                new_ind.avg_cost = float("inf")
                new_ind.valid_instances = 0
                new_ind.error_message = results.get("error", "Unknown error")
                new_ind.error_traceback = results.get("traceback")
                new_ind.is_timeout = "timeout" in str(results.get("error", "")).lower()
                new_ind.is_memory_limit = bool(results.get("is_memory_limit", False)) or "memoryerror" in str(results.get("error", "")).lower()
                new_ind.total_instances_attempted = results.get("total_attempted", 0)
                new_ind.failed_instances_count = results.get("failed_instances", 0)
                new_ind.failure_breakdown = results.get("failure_breakdown", {})
                new_ind.is_partial_failure = results.get("is_partial_failure", False)
                return new_ind

        # Single policy: try once, on failure attempt up to repair_max_attempts repairs, then discard.
        try:
            child = _generate_once()
        except Exception as e:
            if self.config.verbose >= 1:
                print(f"    diverge generation failed before evaluation (LLM produced invalid output). Repair not applicable: {e}")
            return None

        # Finalize initial generation (success/fail visible before repair)
        if self._finalize_evaluation(child, operator_label):
            return child

        # Failed evaluation: attempt repairs (each repair self-finalizes)
        max_repairs = max(1, int(getattr(self.config, 'repair_max_attempts', 1)))
        for r in range(max_repairs):
            repaired = self._attempt_repair(child)
            if repaired is not None:
                return repaired
        # All repair attempts exhausted - discard failed child so callers
        # don't append objective_value=inf candidates into per-layer lists.
        return None
    
    def layer1_elite_group_operations(self, elite_group_members: List[CandidateAlgorithm]) -> List[CandidateAlgorithm]:
        """Layer 1: Elite group operations
        
        Returns:
            List of candidates
        """
        if not elite_group_members:
            print("\n[LAYER 1] Skipped: No elite group members available")
            return []
        print(f"\n{'='*80}")
        print(f"LAYER 1: ELITE GROUP OPERATIONS")
        print(f"{'='*80}")
        print(f"Number of elite group members: {len(elite_group_members)}")
        print(f"\nElite group set (best + k-NN):")
        for i, member in enumerate(elite_group_members):
            print(f"  {i+1}. {member.algorithm_name} (objective_value: {member.objective_value:.4f})")
        
        candidate = []
        best = elite_group_members[0]  # Best is always first
        
        # Best gets ALL 3 refinement operators (improve/tune/simplify) with multi-attempt support
        # All successful refinements added to candidates (no local selection)
        print(f"\n[ELITE GROUP: BEST] Applying ALL refinement operators to best algorithm")
        print(f"  Algorithm: {best.algorithm_name}")
        print(f"  Objective Value: {best.objective_value:.4f}")
        
        # Get extra attempts configuration (num_intensive_best_refinement = n_intensify - 1 per paper)
        extra_attempts = self.config.num_intensive_best_refinement

        for operator in ["improve", "tune", "simplify"]:
            # Check budget before starting operator
            if self._check_llm_budget_exceeded():
                print(f"\n  [BUDGET EXCEEDED] Stopping Layer 1 operations (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
                return candidate
            
            # Calculate total attempts (1 standard + extras)
            n_extra = extra_attempts.get(operator, 0)
            total_attempts = 1 + n_extra
            
            print(f"\n  [{operator.upper()}] Generating {total_attempts} attempt(s)...")
            
            for attempt_idx in range(total_attempts):
                # Check budget before each attempt
                if self._check_llm_budget_exceeded():
                    print(f"\n  [BUDGET EXCEEDED] Stopping Layer 1 operations (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
                    return candidate
                
                if total_attempts > 1:
                    print(f"    Attempt {attempt_idx + 1}/{total_attempts}...")

                child = self.apply_refinement_to_candidate(best, operator)
                if child is None:
                    print(f"    Discarded: no usable {operator} candidate")
                else:
                    candidate.append(child)
        
        # Other elite group members get probabilistic refinement operators
        # All successful refinements added to candidates (no local selection)
        print(f"\n[ELITE GROUP: OTHERS] Probabilistic refinement operators on remaining elite group members")
        for idx, member in enumerate(elite_group_members[1:], 2):
            # Check budget before processing each elite group member
            if self._check_llm_budget_exceeded():
                print(f"\n  [BUDGET EXCEEDED] Stopping Layer 1 operations (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
                return candidate
            
            print(f"\n  Elite group member {idx}: {member.algorithm_name} (objective_value: {member.objective_value:.4f})")
            
            if random.random() < self.config.improve_prob:
                if self._check_llm_budget_exceeded():
                    print(f"\n  [BUDGET EXCEEDED] Stopping Layer 1 operations (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
                    return candidate
                print(f"    [IMPROVE] p={self.config.improve_prob:.2f} - triggered")
                child = self.apply_refinement_to_candidate(member, "improve")
                if child is None:
                    print(f"    Discarded: no usable improve candidate")
                else:
                    candidate.append(child)
            
            if random.random() < self.config.tune_prob:
                if self._check_llm_budget_exceeded():
                    print(f"\n  [BUDGET EXCEEDED] Stopping Layer 1 operations (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
                    return candidate
                print(f"    [TUNE] p={self.config.tune_prob:.2f} - triggered")
                child = self.apply_refinement_to_candidate(member, "tune")
                if child is None:
                    print(f"    Discarded: no usable tune candidate")
                else:
                    candidate.append(child)
            
            if random.random() < self.config.simplify_prob:
                if self._check_llm_budget_exceeded():
                    print(f"\n  [BUDGET EXCEEDED] Stopping Layer 1 operations (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
                    return candidate
                print(f"    [SIMPLIFY] p={self.config.simplify_prob:.2f} - triggered")
                child = self.apply_refinement_to_candidate(member, "simplify")
                if child is None:
                    print(f"    Discarded: no usable simplify candidate")
                else:
                    candidate.append(child)
        
        # Elite group combine
        print(f"\n[ELITE GROUP: COMBINE] Generating {self.config.elite_group_size} combine candidate")
        for i in range(self.config.elite_group_size):
            # Check budget before each combine
            if self._check_llm_budget_exceeded():
                print(f"\n  [BUDGET EXCEEDED] Stopping Layer 1 operations (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
                return candidate
            # Select references
            need = min(self.config.combine_num_references, len(elite_group_members))
            if need <= 0:
                print("  [SKIPPED] Not enough elite group members for combine")
                continue
            # Layer 1 Combine always uses BEST as one of the references (paper).
            if best in elite_group_members:
                n_others = need - 1
                pool_others = [e for e in elite_group_members if e is not best]
                references = [best]
                if n_others > 0 and pool_others:
                    references += self.select_references(pool_others, n_others)
            else:
                references = self.select_references(elite_group_members, need)
            
            # Skip if we don't have at least 2 references for combine
            if len(references) < 2:
                print("  [SKIPPED] Not enough references for combine (need at least 2)")
                continue
            
            # Shuffle references to randomize order in prompt
            random.shuffle(references)
            
            print(f"\n  Combine {i+1}: {len(references)} references")
            for j, p in enumerate(references, 1):
                print(f"    Reference {j}: {p.algorithm_name} (objective_value: {p.objective_value:.4f})")
            
            child = self.apply_combine(references, operator_label="combine")
            if child is None:
                print(f"  Discarded: no usable combine candidate")
            else:
                candidate.append(child)
                try:
                    self._candidate_context[child.get_id()] = "COMBINE (ELITE GROUP)"
                except Exception:
                    pass
        
        print(f"\n{'='*80}")
        print(f"LAYER 1 COMPLETE: {len(candidate)} candidate generated")
        print(f"{'='*80}")
        return candidate
    
    def layer2_distributed_local_refiner_operations(self, representatives: List[CandidateAlgorithm], all_members: List[List[CandidateAlgorithm]]) -> List[CandidateAlgorithm]:
        """Layer 2: Distributed Local Refiner operations (within cluster)
        
        Returns:
            List of candidates
        """
        print(f"\n{'='*80}")
        print(f"LAYER 2: DISTRIBUTED LOCAL REFINER OPERATIONS (Within Cluster)")
        print(f"{'='*80}")
        print(f"Number of clusters: {len(representatives)}")
        
        candidate = []
        
        for cluster_idx, (representative, members) in enumerate(zip(representatives, all_members), 1):
            # Check budget before processing each cluster
            if self._check_llm_budget_exceeded():
                print(f"\n  [BUDGET EXCEEDED] Stopping Layer 2 operations (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
                return candidate
            
            print(f"\n[CLUSTER {cluster_idx}/{len(representatives)}]")
            print(f"  Representative: {representative.algorithm_name} (objective_value: {representative.objective_value:.4f})")
            print(f"  Members: {len(members)} algorithms")
            for j, mem in enumerate(members, 1):
                print(f"    {j}. {mem.algorithm_name} (objective_value: {mem.objective_value:.4f})")
            
            # Probabilistic refinement operators on representative
            # All successful refinements added to candidates (no local selection)
            print(f"\n  [REPRESENTATIVE REFINEMENT] Probabilistic operators")
            
            if random.random() < self.config.improve_prob:
                if self._check_llm_budget_exceeded():
                    print(f"\n  [BUDGET EXCEEDED] Stopping Layer 2 operations (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
                    return candidate
                print(f"    [IMPROVE] p={self.config.improve_prob:.2f} - triggered")
                child = self.apply_refinement_to_candidate(representative, "improve")
                if child is None:
                    print(f"    Discarded: no usable improve candidate")
                else:
                    candidate.append(child)
            
            if random.random() < self.config.tune_prob:
                if self._check_llm_budget_exceeded():
                    print(f"\n  [BUDGET EXCEEDED] Stopping Layer 2 operations (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
                    return candidate
                print(f"    [TUNE] p={self.config.tune_prob:.2f} - triggered")
                child = self.apply_refinement_to_candidate(representative, "tune")
                if child is None:
                    print(f"    Discarded: no usable tune candidate")
                else:
                    candidate.append(child)
            
            if random.random() < self.config.simplify_prob:
                if self._check_llm_budget_exceeded():
                    print(f"\n  [BUDGET EXCEEDED] Stopping Layer 2 operations (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
                    return candidate
                print(f"    [SIMPLIFY] p={self.config.simplify_prob:.2f} - triggered")
                child = self.apply_refinement_to_candidate(representative, "simplify")
                if child is None:
                    print(f"    Discarded: no usable simplify candidate")
                else:
                    candidate.append(child)
            
            # Local combine (always runs; skip only if cluster too small)
            if self._check_llm_budget_exceeded():
                print(f"\n  [BUDGET EXCEEDED] Stopping Layer 2 operations (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
                return candidate
            
            if len(members) < self.config.min_cluster_size_for_combine_in_layer2:
                print(f"  [LOCAL COMBINE] Skipped - cluster too small ({len(members)} < {self.config.min_cluster_size_for_combine_in_layer2})")
            else:
                print(f"  [LOCAL COMBINE] Running")
                
                # Cap need by available members
                need = min(self.config.combine_num_references, len(members))
                need = max(2, need)  # At least 2 references for combine
                
                # Layer 2 Combine always includes the cluster representative (best in cluster) as a reference.
                if representative in members:
                    n_others = need - 1
                    pool_others = [m for m in members if m is not representative]
                    references = [representative]
                    if n_others > 0 and pool_others:
                        references += self.select_references(pool_others, n_others)
                else:
                    references = self.select_references(members, need)
                
                # Skip if we don't have at least 2 references for combine
                if len(references) < 2:
                    print("    [SKIPPED] Not enough references for local combine (need at least 2)")
                    continue
                
                # Shuffle references to randomize order in prompt
                random.shuffle(references)
                
                print(f"    References (top-{self.config.combine_num_references}):")
                for j, p in enumerate(references, 1):
                    print(f"      {j}. {p.algorithm_name} (objective_value: {p.objective_value:.4f})")
                
                child = self.apply_combine(references, operator_label="combine")
                if child is None:
                    print(f"    Discarded: no usable combine candidate")
                else:
                    candidate.append(child)
                    try:
                        self._candidate_context[child.get_id()] = "COMBINE (LOCAL)"
                    except Exception:
                        pass
        
        print(f"\n{'='*80}")
        print(f"LAYER 2 COMPLETE: {len(candidate)} candidate generated")
        print(f"{'='*80}")
        return candidate
    
    def layer3_cross_cluster_operations(self, representatives: List[CandidateAlgorithm]) -> List[CandidateAlgorithm]:
        """Layer 3: Cross-Cluster operations (cross-cluster)
        
        Operates on diverse paradigms from different clusters.

        Returns:
            List of candidates
        """
        print(f"\n{'='*80}")
        print(f"LAYER 3: CROSS-CLUSTER OPERATIONS (Cross-Cluster)")
        print(f"{'='*80}")
        
        candidate = []
        best = self.archive.get_best()
        
        if not representatives:
            print("[LAYER 3] Skipped: No cluster representatives available")
            return candidate

        print(f"\nRepresentatives from all clusters (for cross-cluster operators):")
        for i, representative in enumerate(representatives, 1):
            print(f"  {i}. {representative.algorithm_name} (objective_value: {representative.objective_value:.4f})")
        
        # Each Layer 3 stream produces K candidate (K = number of clusters), per paper.
        n_clusters = len(representatives)
        combine_candidate_count = n_clusters
        combine_with_best_candidate_count = n_clusters
        explore_candidate_count = n_clusters
        print(f"\n[L3] K={n_clusters} -> combine={combine_candidate_count}, combine_with_best={combine_with_best_candidate_count}, explore={explore_candidate_count}")
        
        # Combine operator
        print(f"\n[COMBINE] Generating {combine_candidate_count} candidate")
        for i in range(combine_candidate_count):
            # Check budget before each combine
            if self._check_llm_budget_exceeded():
                print(f"\n  [BUDGET EXCEEDED] Stopping Layer 3 operations (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
                return candidate
            # Cross-Paradigm Combine: combine_num_references random cluster reps (no best forced)
            need = min(self.config.combine_num_references, max(1, len(representatives)))
            if need <= 0:
                print("  [SKIPPED] Not enough representatives for combine")
                continue
            # Cross-Paradigm Combine: references drawn from cluster reps (no best).
            references = self.select_references(list(representatives), need)
            
            # Skip if we don't have at least 2 references for combine
            if len(references) < 2:
                print("  [SKIPPED] Not enough references for global combine (need at least 2)")
                continue
            
            # Shuffle references to randomize order in prompt
            random.shuffle(references)
            
            print(f"\n  Combine {i+1}: {len(references)} references (representatives/global-best mix)")
            
            for j, p in enumerate(references, 1):
                role = "BEST" if p == best else f"Representative {j}"
                print(f"    Reference {j} ({role}): {p.algorithm_name} (objective_value: {p.objective_value:.4f})")
            
            child = self.apply_combine(references, operator_label="combine_reps")
            if child is None:
                print(f"  Discarded: no usable combine_reps candidate")
            else:
                candidate.append(child)
                try:
                    self._candidate_context[child.get_id()] = "COMBINE (GLOBAL)"
                except Exception:
                    pass
        
        # Best-Distant Combine: best + (m_comb - 1) cluster reps. Always present per paper.
        if best is not None:
            print(f"\n[COMBINE WITH BEST] Generating {combine_with_best_candidate_count} candidate (best always included)")
            for i in range(combine_with_best_candidate_count):
                # Check budget before each combine
                if self._check_llm_budget_exceeded():
                    print(f"\n  [BUDGET EXCEEDED] Stopping Layer 3 operations (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
                    return candidate
                
                # Best-Distant Combine: best + (combine_num_references - 1) random cluster reps
                need = min(self.config.combine_num_references, max(1, len(representatives)))
                if need <= 0:
                    print("  [SKIPPED] Not enough representatives for combine-with-best")
                    continue
                
                references = [best]  # Always include global best
                pool = [s for s in representatives if s is not best]  # Exclude best from pool to avoid duplicates
                
                remaining = max(0, need - len(references))
                if remaining > 0:
                    references += self.select_references(pool, remaining)
                
                # Skip if we don't have at least 2 references for combine
                if len(references) < 2:
                    print("  [SKIPPED] Not enough references for combine-with-best (need at least 2)")
                    continue
                
                # Shuffle references to randomize order in prompt
                random.shuffle(references)
                
                print(f"\n  Combine-With-Best {i+1}: {len(references)} references (best + representatives)")
                
                for j, p in enumerate(references, 1):
                    role = "BEST" if p == best else f"Representative {j}"
                    print(f"    Reference {j} ({role}): {p.algorithm_name} (objective_value: {p.objective_value:.4f})")
                
                child = self.apply_combine(references, operator_label="combine_best")
                if child is None:
                    print(f"  Discarded: no usable combine_best candidate")
                else:
                    candidate.append(child)
                    try:
                        self._candidate_context[child.get_id()] = "COMBINE-WITH-BEST (GLOBAL)"
                    except Exception:
                        pass
        else:
            print(f"\n[COMBINE WITH BEST] Skipped: no global best available")
        
        # Diverge operator
        print(f"\n[DIVERGE] Generating {explore_candidate_count} candidate")
        for i in range(explore_candidate_count):
            # Check budget before each combine
            if self._check_llm_budget_exceeded():
                print(f"\n  [BUDGET EXCEEDED] Stopping Layer 3 operations (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
                return candidate
            
            # Diverge: best + (diverge_num_references - 1) random cluster reps (best always forced in L3)
            need = min(self.config.diverge_num_references, max(1, len(representatives)))
            if need <= 0:
                print("  [SKIPPED] Not enough representatives for diverge")
                continue
            # Diverge always includes global best (paper: a* in m_div).
            references = []
            pool = list(representatives)
            if best is not None:
                references.append(best)
                if best in pool:
                    pool.remove(best)
            remaining = max(0, need - len(references))
            if remaining > 0:
                references += self.select_references(pool, remaining)
            
            # Skip if we don't have at least 2 references for combine
            if len(references) < 2:
                print("  [SKIPPED] Not enough references for diverge (need at least 2)")
                continue
            
            # Shuffle references to randomize order in prompt
            random.shuffle(references)
            
            print(f"\n  Diverge {i+1}: {len(references)} references (representatives/global-best mix)")
            
            for j, p in enumerate(references, 1):
                role = "BEST (diverge)" if p == best else f"Representative {j}"
                print(f"    Reference {j} ({role}): {p.algorithm_name} (objective_value: {p.objective_value:.4f})")
            
            child = self.apply_diverge(references, operator_label="diverge")
            if child is None:
                print(f"  Discarded: no usable diverge candidate")
            else:
                candidate.append(child)
                try:
                    self._candidate_context[child.get_id()] = "DIVERGE"
                except Exception:
                    pass
        
        print(f"\n{'='*80}")
        print(f"LAYER 3 COMPLETE: {len(candidate)} candidate generated")
        print(f"{'='*80}")
        return candidate
    
    def update_archive_with_candidates(self, candidate: List[CandidateAlgorithm]):
        """Update archive with candidate - add all successful ones (deduplication handles similarity)"""
        print(f"\n{'='*80}")
        print(f"ARCHIVE UPDATE")
        print(f"{'='*80}")
        print(f"Processing {len(candidate)} candidate")
        print(f"Current archive size: {len(self.archive)}")
        
        n_added = 0
        n_failed = 0
        
        for idx, child in enumerate(candidate, 1):
            print(f"\n[Candidate {idx}/{len(candidate)}] {child.algorithm_name}")
            
            # Get detailed operation info
            operation = getattr(child, "operation", None)
            if operation:
                # We have specific operation tag
                print(f"  Operation: {operation}")
            else:
                # Fallback to generic labels based on reference count
                op_label = "single_reference" if getattr(child, "reference_ids", None) and len(child.reference_ids) == 1 else ("multi_reference" if getattr(child, "reference_ids", None) and len(child.reference_ids) > 1 else "create")
                print(f"  Origin: {op_label}")
            
            # Safe objective_value print
            if child.objective_value is None or child.objective_value == float('inf'):
                print("  Objective Value: FAILED")
            else:
                print(f"  Objective Value: {child.objective_value:.4f}")
            
            # Add all successful candidate to archive (no replacement logic)
            if self.archive.add(child):
                n_added += 1
                print(f"  [ADDED] Added to archive")
            else:
                n_failed += 1
                print(f"  [DISCARDED] Failed (objective_value=inf)")
        
        print(f"\n{'='*80}")
        print(f"ARCHIVE UPDATE SUMMARY")
        print(f"{'='*80}")
        print(f"  Added: {n_added}")
        print(f"  Discarded: {n_failed}")
        print(f"  New archive size: {len(self.archive)}")
        print(f"{'='*80}")
        
        # Deduplication - remove near-duplicates (always on)
        if len(self.archive) > 1:
            print(f"\n{'='*80}")
            print(f"ARCHIVE DEDUPLICATION (Two-Tier)")
            print(f"{'='*80}")
            print(f"Archive size before deduplication: {len(self.archive)}")
            print(f"Tier 1 (Strict): similarity >= {self.config.deduplication_similarity_threshold_strict:.4f} -> always remove")
            print(f"Tier 2 (Moderate): similarity >= {self.config.deduplication_similarity_threshold_moderate:.4f} AND obj_val_diff <= threshold -> remove")
            print(f"Objective Value threshold (Tier 2, absolute): {self.config.deduplication_obj_val_threshold:.4f}")
            
            # Get embeddings for current archive
            archive_candidates = list(self.archive)
            archive_embeddings = self.get_embeddings_from_candidates(archive_candidates)
            
            # Remove duplicates using two-tier logic
            n_removed, removed_indices = self.archive.remove_duplicates(
                archive_embeddings,
                self.config.deduplication_similarity_threshold_strict,
                self.config.deduplication_similarity_threshold_moderate,
                self.config.deduplication_obj_val_threshold,
                device=self.device
            )
            
            # Note: Embeddings are stored on CandidateAlgorithm objects; after removal
            # from the archive, they won't be referenced anymore. If a future
            # cache clearing API is added to the embedding system, it can be
            # invoked here using removed_indices -> candidate IDs.
            
            print(f"Removed: {n_removed} duplicates")
            print(f"[COMPLETED] Deduplication complete")
            print(f"New archive size: {len(self.archive)}")
            print(f"{'='*80}")
    
    def check_convergence(self) -> bool:
        """Check if search has converged"""
        if len(self.best_obj_val_history) < 2:
            return False
        
        # Check if best objective_value improved
        if self.best_obj_val_history[-1] < self.best_obj_val_history[-2]:
            self.convergence_counter = 0
        else:
            self.convergence_counter += 1
        
        return self.convergence_counter >= self.config.convergence_patience
    
    def log_generation_summary(self, iter_candidates: Optional[List[CandidateAlgorithm]] = None):
        """Log iteration summary.

        Args:
            iter_candidates: Candidates generated in the current iteration. Used to
                report the best algorithm of this iteration separately from the
                best-so-far algorithm in the archive.
        """
        best = self.archive.get_best()
        # Determine best-of-this-iteration from successful candidates generated this iter
        iter_best = None
        if iter_candidates:
            successful = [c for c in iter_candidates
                          if c is not None and c.objective_value is not None
                          and c.objective_value != float('inf')]
            if successful:
                iter_best = min(successful, key=lambda c: c.objective_value)

        if best is None:
            print(f"\n{'='*80}")
            print(f"ITERATION {self.iteration} SUMMARY | Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg}")
            print(f"{'='*80}")
            print("Archive size: 0 (no working algorithms)")
            print(f"Best-so-far objective_value: {self.best_obj_val_so_far}")
            print(f"{'='*80}\n")
            self.best_obj_val_history.append(float('inf'))
            self.archive_size_history.append(0)
            return
        
        print(f"\n{'='*80}")
        print(f"ITERATION {self.iteration} SUMMARY | Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg}")
        print(f"{'='*80}")
        print(f"Archive size: {len(self.archive)}")
        if iter_best is not None:
            print(f"Best objective_value (this iteration): {iter_best.objective_value:.4f}")
            print(f"Best algorithm (this iteration): {iter_best.algorithm_name}")
        else:
            print("Best objective_value (this iteration): N/A (no successful candidates)")
            print("Best algorithm (this iteration): N/A")
        print(f"Best-so-far objective_value: {self.best_obj_val_so_far:.4f}")
        print(f"Best algorithm (so far): {best.algorithm_name}")
        print(f"{'='*80}\n")
        
        # Track history (per-iteration)
        self.best_obj_val_history.append(best.objective_value)
        self.archive_size_history.append(len(self.archive))
        # Track and log the best algorithm for this iteration.
        self.best_per_iteration.append(best)
        self._append_best_log(best)
    
    def plot_results(self):
        """Generate the composite convergence plot (plots.pdf)."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Plot 1: Best-so-far objective_value by Evaluated Algorithms (PRIMARY)
        if self.convergence_history:
            llm_calls = [c for c, f in self.convergence_history]
            objectives = [f if f != float('inf') else None for c, f in self.convergence_history]
            axes[0].plot(llm_calls, [v if v is not None else float('nan') for v in objectives],
                        'b-', linewidth=2)
            axes[0].set_xlabel('Evaluated Algorithms')
            axes[0].set_ylabel('Best-So-Far Objective Value (training set)')
            axes[0].set_title('Convergence by Evaluated Algorithms')
            axes[0].grid(True)

        # Plot 2: Best objective_value per iteration (iter 0 = end of init)
        if self.best_obj_val_history:
            axes[1].plot(self.best_obj_val_history, marker='o')
            axes[1].set_xlabel('Iteration')
            axes[1].set_ylabel('Best Objective Value (training set)')
            axes[1].set_title('Best Objective Value per Iteration')
            axes[1].grid(True)

        # Plot 3: Archive size over iterations
        if self.archive_size_history:
            axes[2].plot(self.archive_size_history, marker='s', color='orange')
            axes[2].axhline(y=self.config.max_archive_size, color='r', linestyle='--', label='Max Size')
            axes[2].set_xlabel('Iteration')
            axes[2].set_ylabel('Archive Size')
            axes[2].set_title('Archive Growth')
            axes[2].legend()
            axes[2].grid(True)

        plt.tight_layout()
        plot_path = os.path.join(self.run_dir, 'plots.pdf')
        plt.savefig(plot_path, format='pdf', bbox_inches='tight')
        print(f"Saved convergence plot: {plot_path}")
        plt.close()
    
    def run(self, resume_data: dict = None, checkpoint_callback=None):
        """Main search loop
        
        Args:
            resume_data: If provided, resume from this checkpoint instead of
                starting fresh. Dict produced by _get_run_checkpoint_data().
            checkpoint_callback: Callable(atlas_instance), required when
                checkpointing is enabled, invoked
                at the beginning of each iteration (before any work is done)
                and around the single locked test evaluation so the caller can
                persist the full experiment checkpoint. The first invocation
                captures the initialized archive.
                Receives ``self`` as the argument.
        """
        if (
            getattr(self.config, 'enable_checkpointing', True)
            and checkpoint_callback is None
        ):
            raise ValueError(
                "enable_checkpointing=True requires a checkpoint_callback so "
                "the locked held-out evaluation can be durably marked before "
                "it starts. Use the public multi-run runner or disable "
                "checkpointing for direct ATLASSearch.run() calls."
            )

        _is_resuming = resume_data is not None

        if _is_resuming:
            # ====== RESUME PATH ======
            print(f"\n{'='*80}")
            print(f"[CHECKPOINT] Resuming from checkpoint...")
            print(f"{'='*80}")

            # Restore all run-level state including archive
            self._restore_run_from_checkpoint(resume_data)

            # Recompute embeddings for restored archive (deterministic, ~1-2 sec)
            archive_candidates = list(self.archive)
            if archive_candidates:
                print(f"[CHECKPOINT] Recomputing embeddings for {len(archive_candidates)} algorithms...")
                self.compute_and_store_embeddings(archive_candidates)
                print(f"[CHECKPOINT] Embeddings ready")

        else:
            # ====== FRESH START PATH ======
            # Reset token tracker at start of run (for OpenAI/Azure token counting)
            if self.config.api_provider.lower() in ("openai", "azure"):
                reset_token_tracker()
            self._token_budget_announced = False
            
            # Generate and evaluate the initial archive
            active_set = self.generate_initial_set()
            
            # Add to archive (evaluation already done during generation)
            for ind in active_set:
                self.archive.add(ind)
            
            print(f"\nInitial archive size: {len(self.archive)}")

        # Recovery: If archive is empty, attempt repair on failed initial candidates
        # (Only meaningful for fresh starts — resumed archives are never empty)
        if not _is_resuming and len(self.archive) == 0:
            print("\n[Recovery] All initial algorithms failed. Attempting repair on failed candidates...")
            repaired: List[CandidateAlgorithm] = []
            for ind in active_set:
                if ind.objective_value is None or ind.objective_value == float('inf'):
                    try:
                        # Track repair attempt (initial-recovery path)
                        self.repair_attempts += 1
                        _init_repair_error_class = self._classify_repair_error(ind)
                        self._record_repair_attempt(_init_repair_error_class)
                        # Increment operator count for tracking
                        self._increment_llm_call_count()
                        
                        # Build repair input from the recorded evaluation failure.
                        error_info = {
                            "error": getattr(ind, "error_message", None) or "Unknown error",
                            "traceback": getattr(ind, "error_traceback", None),
                            "is_timeout": bool(getattr(ind, "is_timeout", False)),
                            "is_memory_limit": bool(getattr(ind, "is_memory_limit", False)),
                            "memory_limit_mb": getattr(self.config, 'max_memory_per_worker_mb', 0),
                        }

                        algo, prompt = repair_algorithm(
                            ind,
                            error_info,
                            temperature=LLM_TEMPERATURE,
                            problem_type=self.config.problem_type,
                            llm_model=self.config.model,
                            system_message=self.config.system_message,
                            show_prompt=self.config.show_prompts,
                            show_generated_algorithms=self.config.show_generated_algorithms,
                            use_openai_priority=self.config.use_openai_priority,
                            api_provider=self.config.api_provider,
                            reasoning_effort=self.config.reasoning_effort,
                            log_reasoning_summary=self.config.log_reasoning_summary,
                            model_family=self.config.llm_model_family,
                            max_output_tokens=self.config.max_output_tokens,
                            diagnostic_sink=(
                                self._append_llm_diagnostic
                                if self.config.log_reasoning_summary else None
                            ),
                        )
                        self.last_generation_prompt = prompt
                        self._capture_reasoning("repair")
                        code = validate_code(algo.python_code, self.config.problem_type)
                        new_ind = CandidateAlgorithm(
                            algorithm_name=algo.algorithm_name,
                            description=algo.description,
                            python_code=code,
                            iteration=0,
                            reference_ids=[ind.get_id()],
                        )
                        # Tag as repair operation
                        new_ind.operation = "repair"
                        # Set tracking metadata
                        self._set_tracking_metadata(new_ind)
                        
                        # Evaluate repaired
                        results = self.persistent_evaluator.evaluate(new_ind.python_code)
                        if results.get("success") and results.get("instances", 0) > 0:
                            new_ind.objective_value = results.get("objective_value", float("inf"))
                            new_ind.avg_cost = results.get("avg", float("inf"))
                            new_ind.std_cost = results.get("std", 0.0)
                            new_ind.min_cost = results.get("min")
                            new_ind.max_cost = results.get("max")
                            new_ind.valid_instances = results.get("instances", 0)
                            new_ind.error_message = None
                            # Track successful repair (initial-recovery path)
                            self.repair_successes += 1
                            self._record_repair_success(_init_repair_error_class)
                            # Export successful repair candidate
                            if getattr(self.config, 'export_algorithm_repository', True):
                                try:
                                    self._export_algorithm_to_json(new_ind, "repair", None)
                                except Exception as _e:
                                    if self.config.verbose:
                                        print(f"[Export] Skipped export for {new_ind.algorithm_name}: {_e}")
                            repaired.append(new_ind)
                            self._finalize_evaluation(
                                new_ind, "repair", indent="  ",
                                success_prefix="[REPAIR SUCCESS] Generated:",
                                failure_prefix="[REPAIR FAILED]",
                            )
                        else:
                            new_ind.objective_value = float("inf")
                            new_ind.error_message = results.get("error", "Repair evaluation failed")
                            self._finalize_evaluation(
                                new_ind, "repair", indent="  ",
                                success_prefix="[REPAIR SUCCESS] Generated:",
                                failure_prefix="[REPAIR FAILED]",
                            )
                    except Exception as e:
                        print(f"  [REPAIR ERROR] {e}")
                        continue
            # Add any repaired candidates
            for r in repaired:
                self.archive.add(r)
            print(f"[Recovery] Archive size after repair: {len(self.archive)}")
            # Compute embeddings for repaired candidates
            if repaired:
                self.compute_and_store_embeddings(repaired)
            if len(self.archive) == 0:
                print("[Abort] No working algorithms after repair. Ending run early.")
                self.cleanup()
                raise RuntimeError(
                    "ATLAS produced no valid training algorithm after repair; "
                    "the held-out test was not evaluated."
                )
        
        # Deduplication on initial archive - remove near-duplicates before first iteration
        # (Skip when resuming — deduplication was already done before checkpoint)
        if not _is_resuming and len(self.archive) > 1:
            print(f"\n{'='*80}")
            print(f"INITIAL ARCHIVE DEDUPLICATION (Two-Tier)")
            print(f"{'='*80}")
            print(f"Archive size before deduplication: {len(self.archive)}")
            print(f"Tier 1 (Strict): similarity >= {self.config.deduplication_similarity_threshold_strict:.4f} -> always remove")
            print(f"Tier 2 (Moderate): similarity >= {self.config.deduplication_similarity_threshold_moderate:.4f} AND obj_val_diff <= threshold -> remove")
            print(f"Objective Value threshold (Tier 2, absolute): {self.config.deduplication_obj_val_threshold:.4f}")
            
            # Get embeddings for current archive
            archive_candidates = list(self.archive)
            archive_embeddings = self.get_embeddings_from_candidates(archive_candidates)
            
            # Remove duplicates using two-tier logic
            n_removed, removed_indices = self.archive.remove_duplicates(
                archive_embeddings,
                self.config.deduplication_similarity_threshold_strict,
                self.config.deduplication_similarity_threshold_moderate,
                self.config.deduplication_obj_val_threshold,
                device=self.device
            )
            
            print(f"Removed: {n_removed} duplicates")
            print(f"[COMPLETED] Initial deduplication complete")
            print(f"New archive size: {len(self.archive)}")
            print(f"{'='*80}")
        
        # Main search loop (LLM-call based termination)
        # Continue until we've used all allocated LLM calls
        while not self._check_llm_budget_exceeded():
            # --- Checkpoint save (beginning of iteration, before any work) ---
            # First invocation captures the initialized archive (or restored state
            # on resume), protecting against crashes during the first iteration.
            if checkpoint_callback and getattr(self.config, 'enable_checkpointing', True):
                try:
                    checkpoint_callback(self)
                except Exception as _ckpt_err:
                    print(f"[CHECKPOINT] Warning: failed to save checkpoint: {_ckpt_err}")

            self.iteration += 1
            
            print(f"\n{'='*80}")
            print(f"ITERATION {self.iteration} | Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg}")
            print(f"{'='*80}")
            
            # Ensure all archive candidates have embeddings; compute only missing ones
            archive_candidates = list(self.archive)
            if archive_candidates:
                try:
                    self.compute_and_store_embeddings(archive_candidates)
                except Exception as _e:
                    if self.config.verbose:
                        print(f"[Embed] Warning computing missing archive embeddings: {_e}")
            # Get embeddings for the current archive from the candidates themselves
            archive_embeddings = self.get_embeddings_from_candidates(archive_candidates)
            
            # Selection: Form three-layer working set (all 3 layers always run)
            print(f"\n{'='*80}")
            print(f"THREE-LAYER SELECTION")
            print(f"{'='*80}")
            
            # Layer 1: select elite group members (BEST + k-NN)
            elite_group_members, elite_group_indices = self.select_elite_group(archive_embeddings)
            print(f"\n[ELITE GROUP MEMBERS] Best + k-Nearest Neighbors")
            print(f"  Count: {len(elite_group_members)}")
            for i, member in enumerate(elite_group_members, 1):
                role = "(BEST)" if i == 1 else "(k-NN)"
                print(f"  {i}. {member.algorithm_name} {role} - objective_value: {member.objective_value:.4f}")
            
            # Layers 2/3: cluster archive
            representatives, all_members = self.select_cluster_representatives(archive_embeddings, elite_group_indices)
            
            print(f"\n[CLUSTER REPRESENTATIVES]")
            print(f"  Number of clusters: {len(representatives)}")
            for i, (representative, members) in enumerate(zip(representatives, all_members), 1):
                print(f"\n  Cluster {i}:")
                print(f"    Representative: {representative.algorithm_name} (objective_value: {representative.objective_value:.4f})")
                print(f"    Members: {len(members)}")
                for j, mem in enumerate(members, 1):
                    marker = "[REP] " if mem == representative else "      "
                    print(f"      {marker} {j}. {mem.algorithm_name} (objective_value: {mem.objective_value:.4f})")
            
            print(f"\n{'='*80}")
            
            # Refinement: Multi-level operators
            print(f"\n{'='*80}")
            print(f"MULTI-LEVEL REFINEMENT")
            print(f"{'='*80}")
            candidate = []
            # Reset operation context for this iteration (used to print objective_value with operator)
            self._candidate_context = {}
            
            # Layer 1: Elite group operations (BEST + k-NN intensification)
            candidate.extend(self.layer1_elite_group_operations(elite_group_members))
            
            # Check budget before Layer 2
            if self._check_llm_budget_exceeded():
                print(f"\n[BUDGET EXCEEDED] Skipping remaining levels (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
            else:
                # Layer 2: Distributed Local Refiner operations (within-cluster refinement)
                candidate.extend(self.layer2_distributed_local_refiner_operations(representatives, all_members))
                
                # Check budget before Layer 3
                if self._check_llm_budget_exceeded():
                    print(f"\n[BUDGET EXCEEDED] Skipping Layer 3 (Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg})")
                else:
                    # Layer 3: Cross-Cluster operations (cross-cluster)
                    candidate.extend(self.layer3_cross_cluster_operations(representatives))
            
            print(f"\n{'='*80}")
            print(f"OPERATOR SUMMARY")
            print(f"{'='*80}")
            print(f"Total candidate generated: {len(candidate)}")
            print(f"{'='*80}")
            
            if not candidate:
                print("  WARNING: No candidate generated this iteration!")
                continue
            
            # Compute and store embeddings for candidate directly on CandidateAlgorithm objects
            print(f"\n{'='*80}")
            print(f"COMPUTING EMBEDDINGS FOR CANDIDATES")
            print(f"{'='*80}")
            print(f"Generating embeddings for {len(candidate)} candidate...")
            # Filter for successful candidate only
            successful_candidates = [child for child in candidate if child.objective_value is not None and child.objective_value != float('inf')]
            if successful_candidates:
                self.compute_and_store_embeddings(successful_candidates)
            print(f"[COMPLETED] Embeddings computed for {len(successful_candidates)} successful candidate")
            print(f"{'='*80}")

            # Print operation results with objective_value (already evaluated during generation)
            print(f"\n{'='*80}")
            print(f"OPERATION RESULTS (with objective_value)")
            print(f"{'='*80}")
            for i, child in enumerate(candidate, 1):
                # Get operation label from CandidateAlgorithm's operation field (preferred) or fallback to context dict
                operation = getattr(child, "operation", None)
                if operation:
                    # Map operation field to display label
                    label_map = {
                        "create": "INITIAL",
                        "improve": "IMPROVE",
                        "tune": "TUNE",
                        "simplify": "SIMPLIFY",
                        "combine": "COMBINE",
                        "diverge": "DIVERGE"
                    }
                    label = label_map.get(operation, operation.upper())
                else:
                    # Fallback to context dict (for backwards compatibility)
                    try:
                        label = self._candidate_context.get(child.get_id(), "UNKNOWN")
                    except Exception:
                        label = "UNKNOWN"
                
                if child.objective_value is None or child.objective_value == float('inf'):
                    print(f"  [{i}/{len(candidate)}] {label} -> {child.algorithm_name}: FAILED")
                else:
                    print(f"  [{i}/{len(candidate)}] {label} -> {child.algorithm_name}: objective_value={child.objective_value:.4f}")
            print(f"{'='*80}")
            
            # Update archive
            self.update_archive_with_candidates(candidate)
            
            # Archive pruning (if needed)
            if len(self.archive) > self.config.max_archive_size:
                print(f"\n{'='*80}")
                print(f"ARCHIVE PRUNING")
                print(f"{'='*80}")
                print(f"Archive size ({len(self.archive)}) > max size ({self.config.max_archive_size})")
                
                # Get embeddings for the current archive state before pruning
                archive_candidates = list(self.archive)
                archive_embeddings = self.get_embeddings_from_candidates(archive_candidates)

                # Identify elite group members before pruning to protect them from removal
                elite_group_indices = []
                try:
                    _elite_group_members, elite_group_indices = self.select_elite_group(archive_embeddings)
                    if elite_group_indices is None:
                        elite_group_indices = []
                except Exception:
                    elite_group_indices = []

                # Prune using cosine similarity on concatenated embeddings (GPU-accelerated)
                self.archive.prune_by_similarity(
                    archive_embeddings,
                    elite_group_indices,
                    device=self.device
                )
                
                print(f"[COMPLETED] Pruning complete")
                print(f"New archive size: {len(self.archive)}")
                print(f"{'='*80}")
            
            # Log summary
            self.log_generation_summary(iter_candidates=candidate)
            
            # Save archive periodically
            freq = getattr(self.config, 'periodic_archive_every', 5)
            if isinstance(freq, int) and freq and freq > 0 and self.iteration % freq == 0:
                archive_path = os.path.join(self.run_dir, f'archive_iter{self.iteration}.json')
                self.archive.save(archive_path)
                print(f"Saved archive: {archive_path}")
        
        # Finalize
        print(f"\n{'='*80}")
        print(f"EVOLUTION COMPLETE")
        print(f"{'='*80}")
        
        training_best = self.archive.get_best()
        if training_best is None:
            self.cleanup()
            raise RuntimeError(
                "ATLAS final archive is empty; the held-out test was not evaluated."
            )
        print(f"Final archive size: {len(self.archive)}")
        print(f"Best objective_value (training): {training_best.objective_value:.4f}")
        print(f"Best algorithm on training: {training_best.algorithm_name}")
        print(f"Total Evaluated Algorithms: {self.evaluated_alg_count}")
        print(f"Total LLM Call Attempts: {self.llm_call_count}")
        print(f"Iterations run: {self.iteration}")
        
        # Print repair statistics
        if self.repair_attempts > 0:
            repair_rate = (self.repair_successes / self.repair_attempts) * 100
            repair_summary = f"Repair statistics: {self.repair_successes}/{self.repair_attempts} successful ({repair_rate:.1f}%)"
        else:
            repair_summary = "Repair statistics: No repairs attempted"
        print(repair_summary)
        
        # Mirror the final summary block to atlas_run.log so it is persisted
        # alongside per-iteration logs (previously console-only).
        self._log_to_file(f"\n{'='*80}")
        self._log_to_file("EVOLUTION COMPLETE")
        self._log_to_file(f"{'='*80}")
        self._log_to_file(f"Final archive size: {len(self.archive)}")
        self._log_to_file(f"Best objective_value (training): {training_best.objective_value:.4f}")
        self._log_to_file(f"Best algorithm on training: {training_best.algorithm_name}")
        self._log_to_file(f"Total Evaluated Algorithms: {self.evaluated_alg_count}")
        self._log_to_file(f"Total LLM Call Attempts: {self.llm_call_count}")
        self._log_to_file(f"Iterations run: {self.iteration}")
        self._log_to_file(repair_summary)
        
        # Print token usage summary (OpenAI and Azure only)
        if self.config.api_provider.lower() in ("openai", "azure"):
            get_token_tracker().print_summary()
            tok_summary = get_token_tracker().get_summary()
            self._log_to_file(
                f"Token usage: input={tok_summary.get('input_tokens', 0):,}, "
                f"output={tok_summary.get('output_tokens', 0):,}, "
                f"total={tok_summary.get('total_tokens', 0):,}, "
                f"calls={tok_summary.get('call_count', 0)}"
            )
        self._log_to_file(f"{'='*80}")
        
        validation_enabled = getattr(
            self.config, 'validation_selection_enabled', True
        )
        selection_label = 'Validation' if validation_enabled else 'Training'

        # ========== POST-SEARCH SELECTION ==========
        print(f"\n{'='*80}")
        print(f"POST-SEARCH {selection_label.upper()} SELECTION")
        print(f"{'='*80}")
        selected, frozen_pool = self._run_post_search_validation_selection(
            checkpoint_callback=checkpoint_callback
        )

        # ========== LOCKED PRIMARY TEST EVALUATION ==========
        if selected is None:
            failure_reason = (
                "No frozen pool member succeeded on every validation instance; "
                "the run failed before test and no fallback was used."
                if validation_enabled else
                "No training-selected algorithm was available; the run failed "
                "before test."
            )
            test_results = self._not_attempted_test_result(
                failure_reason,
                getattr(self.config, 'test_set_n_instances', 31),
            )
            self._locked_test_algorithm_id = None
            self._locked_test_state = 'not_attempted'
            self._locked_test_results = test_results
            print(
                f"[{selection_label} Selection] FAILED: "
                "primary test was not touched"
            )
        else:
            selected_id = selected.get_id()
            print(
                f"[{selection_label} Selection] Selected {selected.algorithm_name} "
                f"({selected_id})"
            )
            if (
                self._locked_test_algorithm_id == selected_id
                and self._locked_test_state == 'completed'
                and isinstance(self._locked_test_results, dict)
            ):
                print(
                    "[CHECKPOINT] Reusing the completed locked test outcome; "
                    "the selected algorithm is not evaluated again."
                )
                test_results = self._locked_test_results
            elif (
                self._locked_test_algorithm_id == selected_id
                and self._locked_test_state == 'started'
            ):
                test_results = self._interrupted_locked_test_result()
                self._locked_test_state = 'completed'
                self._locked_test_results = test_results
            else:
                self._locked_test_algorithm_id = selected_id
                self._locked_test_state = 'started'
                self._locked_test_results = None
                if getattr(self.config, 'enable_checkpointing', True):
                    try:
                        checkpoint_callback(self)
                    except Exception as _ckpt_err:
                        self.cleanup()
                        raise RuntimeError(
                            "Refusing to start the locked primary-test evaluation "
                            "because its at-most-once marker could not be persisted."
                        ) from _ckpt_err

                # Only after the durable at-most-once marker exists may the
                # locked split be materialized. Persist its complete
                # instance/reference binding before candidate execution.
                test_manifest = dict(
                    self.persistent_evaluator.get_split_manifest('test')
                )
                self._bind_or_verify_split_manifest('test', test_manifest)
                self._save_post_search_artifacts()
                if getattr(self.config, 'enable_checkpointing', True):
                    checkpoint_callback(self)

                test_results = self._evaluate_best_on_test_set(selected)
                # Preserve explicit evaluator states such as instance-generation
                # failure or unknown submission status. Reaching this call does
                # not prove that any individual instance was submitted.
                test_results.setdefault('evaluation_state', 'completed')
                test_results.setdefault('evaluation_attempted', True)
                self._locked_test_state = 'completed'
                self._locked_test_results = test_results
                if getattr(self.config, 'enable_checkpointing', True):
                    try:
                        checkpoint_callback(self)
                    except Exception as _ckpt_err:
                        self.cleanup()
                        raise RuntimeError(
                            'The locked test completed, but its outcome could '
                            'not be durably checkpointed. It will not be re-run; '
                            'a resume must retain an interrupted/unknown status.'
                        ) from _ckpt_err

            if 'evaluation_state' not in test_results:
                test_results['evaluation_state'] = 'completed'
            if 'evaluation_attempted' not in test_results:
                test_results['evaluation_attempted'] = (
                    None if test_results['evaluation_state'] == 'interrupted' else True
                )
            self._record_primary_test_artifacts(
                selected, frozen_pool, test_results
            )

        # Re-read the frozen archive's training best so every final artifact
        # describes the same post-search snapshot.
        training_best = self.archive.get_best() or training_best
        test_block = self._build_test_output_block(test_results)
        selected_record = next(
            (
                record for record in (self._validation_selection or {}).get('records', [])
                if selected is not None
                and record.get('algorithm_id') == selected.get_id()
            ),
            {},
        )
        self.final_run_outcome = {
            'selection_success': selected is not None,
            'selection_set': (
                'validation'
                if getattr(self.config, 'validation_selection_enabled', True)
                else 'training'
            ),
            'selected_algorithm_id': selected.get_id() if selected is not None else None,
            'selected_algorithm_name': selected.algorithm_name if selected is not None else None,
            'selected_code_sha256': (
                code_sha256(selected.python_code) if selected is not None else None
            ),
            'selected_training_fitness': (
                float(selected.objective_value) if selected is not None else None
            ),
            'selected_validation_score_pct': selected_record.get(
                'validation_score_pct'
            ),
            'test': test_block,
        }
        self._save_validation_selected_output(training_best, selected, test_results)

        # Persist the completed canonical outcome before non-essential exports.
        if checkpoint_callback and getattr(self.config, 'enable_checkpointing', True):
            try:
                checkpoint_callback(self)
            except Exception as _ckpt_err:
                print(
                    "[CHECKPOINT] Warning: could not persist the completed "
                    f"post-search outcome: {_ckpt_err}"
                )

        # Export final archive snapshot (surviving algorithms) for reuse.
        # The standalone final_archive.json was retired in favour of
        # Final_archive_repository/<problem>/<run_id>/, which contains a
        # per-algorithm JSON plus an archive_index.json with the same
        # information.
        try:
            self._export_final_archive_repository()
        except Exception as _e:
            if self.config.verbose:
                print(f"[FinalArchive] Export skipped: {_e}")

        # Generate plots
        if self.config.plot_results:
            self.plot_results()
        # Save convergence artifacts in the run folder (guarded by flags)
        self._save_convergence_artifacts()

        # Export algorithm generation timeline to Excel/CSV
        self._export_algorithm_timeline()

        # Save repair statistics (per-run, granular by error class)
        self._save_repair_statistics()
        
        # Save token usage independently of test set (covers full run: init + search)
        if self.config.api_provider.lower() in ("openai", "azure"):
            self._save_token_usage()
        
        # Export the exact pre-validation pool. Secondary repertoire test
        # evaluation is disabled by default and can never change the primary
        # validation-selected algorithm or its locked test outcome.
        test_results_by_id = self._evaluate_optional_frozen_repertoire(
            frozen_pool,
            selected,
            test_results,
            checkpoint_callback=checkpoint_callback,
        )
        self._export_frozen_validation_pool(frozen_pool, test_results_by_id)

        # Cleanup persistent evaluator
        self.cleanup()
        
        # A failed validation selection has no deployable algorithm. Returning
        # the training best here would expose an easy-to-misuse implicit
        # fallback to direct callers even if persisted artifacts were correct.
        return selected
    
    def _save_token_usage(self):
        """Save token usage summary to token_usage.json in the run directory.
        
        Called at end of run() so token data is always available for
        multi-run aggregation.
        """
        import json
        tracker = get_token_tracker()
        summary = tracker.get_summary()
        token_path = os.path.join(self.run_dir, 'token_usage.json')
        with open(token_path, 'w') as f:
            json.dump(summary, f, indent=2)
        if self.config.verbose:
            print(f"[Token Usage] Saved: {token_path}")

    def _export_algorithm_timeline(self):
        """Export algorithm generation timeline to Excel and CSV files.
        
        Creates a chronological log of all generated algorithms with columns:
        - Evaluated_Algorithm: evaluated-algorithm number (objective_value evaluation number)
        - Iteration: Iteration number when algorithm was created
        - Algorithm_ID: Unique ID of the algorithm
        - Algorithm_Name: Name of the algorithm
        - Objective Value: Objective Value value (None if failed)
        - Operator: Operator that generated it (create, diverge, combine, etc.)
        - Timestamp: When it was generated
        """
        if not self.algorithm_generation_log:
            print("[Timeline] No algorithms generated, skipping timeline export")
            return
        
        try:
            import pandas as pd
            
            # Create DataFrame from log
            df = pd.DataFrame(self.algorithm_generation_log)
            
            # Reorder columns for clarity (include evaluated_alg as first column)
            columns = ['evaluated_alg', 'iteration', 'algorithm_id', 'algorithm_name', 'objective_value', 'operator', 'timestamp']
            # Filter to only columns that exist (for backward compatibility)
            columns = [c for c in columns if c in df.columns]
            df = df[columns]
            df.columns = [c.replace('_', ' ').title().replace(' ', '_') for c in columns]
            
            # Save to CSV
            csv_path = os.path.join(self.run_dir, 'algorithm_generation_timeline.csv')
            df.to_csv(csv_path, index=False)
            print(f"\n[Timeline] Saved algorithm timeline (CSV): {csv_path}")
            
            # Try to save to Excel if openpyxl is available
            try:
                excel_path = os.path.join(self.run_dir, 'algorithm_generation_timeline.xlsx')
                df.to_excel(excel_path, index=False, sheet_name='Algorithm Timeline')
                print(f"[Timeline] Saved algorithm timeline (Excel): {excel_path}")
            except ImportError:
                print("[Timeline] Excel export skipped (openpyxl not installed, CSV saved)")
            except Exception as e:
                print(f"[Timeline] Excel export failed: {e} (CSV saved)")
        
        except Exception as e:
            print(f"[Timeline] Warning: Could not export algorithm timeline: {e}")
    
    @staticmethod
    def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
        """Atomically replace a JSON artifact, leaving no partial final file."""
        tmp_path = path + '.tmp'
        try:
            with open(tmp_path, 'w', encoding='utf-8') as stream:
                json.dump(
                    to_strict_json_value(payload),
                    stream,
                    indent=2,
                    default=str,
                    allow_nan=False,
                )
            os.replace(tmp_path, path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def _frozen_pool_with_candidates(self) -> List[Dict[str, Any]]:
        """Reattach frozen pool metadata to candidates in the restored archive."""

        by_id = {candidate.get_id(): candidate for candidate in self.archive}
        pool: List[Dict[str, Any]] = []
        missing = []
        for frozen in self._validation_pool_spec:
            algorithm_id = frozen.get('algorithm_id')
            candidate = by_id.get(algorithm_id)
            if candidate is None:
                missing.append(algorithm_id)
                continue
            current_code_hash = code_sha256(candidate.python_code)
            frozen_code_hash = frozen.get('code_sha256')
            if current_code_hash != frozen_code_hash:
                raise RuntimeError(
                    "Frozen validation candidate source changed across resume: "
                    f"algorithm_id={algorithm_id!r}, "
                    f"frozen_sha256={frozen_code_hash!r}, "
                    f"current_sha256={current_code_hash!r}"
                )
            pool.append({**frozen, 'candidate': candidate})
        if missing:
            raise RuntimeError(
                "Frozen validation pool cannot be reconstructed from the final "
                f"archive; missing algorithm IDs: {missing}"
            )
        return pool

    def _freeze_post_search_selection_pool(self) -> List[Dict[str, Any]]:
        """Freeze the training-derived elite-and-representative selection pool."""

        if self._validation_pool_spec:
            return self._frozen_pool_with_candidates()

        archive_candidates = list(self.archive)
        if not archive_candidates:
            raise RuntimeError("Final archive contains no training-valid algorithm")
        invalid_archive_ids = [
            candidate.get_id() for candidate in archive_candidates
            if candidate.objective_value is None
            or not math.isfinite(float(candidate.objective_value))
        ]
        if invalid_archive_ids:
            raise RuntimeError(
                "The raw final archive contains algorithms without finite "
                "training objectives; refusing to silently filter the archive "
                f"before validation-pool clustering: {invalid_archive_ids}"
            )
        archive_ids = [candidate.get_id() for candidate in archive_candidates]
        if len(set(archive_ids)) != len(archive_ids):
            raise RuntimeError(
                "The raw final archive contains duplicate algorithm IDs; "
                "validation-pool membership would be ambiguous"
            )

        # Search already applies the configured archive deduplication after
        # every update. Post-search selection must not mutate that final archive.
        missing_embeddings = [
            candidate for candidate in archive_candidates
            if getattr(candidate, 'embedding', None) is None
        ]
        if missing_embeddings:
            self.compute_and_store_embeddings(missing_embeddings)
        if any(
            getattr(candidate, 'embedding', None) is None
            for candidate in archive_candidates
        ):
            raise RuntimeError(
                'Final archive contains an algorithm without a computed '
                'embedding; refusing to construct an ambiguous validation pool'
            )
        embeddings = self.get_embeddings_from_candidates(archive_candidates)

        ranked = sorted(
            archive_candidates,
            key=lambda candidate: (
                float(candidate.objective_value),
                code_sha256(candidate.python_code),
                candidate.get_id(),
            ),
        )
        training_rank = {
            candidate.get_id(): index + 1 for index, candidate in enumerate(ranked)
        }
        training_best_id = ranked[0].get_id()

        # Recompute the final elite group against this exact immutable archive
        # snapshot. Search-time indices may refer to a differently filtered
        # archive view and are therefore not reused here.
        from framework.similarity_metrics import calculate_similarity_to_pool_gpu
        best_index = next(
            index for index, candidate in enumerate(archive_candidates)
            if candidate.get_id() == training_best_id
        )
        similarities = calculate_similarity_to_pool_gpu(
            embeddings[best_index:best_index + 1],
            embeddings,
            device=self.device,
        )
        other_indices = [
            index for index in range(len(archive_candidates))
            if index != best_index
        ]
        other_indices.sort(
            key=lambda index: (
                -float(similarities[index]),
                float(archive_candidates[index].objective_value),
                code_sha256(archive_candidates[index].python_code),
                archive_candidates[index].get_id(),
            )
        )
        final_elite_neighbor_count = max(
            0, int(getattr(self.config, 'validation_elite_neighbors', 4))
        )
        elite_indices = [best_index] + other_indices[:final_elite_neighbor_count]
        elite_members = [archive_candidates[index] for index in elite_indices]
        cluster_representatives: List[CandidateAlgorithm] = []
        cluster_numbers: Dict[str, int] = {}

        archive_context = []
        for index, candidate in enumerate(archive_candidates):
            embedding_bytes = np.asarray(
                embeddings[index], dtype='<f8'
            ).tobytes(order='C')
            archive_context.append({
                'algorithm_id': candidate.get_id(),
                'algorithm_name': candidate.algorithm_name,
                'training_rank': training_rank[candidate.get_id()],
                'training_objective': float(candidate.objective_value),
                'code_sha256': code_sha256(candidate.python_code),
                'embedding_sha256': hashlib.sha256(embedding_bytes).hexdigest(),
            })
        clustering_context: Dict[str, Any] = {
            'status': 'not_run_small_archive',
            'reason': 'elite group already contains the complete archive',
            'clusters': [],
        }

        # Silhouette clustering is undefined for very small archives. When the
        # five-member k-NN set already covers the archive, no additional cluster
        # representative can enlarge the union. A larger archive that cannot
        # satisfy the configured clustering lower bound is an invalid protocol
        # configuration; never silently enlarge the configured final elite set.
        if len(archive_candidates) <= final_elite_neighbor_count + 1:
            pass
        elif len(archive_candidates) <= max(2, int(self.config.auto_k_min)):
            raise RuntimeError(
                "Final archive is too small for the configured semantic "
                f"clustering lower bound (size={len(archive_candidates)}, "
                f"auto_k_min={self.config.auto_k_min}) but larger than the "
                "configured final elite set; refusing to change the "
                "validation-pool rule"
            )
        else:
            try:
                # Freeze the final clustering exactly as computed on the full
                # archive. The ordinary search-time Layer 2/3 helper removes
                # elite neighbors and may reselect their cluster representatives;
                # that behavior is useful during synthesis but would silently
                # change the prespecified post-search validation pool.
                _medoids, all_members = kmedoids_auto_clustering(
                    archive_candidates,
                    embeddings,
                    elite_group_indices=[],
                    min_k=self.config.auto_k_min,
                    max_k=self.config.auto_k_max,
                    min_cluster_size=self.config.min_cluster_size,
                    n_init=self.config.kmedoids_n_init,
                    max_iter=self.config.kmedoids_max_iter,
                    device=self.device,
                )
            except Exception as exc:
                raise RuntimeError(
                    "Final semantic clustering failed; refusing to change the "
                    "prespecified validation-pool rule"
                ) from exc

            clustered_ids = [
                member.get_id()
                for members in all_members
                for member in members
            ]
            if (
                len(_medoids) != len(all_members)
                or len(clustered_ids) != len(archive_ids)
                or set(clustered_ids) != set(archive_ids)
            ):
                raise RuntimeError(
                    "Final semantic clustering did not return an exact partition "
                    "of the raw final archive; refusing to construct an ambiguous "
                    "validation pool"
                )

            best_cluster_index = next(
                (
                    cluster_index
                    for cluster_index, members in enumerate(all_members, start=1)
                    if any(member.get_id() == training_best_id for member in members)
                ),
                None,
            )
            if best_cluster_index is None:
                raise RuntimeError(
                    "Final semantic clustering did not contain the training-best "
                    "algorithm; refusing to construct an ambiguous validation pool"
                )

            medoid_ids = [medoid.get_id() for medoid in _medoids]
            clustering_context = {
                'status': 'completed',
                'method': 'kmedoids_auto_clustering_on_full_final_archive',
                'configuration': {
                    'min_k': int(self.config.auto_k_min),
                    'max_k': int(self.config.auto_k_max),
                    'min_cluster_size': int(self.config.min_cluster_size),
                    'n_init': int(self.config.kmedoids_n_init),
                    'max_iter': int(self.config.kmedoids_max_iter),
                },
                'best_cluster': int(best_cluster_index),
                'clusters': [
                    {
                        'cluster': cluster_index,
                        'medoid_algorithm_id': medoid_ids[cluster_index - 1],
                        'member_algorithm_ids': [
                            member.get_id() for member in members
                        ],
                    }
                    for cluster_index, members in enumerate(all_members, start=1)
                ],
            }

            for cluster_index, members in enumerate(all_members, start=1):
                if cluster_index == best_cluster_index:
                    continue
                valid_members = [
                    member for member in members
                    if member.objective_value is not None
                    and math.isfinite(float(member.objective_value))
                ]
                if not valid_members:
                    continue
                representative = min(
                    valid_members,
                    key=lambda candidate: (
                        float(candidate.objective_value),
                        code_sha256(candidate.python_code),
                        candidate.get_id(),
                    ),
                )
                cluster_representatives.append(representative)
                cluster_numbers[representative.get_id()] = cluster_index

        frozen_by_hash: Dict[str, Dict[str, Any]] = {}

        def add_candidate(candidate: CandidateAlgorithm, role: str, cluster=None):
            algorithm_id = candidate.get_id()
            code_hash = code_sha256(candidate.python_code)
            existing = frozen_by_hash.get(code_hash)
            if existing is not None:
                source_roles = sorted(set(
                    list(existing.get('source_roles') or [existing['role']])
                    + [role]
                ))
                if training_rank[algorithm_id] < existing['training_rank']:
                    frozen_by_hash[code_hash] = {
                        'algorithm_id': algorithm_id,
                        'algorithm_name': candidate.algorithm_name,
                        'role': role,
                        'source_roles': source_roles,
                        'cluster': cluster,
                        'training_rank': training_rank[algorithm_id],
                        'training_objective': float(candidate.objective_value),
                        'code_sha256': code_hash,
                    }
                else:
                    existing['source_roles'] = source_roles
                return
            frozen_by_hash[code_hash] = {
                'algorithm_id': algorithm_id,
                'algorithm_name': candidate.algorithm_name,
                'role': role,
                'source_roles': [role],
                'cluster': cluster,
                'training_rank': training_rank[algorithm_id],
                'training_objective': float(candidate.objective_value),
                'code_sha256': code_hash,
            }

        for candidate in elite_members:
            add_candidate(
                candidate,
                'BEST' if candidate.get_id() == training_best_id else 'ELITE_NEIGHBOR',
            )
        for candidate in cluster_representatives:
            add_candidate(
                candidate,
                'CLUSTER_BEST',
                cluster_numbers.get(candidate.get_id()),
            )

        self._validation_pool_spec = sorted(
            frozen_by_hash.values(), key=lambda item: item['training_rank']
        )
        self._validation_pool_context = {
            'policy': (
                f'training best plus {final_elite_neighbor_count} nearest '
                'final-embedding neighbours, '
                'union the training-best member of every raw final semantic '
                "cluster other than the training-best algorithm's cluster; "
                'deduplicate by SHA-256 of the exact UTF-8 source'
            ),
            'training_best_algorithm_id': training_best_id,
            'configured_elite_neighbor_count': final_elite_neighbor_count,
            'similarity_metric': 'cosine_similarity',
            'similarity_tie_rule': (
                'better training objective, exact-source SHA-256, algorithm ID'
            ),
            'archive': archive_context,
            'elite': [
                {
                    'algorithm_id': archive_candidates[index].get_id(),
                    'role': 'BEST' if index == best_index else 'ELITE_NEIGHBOR',
                    'similarity_to_training_best': float(similarities[index]),
                }
                for index in elite_indices
            ],
            'clustering': clustering_context,
        }
        self._validation_state = 'pool_frozen'
        return self._frozen_pool_with_candidates()

    @staticmethod
    def _manifest_instance_entry(manifest: Dict[str, Any], index: int) -> Dict[str, Any]:
        instances = manifest.get('instances') or manifest.get('instance_records') or []
        if index < len(instances) and isinstance(instances[index], dict):
            return instances[index]
        return {'index': index}

    def _bind_or_verify_split_manifest(
        self,
        split: str,
        current_manifest: Dict[str, Any],
    ) -> None:
        """Freeze a split manifest or prove it is identical after resume."""

        required_digests = (
            'instance_manifest_sha256',
            'normalization_binding_sha256',
            'manifest_sha256',
        )
        missing = [
            key for key in required_digests if not current_manifest.get(key)
        ]
        if missing:
            raise RuntimeError(
                f"{split.capitalize()} manifest lacks integrity fields {missing}; "
                "refusing held-out evaluation"
            )
        frozen_manifest = self._split_manifests.get(split)
        if frozen_manifest:
            mismatches = [
                key for key in required_digests
                if frozen_manifest.get(key) != current_manifest.get(key)
            ]
            if mismatches:
                details = ', '.join(
                    f"{key}: frozen={frozen_manifest.get(key)!r}, "
                    f"current={current_manifest.get(key)!r}"
                    for key in mismatches
                )
                raise RuntimeError(
                    f"{split.capitalize()} manifest changed across resume "
                    f"({details}); refusing to mix persisted outcomes with a "
                    "different instance/reference binding"
                )
        self._split_manifests[split] = dict(current_manifest)

    def _append_split_result_to_ledger(
        self,
        split: str,
        pool_entry: Dict[str, Any],
        result: Dict[str, Any],
        purpose: str,
    ) -> None:
        """Append one aligned row per planned candidate-instance evaluation."""

        algorithm_id = pool_entry['algorithm_id']
        # Replaying artifact persistence after a checkpoint restore is
        # idempotent. Never append a second copy of an already-recorded
        # candidate/split/purpose outcome.
        existing_rows = [
            row for row in self._evaluation_ledger
            if (
            row.get('split') == split
            and row.get('algorithm_id') == algorithm_id
            and row.get('purpose') == purpose
            )
        ]
        manifest = self._split_manifests.get(split) or {}
        planned = int(
            result.get(f'{split}_n_instances')
            or manifest.get('n_instances')
            or len(result.get('per_instance') or [])
            or 0
        )
        if existing_rows:
            if len(existing_rows) != planned:
                raise RuntimeError(
                    'Persisted evaluation ledger is incomplete for '
                    f'{algorithm_id}/{split}/{purpose}: '
                    f'{len(existing_rows)} rows, expected {planned}'
                )
            frozen_binding = manifest.get('normalization_binding_sha256')
            if any(
                row.get('code_sha256') != pool_entry.get('code_sha256')
                or row.get('normalization_binding_sha256') != frozen_binding
                for row in existing_rows
            ):
                raise RuntimeError(
                    'Persisted evaluation ledger identity changed across resume '
                    f'for {algorithm_id}/{split}/{purpose}'
                )
            return
        objectives = list(result.get('per_instance') or [])
        runtimes = list(result.get('per_instance_runtime_s') or [])
        errors = dict(result.get('instance_errors') or {})
        detailed = list(result.get('per_instance_records') or [])
        evaluation_state = result.get('evaluation_state', 'completed')
        evaluation_attempted = result.get('evaluation_attempted', True)
        attempted_count = int(result.get('total_attempted', 0) or 0)
        problem_settings = self._get_problem_settings()
        evaluator_identity = {
            'problem_type': self.config.problem_type,
            'problem_settings': problem_settings,
            'timeout_per_instance': getattr(
                self.config, 'timeout_per_instance', None
            ),
            'max_memory_per_worker_mb': getattr(
                self.config, 'max_memory_per_worker_mb', None
            ),
            'evaluation_random_seed': getattr(
                self.config, 'evaluation_random_seed', None
            ),
        }
        evaluator_config_sha256 = code_sha256(
            json.dumps(evaluator_identity, sort_keys=True, default=str)
        )

        for index in range(planned):
            manifest_item = self._manifest_instance_entry(manifest, index)
            detail = (
                detailed[index]
                if index < len(detailed) and isinstance(detailed[index], dict)
                else {}
            )
            objective = objectives[index] if index < len(objectives) else None
            runtime = runtimes[index] if index < len(runtimes) else None
            error_info = errors.get(index) or errors.get(str(index)) or {}
            if not isinstance(error_info, dict):
                error_info = {'error': str(error_info)}
            success = objective is not None
            try:
                success = success and math.isfinite(float(objective))
            except (TypeError, ValueError):
                success = False
            detail_observed = detail.get('observed')
            if detail_observed in (True, False):
                observed = bool(detail_observed)
            elif evaluation_attempted is None:
                observed = None
            else:
                observed = index < len(detailed)
            if evaluation_attempted is None:
                attempted = None
                status = (
                    'interrupted_unknown'
                    if evaluation_state == 'interrupted'
                    else 'attempt_status_unknown'
                )
            elif evaluation_attempted is False or index >= attempted_count:
                attempted = False
                status = 'not_attempted'
            else:
                attempted = True
                status = 'success' if success else 'failed'
            runtime_value = self._finite_float(runtime)
            self._evaluation_ledger.append({
                'method': 'ATLAS',
                'problem_type': self.config.problem_type,
                'problem_setting': problem_settings,
                'synthesis_run_id': os.path.basename(self.run_dir),
                'purpose': purpose,
                'split': split,
                'split_generation_seed': manifest.get('seed'),
                'normalization_binding_sha256': manifest.get(
                    'normalization_binding_sha256'
                ),
                'algorithm_id': algorithm_id,
                'algorithm_name': pool_entry.get('algorithm_name'),
                'code_sha256': pool_entry.get('code_sha256'),
                'training_rank': pool_entry.get('training_rank'),
                'instance_index': index,
                'instance_id': (
                    manifest_item.get('instance_id')
                    or manifest_item.get('id')
                    or f'{split}-{index:04d}'
                ),
                'instance_sha256': (
                    manifest_item.get('sha256')
                    or manifest_item.get('instance_sha256')
                    or manifest_item.get('hash')
                ),
                'execution_seed': (
                    detail.get('execution_seed')
                    if detail.get('execution_seed') is not None
                    else manifest_item.get('execution_seed')
                ),
                'attempted': attempted,
                'observed': observed,
                'evaluation_state': evaluation_state,
                'objective': float(objective) if success and attempted else None,
                'runtime_s': runtime_value,
                'constraint_valid': (
                    bool(success)
                    if attempted is True and observed is True
                    else None
                ),
                'status': status,
                'failure_type': (
                    detail.get('failure_type')
                    or error_info.get('failure_type')
                    or (
                        None if success
                        else 'test_evaluation_interrupted'
                        if attempted is None
                        else 'not_attempted'
                        if attempted is False
                        else 'evaluation_failure'
                    )
                ),
                'error': None if success and attempted else (
                    detail.get('error')
                    or error_info.get('error')
                    or result.get('error')
                    or 'Unknown evaluation failure'
                ),
                'runtime_cap_s': getattr(
                    self.config, 'timeout_per_instance', None
                ),
                'memory_cap_mb': getattr(
                    self.config, 'max_memory_per_worker_mb', None
                ),
                'evaluator_config_sha256': evaluator_config_sha256,
            })

    def _save_post_search_artifacts(self) -> None:
        """Persist manifests, the immutable ledger, and the selection decision."""

        self._atomic_write_json(
            os.path.join(self.run_dir, 'split_manifest.json'),
            {
                'schema_version': 1,
                'problem_type': self.config.problem_type,
                'splits': self._split_manifests,
            },
        )
        self._atomic_write_json(
            os.path.join(self.run_dir, 'validation_pool.json'),
            {
                'schema_version': 1,
                'problem_type': self.config.problem_type,
                'pool': self._validation_pool_spec,
                'training_context': self._validation_pool_context,
            },
        )
        self._atomic_write_json(
            os.path.join(self.run_dir, 'evaluation_ledger.json'),
            {
                'schema_version': 1,
                'problem_type': self.config.problem_type,
                'rows': self._evaluation_ledger,
            },
        )
        if self._validation_selection is not None:
            self._atomic_write_json(
                os.path.join(self.run_dir, 'validation_selection.json'),
                self._validation_selection,
            )

    def _run_post_search_validation_selection(
        self,
        checkpoint_callback=None,
    ) -> Tuple[Optional[CandidateAlgorithm], List[Dict[str, Any]]]:
        """Evaluate the frozen pool on validation and select one solver."""

        pool = self._freeze_post_search_selection_pool()
        # Persist the already-materialized training split alongside held-out
        # manifests so a run artifact proves the three disjoint data identities.
        training_manifest = dict(
            self.persistent_evaluator.get_split_manifest('training')
        )
        self._bind_or_verify_split_manifest('training', training_manifest)
        if checkpoint_callback and getattr(self.config, 'enable_checkpointing', True):
            checkpoint_callback(self)

        if not getattr(self.config, 'validation_selection_enabled', True):
            selected = min(pool, key=lambda item: item['training_rank'])
            self._validation_selection = {
                'schema_version': 1,
                'success': True,
                'selected_on': 'training (validation selection disabled)',
                'selected_algorithm_id': selected['algorithm_id'],
                'pool': [
                    {k: v for k, v in item.items() if k != 'candidate'}
                    for item in pool
                ],
                'records': [],
                'test_used_for_selection': False,
            }
            self._validation_state = 'completed'
            self._save_post_search_artifacts()
            return selected['candidate'], pool

        validation_manifest = dict(
            self.persistent_evaluator.get_split_manifest('validation')
        )
        reference_objectives = self.persistent_evaluator.get_reference_objectives(
            'validation'
        )
        validation_manifest['reference'] = {
            'name': 'deterministic_problem_reference',
            'objectives': [float(value) for value in reference_objectives],
        }
        if self._validation_results and not self._split_manifests.get('validation'):
            raise RuntimeError(
                "Checkpoint contains validation outcomes without their frozen "
                "manifest; refusing to reuse unverifiable held-out results"
            )
        self._bind_or_verify_split_manifest('validation', validation_manifest)
        self._validation_state = 'evaluating'
        self._save_post_search_artifacts()

        for index, entry in enumerate(pool, start=1):
            algorithm_id = entry['algorithm_id']
            if algorithm_id in self._validation_results:
                continue
            print(
                f"[Validation {index}/{len(pool)}] {entry['role']}: "
                f"{entry['algorithm_name']}"
            )
            result = self.persistent_evaluator.evaluate_validation_set(
                entry['candidate'].python_code
            )
            self._validation_results[algorithm_id] = result
            self._append_split_result_to_ledger(
                'validation', entry, result, 'post_search_selection'
            )
            self._save_post_search_artifacts()
            if checkpoint_callback and getattr(self.config, 'enable_checkpointing', True):
                checkpoint_callback(self)

        scoring_records = [
            {
                **{k: v for k, v in entry.items() if k != 'candidate'},
                'validation_result': self._validation_results.get(
                    entry['algorithm_id'], {}
                ),
            }
            for entry in pool
        ]
        decision = select_validation_winner(
            scoring_records,
            reference_objectives,
            getattr(self.config, 'validation_tie_tolerance_pp', 0.0),
        )
        self._validation_selection = {
            'schema_version': 1,
            'problem_type': self.config.problem_type,
            'selected_on': 'validation',
            'pool_policy': (
                'final elite group union training-best representatives of every '
                "final semantic cluster except the training-best algorithm's cluster"
            ),
            'validation_seed': getattr(self.config, 'validation_set_seed', 2025),
            'validation_n_instances': getattr(
                self.config, 'validation_set_n_instances', 100
            ),
            'eligibility_rule': 'success on every validation instance; no repair',
            'selection_metric': (
                'mean per-instance percentage deviation from fixed deterministic '
                'problem-specific reference objectives'
            ),
            'instance_manifest_sha256': validation_manifest[
                'instance_manifest_sha256'
            ],
            'normalization_binding_sha256': validation_manifest[
                'normalization_binding_sha256'
            ],
            'test_used_for_selection': False,
            **decision,
        }
        self._validation_state = 'completed'
        self._save_post_search_artifacts()
        if checkpoint_callback and getattr(self.config, 'enable_checkpointing', True):
            checkpoint_callback(self)

        selected_id = decision.get('selected_algorithm_id')
        selected_entry = next(
            (entry for entry in pool if entry['algorithm_id'] == selected_id), None
        )
        return (
            selected_entry['candidate'] if selected_entry is not None else None,
            pool,
        )

    def _record_primary_test_artifacts(
        self,
        selected: CandidateAlgorithm,
        pool: List[Dict[str, Any]],
        test_results: Dict[str, Any],
    ) -> None:
        manifest = dict(test_results.get('split_manifest') or {})
        if not manifest and self._split_manifests.get('test'):
            manifest = dict(self._split_manifests['test'])
        if not manifest:
            if test_results.get('evaluation_state') == 'interrupted':
                manifest = {
                    'schema_version': 1,
                    'problem_type': self.config.problem_type,
                    'split': 'test',
                    'n_instances': int(
                        getattr(self.config, 'test_set_n_instances', 31)
                    ),
                    'seed': getattr(self.config, 'test_set_seed', 42),
                    'manifest_error': (
                        'The process stopped after the durable test-start marker '
                        'but before a test manifest was checkpointed; instance '
                        'outcomes are unknown and the split was not regenerated.'
                    ),
                }
            else:
                manifest = dict(
                    self.persistent_evaluator.get_split_manifest('test')
                )
        try:
            references = test_results.get('reference_objectives')
            if references is None:
                references = manifest.get('reference_objectives')
            if (
                references is None
                and test_results.get('evaluation_state') != 'interrupted'
            ):
                references = self.persistent_evaluator.get_reference_objectives('test')
            if references is not None:
                manifest['reference'] = {
                    'name': 'deterministic_problem_reference',
                    'objectives': [float(value) for value in references],
                }
        except Exception as exc:
            manifest['reference_error'] = f'{type(exc).__name__}: {exc}'
        if all(manifest.get(key) for key in (
            'instance_manifest_sha256',
            'normalization_binding_sha256',
            'manifest_sha256',
        )):
            self._bind_or_verify_split_manifest('test', manifest)
        elif test_results.get('evaluation_state') != 'interrupted':
            raise RuntimeError(
                'Completed test result lacks a verifiable instance/reference manifest'
            )
        else:
            self._split_manifests['test'] = manifest
        selected_entry = next(
            entry for entry in pool if entry['algorithm_id'] == selected.get_id()
        )
        self._append_split_result_to_ledger(
            'test', selected_entry, test_results, 'primary_locked_test'
        )
        self._save_post_search_artifacts()

    @staticmethod
    def _not_attempted_test_result(reason: str, planned: int) -> Dict[str, Any]:
        return {
            'success': False,
            'test_fitness': None,
            'test_avg': None,
            'test_std': None,
            'test_min': None,
            'test_max': None,
            'test_instances': 0,
            'test_n_instances': int(planned),
            'total_attempted': 0,
            'planned_instances': int(planned),
            'submitted_instances': 0,
            'observed_instances': 0,
            'per_instance': [],
            'per_instance_runtime_s': [],
            'instance_errors': {},
            'error': reason,
            'evaluation_state': 'not_attempted',
            'evaluation_attempted': False,
        }

    @staticmethod
    def _finite_float(value):
        """Convert finite numeric output to JSON-friendly float, else None."""
        if value is None or value == float('inf') or value == float('-inf'):
            return None
        try:
            value = float(value)
            return value if np.isfinite(value) else None
        except (TypeError, ValueError):
            return None

    def _build_test_output_block(self, test_results: Dict[str, Any]) -> Dict[str, Any]:
        """Build the complete, lossless held-out-evaluation payload."""
        test_results = test_results or {}
        objectives = list(test_results.get('per_instance') or [])
        references = list(test_results.get('reference_objectives') or [])
        declared_success = bool(test_results.get('success', False))
        avg_cost = self._finite_float(test_results.get('test_avg'))
        success = declared_success and avg_cost is not None
        error = test_results.get('error')
        deviations = None
        deviation_error = None
        if success:
            try:
                deviations = relative_deviations_pct(objectives, references)
            except ValidationProtocolError as exc:
                deviation_error = str(exc)
        if declared_success and not success:
            error = (
                "Malformed successful test outcome: a finite test average "
                "was not available"
            )
        evaluation_state = test_results.get('evaluation_state', 'completed')
        evaluation_attempted = test_results.get('evaluation_attempted', True)
        if evaluation_attempted is None:
            attempted_instances = None
        else:
            attempted_instances = int(
                test_results.get(
                    'total_attempted',
                    test_results.get('test_n_instances', 0),
                ) or 0
            )
        return {
            'success': success,
            'avg_cost': avg_cost if success else None,
            'std_cost': self._finite_float(test_results.get('test_std')) if success else None,
            'min': self._finite_float(test_results.get('test_min')) if success else None,
            'max': self._finite_float(test_results.get('test_max')) if success else None,
            'n_instances': int(test_results.get('test_instances', 0) or 0),
            'n_instances_planned': int(test_results.get('test_n_instances', 0) or 0),
            'n_instances_attempted': attempted_instances,
            'n_instances_submitted': (
                None if evaluation_attempted is None
                else int(test_results.get('submitted_instances', attempted_instances) or 0)
            ),
            'n_instances_observed': (
                None if evaluation_attempted is None
                else int(
                    test_results.get(
                        'observed_instances',
                        len(test_results.get('per_instance_records') or []),
                    ) or 0
                )
            ),
            'evaluation_state': evaluation_state,
            'evaluation_attempted': evaluation_attempted,
            'seed': test_results.get(
                'test_seed', getattr(self.config, 'test_set_seed', 42)
            ),
            'elapsed_s': self._finite_float(test_results.get('elapsed_s')),
            'error': None if success else (error or 'Unknown test evaluation failure'),
            'per_instance': objectives,
            'reference_objectives': references,
            'per_instance_deviation_pct': deviations,
            'mean_deviation_pct': (
                float(sum(deviations) / len(deviations)) if deviations else None
            ),
            'deviation_error': deviation_error,
            'per_instance_runtime_s': list(
                test_results.get('per_instance_runtime_s') or []
            ),
            'per_instance_records': list(
                test_results.get('per_instance_records') or []
            ),
            'instance_errors': dict(test_results.get('instance_errors') or {}),
        }

    def _interrupted_locked_test_result(self) -> Dict[str, Any]:
        """Record a durably started but interrupted test without re-running it."""
        try:
            expected = self.persistent_evaluator._get_test_n_instances()
        except Exception:
            expected = 0
        error = (
            "Locked held-out evaluation was interrupted after it was marked as "
            "started; it was not re-run in order to preserve the at-most-once "
            "test protocol."
        )
        return {
            'success': False,
            'error': error,
            'test_fitness': None,
            'test_avg': None,
            'test_std': None,
            'test_min': None,
            'test_max': None,
            'test_instances': 0,
            'test_n_instances': expected,
            'total_attempted': None,
            'planned_instances': expected,
            'submitted_instances': None,
            'observed_instances': None,
            'test_seed': getattr(self.config, 'test_set_seed', 42),
            'evaluation_state': 'interrupted',
            'evaluation_attempted': None,
            'per_instance': [None] * expected,
            'instance_errors': {
                idx: {
                    'error': error,
                    'traceback': None,
                    'scope': 'test_evaluation_interrupted',
                }
                for idx in range(expected)
            },
        }

    @staticmethod
    def _write_test_failure_details(stream, test_block: Dict[str, Any], indent: str = ""):
        """Write every persisted test-instance failure reason to a text stream."""
        if test_block.get('success'):
            return
        state = test_block.get('evaluation_state', 'completed')
        status = 'INTERRUPTED/UNKNOWN' if state == 'interrupted' else 'FAILED'
        stream.write(f"{indent}Test evaluation status: {status}\n")
        stream.write(f"{indent}Failure summary: {test_block.get('error', 'Unknown error')}\n")
        instance_errors = test_block.get('instance_errors') or {}
        if not instance_errors:
            stream.write(f"{indent}Instance-level failure details: unavailable\n")
            return
        detail_label = (
            'Instance outcomes are unknown because the evaluation was interrupted:'
            if state == 'interrupted'
            else 'Instance-level failure details:'
        )
        stream.write(f"{indent}{detail_label}\n")
        for idx, info in sorted(instance_errors.items(), key=lambda item: str(item[0])):
            if not isinstance(info, dict):
                info = {'error': str(info)}
            stream.write(
                f"{indent}  - Test instance {idx}: "
                f"{info.get('error', 'Unknown error')}\n"
            )

    def _evaluate_best_on_test_set(self, best: CandidateAlgorithm) -> Dict[str, Any]:
        """Evaluate the best algorithm on a separate test set.
        
        Args:
            best: The best CandidateAlgorithm from optimization
            
        Returns:
            Dict with test evaluation results
        """
        print(f"\n{'='*80}")
        print("TEST SET EVALUATION")
        print(f"{'='*80}")
        
        test_seed = getattr(self.config, 'test_set_seed', 42)
        test_n_instances = getattr(self.config, 'test_set_n_instances', None)
        
        print(f"Evaluating best algorithm on test set...")
        print(f"  Test seed: {test_seed}")
        print(f"  Test instances: {test_n_instances if test_n_instances else 'same as training'}")
        print(f"  Problem type: {self.config.problem_type}")
        print(f"  Algorithm: {best.algorithm_name}")
        
        try:
            # Run test evaluation
            test_results = self.persistent_evaluator.evaluate_test_set(best.python_code)
            
            if test_results.get('success'):
                test_fitness = test_results.get('test_fitness', float('inf'))
                test_avg = test_results.get('test_avg', float('inf'))
                test_std = test_results.get('test_std', 0.0)
                test_instances = test_results.get('test_instances', 0)
                test_total = test_results.get('test_n_instances', 0)
                
                print(f"\n[TEST RESULTS]")
                print(f"  Test Average: {test_avg:.4f}")
                print(f"  Test Std Dev: {test_std:.4f}")
                print(f"  Instances: {test_instances}/{test_total}")

                # Compare with training objective_value
                train_fitness = best.objective_value
                if train_fitness and train_fitness != float('inf'):
                    diff = test_fitness - train_fitness
                    diff_pct = (diff / train_fitness) * 100 if train_fitness != 0 else 0
                    print(f"\n[TRAIN vs TEST COMPARISON]")
                    print(f"  Training Objective Value: {train_fitness:.4f}")
                    print(f"  Test Objective Value:     {test_fitness:.4f}")
                    print(f"  Difference:       {diff:+.4f} ({diff_pct:+.2f}%)")
                    print(f"  Note: Train and test sets are independent instance samples; their")
                    print(f"        optima can differ substantially (instance hardness varies),")
                    print(f"        so this is not a generalization gap in the ML sense.")
                
            else:
                print(f"\n[TEST EVALUATION FAILED]")
                print(f"  Error: {test_results.get('error', 'Unknown error')}")
                instance_errors = test_results.get('instance_errors') or {}
                for idx, info in sorted(instance_errors.items(), key=lambda item: str(item[0])):
                    if not isinstance(info, dict):
                        info = {'error': str(info)}
                    print(f"  Test instance {idx}: {info.get('error', 'Unknown error')}")
            
            print(f"{'='*80}")
            
            return test_results
            
        except Exception as e:
            import traceback
            print(f"\n[TEST EVALUATION ERROR]")
            print(f"  Error: {str(e)}")
            if self.config.verbose:
                traceback.print_exc()
            print(f"{'='*80}")
            
            try:
                expected = self.persistent_evaluator._get_test_n_instances()
            except Exception:
                expected = 0
            return {
                'success': False,
                'error': str(e),
                'test_fitness': None,
                'test_instances': 0,
                'test_n_instances': expected,
                'total_attempted': None,
                'planned_instances': expected,
                'submitted_instances': None,
                'observed_instances': None,
                'test_seed': test_seed,
                'evaluation_state': 'attempt_status_unknown',
                'evaluation_attempted': None,
                'per_instance': [None] * expected,
                'instance_errors': {
                    idx: {
                        'error': f"Global test evaluation error: {e}",
                        'traceback': traceback.format_exc(),
                        'scope': 'test_evaluation',
                    }
                    for idx in range(expected)
                },
            }
    
    def _build_validation_output_block(
        self, result: Dict[str, Any], score_pct: Optional[float]
    ) -> Dict[str, Any]:
        """Build a complete validation record without mutating training metrics."""

        if not getattr(self.config, 'validation_selection_enabled', True):
            return {
                'success': None,
                'evaluation_state': 'disabled',
                'evaluation_attempted': False,
                'score_pct': None,
                'avg_cost': None,
                'std_cost': None,
                'min': None,
                'max': None,
                'n_instances': 0,
                'n_instances_planned': 0,
                'seed': None,
                'elapsed_s': None,
                'error': None,
                'per_instance': [],
                'reference_objectives': [],
                'per_instance_deviation_pct': None,
                'per_instance_runtime_s': [],
                'per_instance_records': [],
                'instance_errors': {},
            }

        result = result or {}
        success = bool(result.get('success', False))
        objectives = list(result.get('per_instance') or [])
        references = list(result.get('reference_objectives') or [])
        deviations = None
        avg = self._finite_float(
            result.get('validation_avg', result.get('avg'))
        )
        success = success and avg is not None
        if success:
            try:
                deviations = relative_deviations_pct(objectives, references)
            except ValidationProtocolError:
                success = False
        return {
            'success': success,
            'score_pct': self._finite_float(score_pct) if success else None,
            'avg_cost': avg if success else None,
            'std_cost': self._finite_float(
                result.get('validation_std', result.get('std'))
            ) if success else None,
            'min': self._finite_float(
                result.get('validation_min', result.get('min'))
            ) if success else None,
            'max': self._finite_float(
                result.get('validation_max', result.get('max'))
            ) if success else None,
            'n_instances': int(result.get('instances', 0) or 0),
            'n_instances_planned': int(
                result.get(
                    'validation_n_instances',
                    getattr(self.config, 'validation_set_n_instances', 100),
                ) or 0
            ),
            'seed': result.get(
                'validation_seed',
                getattr(self.config, 'validation_set_seed', 2025),
            ),
            'elapsed_s': self._finite_float(result.get('elapsed_s')),
            'error': None if success else (
                result.get('error') or 'Validation evaluation failed'
            ),
            'per_instance': objectives,
            'reference_objectives': references,
            'per_instance_deviation_pct': deviations,
            'per_instance_runtime_s': list(
                result.get('per_instance_runtime_s') or []
            ),
            'per_instance_records': list(
                result.get('per_instance_records') or []
            ),
            'instance_errors': dict(result.get('instance_errors') or {}),
        }

    def _save_validation_selected_output(
        self,
        training_best: CandidateAlgorithm,
        selected: Optional[CandidateAlgorithm],
        test_results: Dict[str, Any],
    ) -> None:
        """Persist the canonical train/validation/test run outcome."""

        decision = self._validation_selection or {}
        validation_enabled = getattr(
            self.config, 'validation_selection_enabled', True
        )
        selection_set = 'validation' if validation_enabled else 'training'
        selected_id = selected.get_id() if selected is not None else None
        selected_record = next(
            (
                record for record in (decision.get('records') or [])
                if record.get('algorithm_id') == selected_id
            ),
            None,
        )
        validation_result = (
            (selected_record or {}).get('validation_result')
            or self._validation_results.get(selected_id, {})
        )
        validation_score = (selected_record or {}).get('validation_score_pct')
        test_block = self._build_test_output_block(test_results)
        training_best_block = {
            'algorithm_name': training_best.algorithm_name,
            'algorithm_id': training_best.get_id(),
            'code_sha256': code_sha256(training_best.python_code),
            'avg_cost': self._finite_float(getattr(training_best, 'avg_cost', None)),
            'std_cost': self._finite_float(getattr(training_best, 'std_cost', None)),
            'min': self._finite_float(getattr(training_best, 'min_cost', None)),
            'max': self._finite_float(getattr(training_best, 'max_cost', None)),
            'n_instances': getattr(training_best, 'valid_instances', None),
        }

        selected_payload = None
        if selected is not None:
            selected_payload = {
                'algorithm_name': selected.algorithm_name,
                'algorithm_id': selected_id,
                'description': selected.description,
                'python_code': selected.python_code,
                'code_sha256': code_sha256(selected.python_code),
                'generated_by': getattr(selected, 'operation', None),
                'selection': {
                    'selected_on': selection_set,
                    'criterion': decision.get('selection_metric'),
                    'score_pct': validation_score,
                    'tie_tolerance_pp': decision.get('tie_tolerance_pp'),
                    'tied_algorithm_ids': decision.get('tied_algorithm_ids') or [],
                    'test_used_for_selection': False,
                    'test_evaluation_policy': 'at_most_once',
                },
                'training': {
                    'avg_cost': self._finite_float(getattr(selected, 'avg_cost', None)),
                    'std_cost': self._finite_float(getattr(selected, 'std_cost', None)),
                    'min': self._finite_float(getattr(selected, 'min_cost', None)),
                    'max': self._finite_float(getattr(selected, 'max_cost', None)),
                    'n_instances': getattr(selected, 'valid_instances', None),
                },
                'validation': self._build_validation_output_block(
                    validation_result, validation_score
                ),
                'test': test_block,
            }

        payload = {
            'schema_version': 4,
            'problem_type': self.config.problem_type,
            'protocol': (
                'training_search_validation_selection_locked_test'
                if validation_enabled else 'training_search_locked_test'
            ),
            'training_seed': getattr(self.config, 'training_seed', 2024),
            'validation_seed': (
                getattr(self.config, 'validation_set_seed', 2025)
                if validation_enabled else None
            ),
            'test_seed': getattr(self.config, 'test_set_seed', 42),
            'selection_success': bool(selected is not None),
            'training_best': training_best_block,
            'validation_selection': decision,
            'selected_algorithm': selected_payload,
            'test': test_block,
        }
        best_found_path = os.path.join(self.run_dir, 'best_found_algorithm.json')
        self._atomic_write_json(best_found_path, payload)
        self._atomic_write_json(
            os.path.join(self.run_dir, 'train_validation_test_statistics.json'),
            payload,
        )
        print(f"[Selected Algorithm] Saved canonical outcome: {best_found_path}")

        if (
            selected_payload is not None
            and getattr(self.config, 'save_code', True)
            and getattr(self.config, 'save_best_code', True)
        ):
            py_path = os.path.join(
                self.run_dir, f'selected_on_{selection_set}_{selected_id}.py'
            )
            json_path = os.path.join(
                self.run_dir, f'selected_on_{selection_set}_{selected_id}.json'
            )
            with open(py_path, 'w', encoding='utf-8') as stream:
                stream.write(f"# {selected.algorithm_name}\n")
                stream.write(f"# {selected.description}\n")
                stream.write(
                    f"# Selected on {selection_set} data (algorithm_id={selected_id})\n"
                )
                stream.write("# Test data was not used for algorithm selection.\n")
                if validation_enabled:
                    stream.write(
                        "# Validation mean relative deviation (percent): "
                        f"{validation_score}\n"
                    )
                else:
                    stream.write("# Validation selection was disabled.\n")
                stream.write(f"# Test success: {test_block['success']}\n\n")
                stream.write(selected.python_code)
            self._atomic_write_json(json_path, selected_payload)

        log_path = os.path.join(self.run_dir, 'atlas_run.log')
        if os.path.exists(log_path):
            with open(log_path, 'a', encoding='utf-8') as stream:
                stream.write(f"\n{'='*80}\n")
                stream.write(
                    "POST-SEARCH VALIDATION SELECTION\n"
                    if validation_enabled else "POST-SEARCH TRAINING SELECTION\n"
                )
                stream.write(f"{'='*80}\n")
                stream.write(
                    f"Pool size: {len(self._validation_pool_spec)}; "
                    f"eligible: {sum(1 for r in decision.get('records', []) if r.get('eligible'))}\n"
                )
                stream.write(f"Selection success: {selected is not None}\n")
                stream.write(f"Selected algorithm: {selected_id}\n")
                if validation_enabled:
                    stream.write(f"Validation score: {validation_score}\n")
                else:
                    stream.write("Validation selection: disabled\n")
                stream.write(
                    f"Primary test attempted: {test_block['evaluation_attempted']}; "
                    f"success: {test_block['success']}\n"
                )
                if not test_block['success']:
                    self._write_test_failure_details(stream, test_block)
                stream.write(f"{'='*80}\n")

    def _evaluate_optional_frozen_repertoire(
        self,
        pool: List[Dict[str, Any]],
        selected: Optional[CandidateAlgorithm],
        primary_test_results: Dict[str, Any],
        checkpoint_callback=None,
    ) -> Dict[str, Dict[str, Any]]:
        """Optionally evaluate the pre-frozen repertoire as secondary diagnostics."""

        results: Dict[str, Dict[str, Any]] = {}
        # A failed validation selection must not materialize or evaluate the
        # locked test under either the primary or optional protocol.
        if selected is None:
            return results
        results[selected.get_id()] = primary_test_results
        if primary_test_results.get('evaluation_state') != 'completed':
            return results
        if not getattr(self.config, 'evaluate_frozen_repertoire_on_test', False):
            return results
        for entry in pool:
            algorithm_id = entry['algorithm_id']
            if algorithm_id in results:
                continue
            if algorithm_id not in self._secondary_test_results:
                self._secondary_test_results[algorithm_id] = (
                    self.persistent_evaluator.evaluate_test_set(
                        entry['candidate'].python_code
                    )
                )
                self._append_split_result_to_ledger(
                    'test', entry, self._secondary_test_results[algorithm_id],
                    'secondary_frozen_repertoire'
                )
                self._save_post_search_artifacts()
                if checkpoint_callback and getattr(self.config, 'enable_checkpointing', True):
                    checkpoint_callback(self)
            results[algorithm_id] = self._secondary_test_results[algorithm_id]
        return results

    def _export_frozen_validation_pool(
        self,
        pool: List[Dict[str, Any]],
        test_results_by_id: Dict[str, Dict[str, Any]],
    ) -> None:
        """Export the exact frozen pool with validation and optional test records."""

        if not getattr(self.config, 'export_final_archive_repository', True):
            return
        os.makedirs(self.final_archive_reps_run_dir, exist_ok=True)
        decision_records = {
            record.get('algorithm_id'): record
            for record in (self._validation_selection or {}).get('records', [])
        }
        selected_id = (self._validation_selection or {}).get('selected_algorithm_id')
        validation_enabled = getattr(
            self.config, 'validation_selection_enabled', True
        )
        selection_set = 'validation' if validation_enabled else 'training'
        index_payload = {
            'schema_version': 2,
            'framework_name': 'ATLAS',
            'problem_name': self.config.problem_type,
            'run_dir': self.run_dir,
            'pool_policy': (self._validation_selection or {}).get('pool_policy'),
            'selected_algorithm_id': selected_id,
            'selection_set': selection_set,
            'n_representatives': len(pool),
            'problem_settings': self._get_problem_settings(),
            'atlas_configuration': self._get_atlas_configuration(),
            'items': [],
        }
        for entry in pool:
            candidate = entry['candidate']
            algorithm_id = entry['algorithm_id']
            record = decision_records.get(algorithm_id, {})
            validation_block = self._build_validation_output_block(
                record.get('validation_result') or self._validation_results.get(algorithm_id, {}),
                record.get('validation_score_pct'),
            )
            test_result = test_results_by_id.get(algorithm_id)
            test_block = (
                self._build_test_output_block(test_result)
                if test_result is not None else {
                    'success': False,
                    'evaluation_state': 'not_evaluated',
                    'evaluation_attempted': False,
                    'error': 'Secondary frozen-repertoire test evaluation disabled',
                }
            )
            item = {
                **{k: v for k, v in entry.items() if k != 'candidate'},
                'description': candidate.description,
                'python_code': candidate.python_code,
                'generated_by': getattr(candidate, 'operation', None),
                'reference_ids': getattr(candidate, 'reference_ids', []),
                'selected_for_deployment': algorithm_id == selected_id,
                'selection_set': selection_set,
                'selected_on_validation': (
                    validation_enabled and algorithm_id == selected_id
                ),
                'validation': validation_block,
                'test': test_block,
            }
            filename = f'{algorithm_id}.json'
            self._atomic_write_json(
                os.path.join(self.final_archive_reps_run_dir, filename), item
            )
            index_payload['items'].append({
                'algorithm_id': algorithm_id,
                'file': filename,
                'algorithm_name': entry['algorithm_name'],
                'role': entry['role'],
                'cluster': entry.get('cluster'),
                'training_rank': entry['training_rank'],
                'training_objective': entry['training_objective'],
                'validation_eligible': validation_block['success'],
                'validation_score_pct': validation_block['score_pct'],
                'selected_for_deployment': algorithm_id == selected_id,
                'selection_set': selection_set,
                'selected_on_validation': (
                    validation_enabled and algorithm_id == selected_id
                ),
                'test_evaluation_attempted': test_block.get('evaluation_attempted'),
                'test_success': test_block.get('success'),
            })
        self._atomic_write_json(
            os.path.join(self.final_archive_reps_run_dir, 'archive_index.json'),
            index_payload,
        )

    # =========================================================================
    # CHECKPOINT / RESUME SUPPORT
    # =========================================================================

    def _get_run_checkpoint_data(self) -> dict:
        """Collect all run-level state into a serializable dict.
        
        This captures every counter, history, and random state needed to
        resume the search loop from the beginning of the *next* iteration.
        
        Returns:
            Dictionary with all run state (JSON-serializable)
        """
        # Capture Python random state
        py_random_state = random.getstate()
        # random.getstate() returns (version, internalstate_tuple, gauss_next)
        # internalstate_tuple contains ints — convert to list for JSON
        py_random_serializable = (
            py_random_state[0],
            list(py_random_state[1]),
            py_random_state[2],
        )

        # Capture NumPy random state
        np_state = np.random.get_state()
        # np_state is ('MT19937', array_of_624_uints, pos, has_gauss, cached_gauss)
        np_random_serializable = {
            'kind': np_state[0],
            'keys': np_state[1].tolist(),
            'pos': int(np_state[2]),
            'has_gauss': int(np_state[3]),
            'cached_gauss': float(np_state[4]),
        }

        # Capture token tracker state
        tracker = get_token_tracker()
        token_state = {
            'input_tokens': tracker.input_tokens,
            'output_tokens': tracker.output_tokens,
            'total_tokens': tracker.total_tokens,
            'call_count': tracker.call_count,
            'reasoning_tokens': tracker.reasoning_tokens,
        }

        # Serialize archive (embedded in single-file checkpoint for atomicity)
        def _serialize_candidate(ind):
            return {
                "algorithm_name": ind.algorithm_name,
                "description": ind.description,
                "python_code": ind.python_code,
                "iteration": ind.iteration,
                "objective_value": ind.objective_value,
                "avg_cost": ind.avg_cost,
                "std_cost": getattr(ind, "std_cost", None),
                "min_cost": getattr(ind, "min_cost", None),
                "max_cost": getattr(ind, "max_cost", None),
                "valid_instances": getattr(ind, "valid_instances", None),
                "reference_ids": getattr(ind, "reference_ids", []),
                "operation": getattr(ind, "operation", None),
                "unique_id": ind.get_id(),
            }

        archive_data = [_serialize_candidate(ind) for ind in self.archive.algorithms]
        # Per-iteration best snapshots (for best_per_iteration.json artifact)
        best_per_iteration_data = [
            _serialize_candidate(ind) if ind is not None else None
            for ind in self.best_per_iteration
        ]

        # Capture current size of atlas_run.log so a resume can truncate any
        # stale entries written during the partial iteration that crashed.
        run_log_size = None
        try:
            if getattr(self, 'run_log_file', None) and os.path.exists(self.run_log_file):
                run_log_size = os.path.getsize(self.run_log_file)
        except Exception:
            run_log_size = None

        return {
            '_run_checkpoint_version': 4,
            # Evolution position
            'iteration': self.iteration,
            'algorithm_generation_counter': self.algorithm_generation_counter,
            'evaluated_alg_count': self.evaluated_alg_count,
            'llm_call_count': self.llm_call_count,
            # Objective Value tracking
            'best_obj_val_so_far': self.best_obj_val_so_far if self.best_obj_val_so_far != float('inf') else None,
            'convergence_history': [
                [c, None if f == float('inf') else f]
                for c, f in self.convergence_history
            ],
            'convergence_counter': self.convergence_counter,
            'best_obj_val_history': [
                None if v is None or v == float('inf') else float(v)
                for v in self.best_obj_val_history
            ],
            'archive_size_history': [int(v) for v in self.archive_size_history],
            # Repair statistics
            'repair_attempts': self.repair_attempts,
            'repair_successes': self.repair_successes,
            'repair_stats_by_class': {
                cls: dict(bucket)
                for cls, bucket in self.repair_stats_by_class.items()
            },
            # Timeline log
            'algorithm_generation_log': self.algorithm_generation_log,
            # Token tracker
            'token_tracker': token_state,
            # Random states (for reproducibility)
            'py_random_state': py_random_serializable,
            'np_random_state': np_random_serializable,
            # Run metadata
            'run_dir': self.run_dir,
            'run_number': self.run_number,
            'diagnostic_execution_id': self._diagnostic_execution_id,
            # Frozen validation pool, progress, selection, and immutable ledger.
            'validation_state': self._validation_state,
            'validation_pool_spec': self._validation_pool_spec,
            'validation_pool_context': self._validation_pool_context,
            'validation_results': self._validation_results,
            'validation_selection': self._validation_selection,
            'evaluation_ledger': self._evaluation_ledger,
            'split_manifests': self._split_manifests,
            'secondary_test_results': self._secondary_test_results,
            'final_run_outcome': self.final_run_outcome,
            # One validation-selected primary test evaluation, durably tracked
            # across finalization crashes and resumes.
            'locked_test_algorithm_id': self._locked_test_algorithm_id,
            'locked_test_state': self._locked_test_state,
            'locked_test_results': self._locked_test_results,
            # Archive (embedded for single-file atomicity)
            'archive_data': archive_data,
            # Per-iteration best snapshots (drives best_per_iteration.json)
            'best_per_iteration_data': best_per_iteration_data,
            # Size of atlas_run.log at start-of-iteration (used to truncate
            # stale partial-iteration entries on resume).
            'run_log_size': run_log_size,
        }

    def _restore_run_from_checkpoint(self, data: dict):
        """Restore all run-level state from a checkpoint dict.
        
        Called at the beginning of run() when resuming. Restores everything
        including the archive, counters, histories, random states, and run
        directory. After this method the search loop resumes with
        ``self.iteration + 1``.
        
        Args:
            data: Dictionary produced by _get_run_checkpoint_data()
        """
        # Helper to rehydrate a CandidateAlgorithm from its serialized form.
        def _deserialize_candidate(item):
            ind = CandidateAlgorithm(
                algorithm_name=item["algorithm_name"],
                description=item["description"],
                python_code=item["python_code"],
                iteration=item["iteration"],
                objective_value=item.get("objective_value"),
                avg_cost=item.get("avg_cost"),
                reference_ids=item.get("reference_ids", []),
            )
            if item.get("std_cost") is not None:
                ind.std_cost = item["std_cost"]
            if item.get("min_cost") is not None:
                ind.min_cost = item["min_cost"]
            if item.get("max_cost") is not None:
                ind.max_cost = item["max_cost"]
            if item.get("valid_instances") is not None:
                ind.valid_instances = item["valid_instances"]
            if item.get("operation") is not None:
                ind.operation = item["operation"]
            if item.get("unique_id"):
                try:
                    ind.unique_id = item["unique_id"]
                except Exception:
                    pass
            return ind

        # Restore archive from embedded data
        archive_data = data.get('archive_data', [])
        if archive_data:
            self.archive = Archive(self.config.max_archive_size)
            for item in archive_data:
                self.archive.algorithms.append(_deserialize_candidate(item))
            print(f"[CHECKPOINT] Archive restored: {len(self.archive)} algorithms")
        else:
            print(f"[CHECKPOINT] WARNING: No archive data in checkpoint")

        # Restore per-iteration best snapshots (drives best_per_iteration.json)
        bpi_data = data.get('best_per_iteration_data', [])
        self.best_per_iteration = [
            _deserialize_candidate(item) if item is not None else None
            for item in bpi_data
        ]

        # Evolution position
        self.iteration = data['iteration']
        self.algorithm_generation_counter = data['algorithm_generation_counter']
        self.evaluated_alg_count = data['evaluated_alg_count']
        self.llm_call_count = data['llm_call_count']

        # Objective Value tracking
        bfs = data.get('best_obj_val_so_far')
        self.best_obj_val_so_far = float('inf') if bfs is None else bfs
        self.convergence_history = [
            (c, float('inf') if f is None else f)
            for c, f in data.get('convergence_history', [])
        ]
        self.convergence_counter = data.get('convergence_counter', 0)
        self.best_obj_val_history = [
            float('inf') if v is None else v
            for v in data.get('best_obj_val_history', [])
        ]
        self.archive_size_history = list(data.get('archive_size_history', []))

        # Restore frozen validation-selection state.
        validation_state = data.get('validation_state')
        self._validation_state = validation_state if validation_state in (
            None, 'pool_frozen', 'evaluating', 'completed'
        ) else None
        pool_spec = data.get('validation_pool_spec')
        self._validation_pool_spec = pool_spec if isinstance(pool_spec, list) else []
        pool_context = data.get('validation_pool_context')
        self._validation_pool_context = (
            pool_context if isinstance(pool_context, dict) else {}
        )
        validation_results = data.get('validation_results')
        self._validation_results = (
            validation_results if isinstance(validation_results, dict) else {}
        )
        validation_selection = data.get('validation_selection')
        self._validation_selection = (
            validation_selection if isinstance(validation_selection, dict) else None
        )
        ledger = data.get('evaluation_ledger')
        self._evaluation_ledger = ledger if isinstance(ledger, list) else []
        split_manifests = data.get('split_manifests')
        self._split_manifests = (
            split_manifests if isinstance(split_manifests, dict) else {}
        )
        secondary_results = data.get('secondary_test_results')
        self._secondary_test_results = (
            secondary_results if isinstance(secondary_results, dict) else {}
        )
        final_outcome = data.get('final_run_outcome')
        self.final_run_outcome = final_outcome if isinstance(final_outcome, dict) else None

        # Locked primary-test state. Experiment checkpoint version validation
        # prevents older selection schemas from reaching this method.
        self._locked_test_algorithm_id = data.get('locked_test_algorithm_id')
        locked_state = data.get('locked_test_state')
        self._locked_test_state = (
            locked_state
            if locked_state in (None, 'not_attempted', 'started', 'completed')
            else None
        )
        locked_results = data.get('locked_test_results')
        self._locked_test_results = (
            locked_results if isinstance(locked_results, dict) else None
        )
        if self._locked_test_state == 'completed' and self._locked_test_results is None:
            self._locked_test_state = 'started'

        # Repair statistics
        self.repair_attempts = data.get('repair_attempts', 0)
        self.repair_successes = data.get('repair_successes', 0)
        saved_by_class = data.get('repair_stats_by_class') or {}
        if isinstance(saved_by_class, dict):
            for cls, bucket in saved_by_class.items():
                if isinstance(bucket, dict):
                    self.repair_stats_by_class[cls] = {
                        "attempts": int(bucket.get("attempts", 0)),
                        "successes": int(bucket.get("successes", 0)),
                    }

        # Timeline log
        self.algorithm_generation_log = data.get('algorithm_generation_log', [])

        # Token tracker
        token_state = data.get('token_tracker', {})
        if token_state:
            tracker = get_token_tracker()
            tracker.input_tokens = token_state.get('input_tokens', 0)
            tracker.output_tokens = token_state.get('output_tokens', 0)
            tracker.total_tokens = token_state.get('total_tokens', 0)
            tracker.call_count = token_state.get('call_count', 0)
            # Absent in checkpoints written before reasoning tracking existed.
            tracker.reasoning_tokens = token_state.get('reasoning_tokens', 0)

        # Restore Python random state
        py_state = data.get('py_random_state')
        if py_state:
            random.setstate((py_state[0], tuple(py_state[1]), py_state[2]))

        # Restore NumPy random state
        np_state = data.get('np_random_state')
        if np_state:
            np.random.set_state((
                np_state['kind'],
                np.array(np_state['keys'], dtype=np.uint32),
                np_state['pos'],
                np_state['has_gauss'],
                np_state['cached_gauss'],
            ))

        # Restore run_dir and all derived paths
        # __init__ created a NEW run_dir (with fresh timestamp) — override it
        # to the original directory so logs and artifacts continue there.
        saved_run_dir = data.get('run_dir')
        if saved_run_dir:
            orphaned_dir = self.run_dir  # The new dir created by __init__
            self.run_dir = saved_run_dir
            os.makedirs(self.run_dir, exist_ok=True)  # Ensure it exists
            # Update derived paths (computed from run_dir in __init__)
            self.run_log_file = os.path.join(self.run_dir, "atlas_run.log")
            self.llm_calls_file = os.path.join(self.run_dir, "llm_calls.jsonl")
            self.best_log_file = os.path.join(self.run_dir, "atlas_best.log")
            # Truncate atlas_run.log back to its size at the last successful
            # checkpoint, dropping any entries written during the partial
            # iteration that crashed (otherwise the same iteration's logs
            # would be duplicated when it is re-run).
            saved_log_size = data.get('run_log_size')
            if (isinstance(saved_log_size, int) and saved_log_size >= 0
                    and os.path.exists(self.run_log_file)):
                try:
                    current_size = os.path.getsize(self.run_log_file)
                    if current_size > saved_log_size:
                        with open(self.run_log_file, 'r+b') as _lf:
                            _lf.truncate(saved_log_size)
                        print(f"[CHECKPOINT] Truncated atlas_run.log: "
                              f"{current_size} -> {saved_log_size} bytes "
                              f"(dropped partial-iteration entries)")
                except Exception as _e:
                    print(f"[CHECKPOINT] Warning: could not truncate atlas_run.log: {_e}")
            # The application-level invocation ledger is intentionally append-only.
            # Start a new execution identity and record the resume without
            # deleting calls made after the checkpoint by the interrupted run.
            previous_execution_id = data.get('diagnostic_execution_id')
            self._diagnostic_execution_id = str(uuid.uuid4())
            self._last_llm_call_id = None
            if self.config.log_reasoning_summary:
                self._append_llm_diagnostic({
                    "schema_version": 1,
                    "event": "resume",
                    "timestamp_utc": datetime.utcnow().isoformat() + "Z",
                    "previous_execution_id": previous_execution_id,
                    "checkpoint_iteration": self.iteration,
                })
            # Update final-archive paths (derived from run_dir in __init__)
            run_folder_name = os.path.basename(self.run_dir.rstrip(os.sep))
            for attr_root, attr_run in (
                ('final_archive_repo_root', 'final_archive_run_dir'),
                ('final_archive_reps_root', 'final_archive_reps_run_dir'),
            ):
                if not hasattr(self, attr_root):
                    continue
                orphaned = getattr(self, attr_run, None)
                new_dir = os.path.join(getattr(self, attr_root), run_folder_name)
                setattr(self, attr_run, new_dir)
                # Clean up orphaned dir if it's different and empty
                if (orphaned and orphaned != new_dir and os.path.isdir(orphaned)):
                    try:
                        os.rmdir(orphaned)  # Only removes if empty
                    except Exception:
                        pass
            print(f"[CHECKPOINT] Restored run directory: {self.run_dir}")
            # Clean up the orphaned LOG directory created by __init__
            if orphaned_dir != self.run_dir and os.path.isdir(orphaned_dir):
                try:
                    # Never recursively delete a run directory: a timestamp/tag
                    # collision could make it pre-existing. Remove it only if
                    # it is demonstrably empty; otherwise leave harmless clutter.
                    os.rmdir(orphaned_dir)
                except OSError:
                    pass

        print(f"\n{'='*80}")
        print(f"[CHECKPOINT] Run state restored successfully")
        print(f"  Iteration: {self.iteration}")
        print(f"  Evaluated Algorithms: {self.evaluated_alg_count}/{self.config.max_evaluated_alg}")
        print(f"  Best Objective Value So Far: {self.best_obj_val_so_far}")
        print(f"  Archive Size: {len(self.archive)}")
        print(f"  LLM Call Attempts: {self.llm_call_count}")
        print(f"  Repair Stats: {self.repair_successes}/{self.repair_attempts}")
        if token_state and token_state.get('call_count', 0) > 0:
            print(f"  Token Tracker: {token_state['total_tokens']:,} total tokens from {token_state['call_count']} calls")
        print(f"{'='*80}\n")

    def cleanup(self):
        """Cleanup persistent evaluator resources"""
        if hasattr(self, 'persistent_evaluator') and self.persistent_evaluator:
            self.persistent_evaluator.cleanup()
            print("[ATLAS] Persistent evaluator cleaned up")
        # Cleanup embedding system if it supports cleanup
        if hasattr(self, 'embedding_system') and hasattr(self.embedding_system, 'cleanup'):
            try:
                self.embedding_system.cleanup()
            except Exception as _e:
                if self.config.verbose:
                    print(f"[ATLAS] Embedding system cleanup warning: {_e}")
