# ATLAS

![Version](https://img.shields.io/badge/version-1.0.5-0A7EA4)
![Python](https://img.shields.io/badge/python-3.12-3776AB)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20WSL2-2E8B57)
![License](https://img.shields.io/badge/license-MIT-8B5CF6)
![Benchmarks](https://img.shields.io/badge/benchmarks-FSS%20%7C%20CVRP%20%7C%20CVRPTW%20%7C%20QAP-D97706)
![Search%20Engine](https://img.shields.io/badge/search%20engine-quality--diversity-0F766E)
![Checkpoint](https://img.shields.io/badge/checkpoint-resume%20supported-059669)
![Evaluation](https://img.shields.io/badge/evaluation-worker%20process%20limits-475569)
[![Paper](https://img.shields.io/badge/paper-arXiv%3A2608.15546-B31B1B)](https://arxiv.org/abs/2608.15546)

ATLAS (Archive-based Three-Layer Algorithm Synthesis) is an LLM-driven
semantic-guided quality-diversity framework for full algorithm synthesis. Instead of evolving
small sub-components inside a fixed user scaffold, ATLAS generates complete,
executable optimization algorithms end-to-end, evaluates them on benchmark
instances, stores diverse families in an embedding-based archive, and improves
them through a three-layer search strategy.

Paper: [ATLAS: Scaffold-Free Algorithm Synthesis by LLMs via Embedding-Guided Quality-Diversity Search](https://arxiv.org/abs/2608.15546)

ATLAS currently supports:

| Benchmark | Description |
|-----------|-------------|
| FSS | Flow Shop Scheduling |
| CVRP | Capacitated Vehicle Routing Problem |
| CVRPTW | CVRP with Time Windows |
| QAP | Quadratic Assignment Problem |

## NEWS

- **December 2026:** ATLAS has been accepted for publication in **IEEE Transactions on Evolutionary Computation (TEVC)**. [Paper on IEEE Xplore](https://ieeexplore.ieee.org/document/11852025/).

## Table of Contents

- [NEWS](#news)
- [Platform Requirement and Execution Model](#platform-requirement-and-execution-model)
- [Note on Generated Code Execution](#note-on-generated-code-execution)
- [Installation](#installation)
- [Provider Setup (.env)](#provider-setup-env)
- [How to Run ATLAS](#how-to-run-atlas)
- [Checkpoint and Resume](#checkpoint-and-resume)
- [Validation Selection and Held-Out Test Protocol](#validation-selection-and-held-out-test-protocol)
- [Output Files and Directories](#output-files-and-directories)
- [Child Processes, Memory Limits, and Timing](#child-processes-memory-limits-and-timing)
- [Configuration Reference](#configuration-reference)
- [Troubleshooting](#troubleshooting)
- [Repository Map](#repository-map)
- [Contact](#contact)

## Platform Requirement and Execution Model

**ATLAS requires Linux or WSL2. Native Windows is not supported.**

It is required by the worker-process
and resource-control model used to evaluate LLM-generated code.

If your main operating system is Windows, that is fine, but you should run
ATLAS inside **WSL2** (typically Ubuntu), not in native Windows Python.

The setup used for development and validation was **WSL2 with Ubuntu 22.04**.

### Why Linux or WSL2 is required

- ATLAS evaluates generated algorithms in separate worker processes.
- Some generated Python code can exhaust memory or trigger heavy paging if it
  behaves badly.
- On Linux and WSL2, ATLAS uses `resource.setrlimit(RLIMIT_AS, ...)` to cap
  per-worker memory and stop those failures from taking down the full run.
- Native Windows does not provide the same practical memory-control path used
  here, so a bad generated algorithm is more likely to destabilize the process
  or crash the run.
- ATLAS also relies on `fork`-based worker startup to cheaply inherit loaded ML
  libraries. On native Windows, `spawn` is slower and substantially heavier.

### Windows users: use WSL2

If your main machine is Windows, the recommended path is to run ATLAS inside
WSL2 with Ubuntu and do all setup, environment activation, and execution from
the WSL side.

### Recommended VS Code + WSL2 workflow

For most Windows users, this is the simplest workflow:

1. Open VS Code.
2. Install the **WSL** extension by Microsoft (`ms-vscode-remote.remote-wsl`) if it is not already installed.
3. Press `Ctrl+Shift+P` and run **WSL: Connect to WSL using Distro...**.
4. Select **Ubuntu**.
5. Wait for VS Code to reopen with **WSL: Ubuntu** shown in the bottom-left corner.
6. Open the repository folder from inside WSL. For synthesis runs, keep it in
   the disposable Linux filesystem rather than on a Windows-mounted drive. The
   path will look something like:

```text
/home/yourname/ATLAS
```

7. Open a terminal with `Ctrl+backtick` (the `` ` `` key). It should now be a Linux bash terminal inside WSL.
8. Activate your conda environment and run ATLAS:

```bash
conda activate ATLAS
python run_ATLAS.py
```

If your conda environment has a different name, replace `ATLAS` with that name.

### WSL2 resource planning

When you run ATLAS inside WSL2, size the WSL2 VM with the evaluation settings
in mind, especially:

- `max_workers`
- `max_memory_per_worker_mb`
- the number of CPU threads available to WSL2

As a practical rule, you should provision enough WSL2 RAM for the worker pool,
plus additional headroom for Python, PyTorch, embeddings, the OS, and file
cache. The exact requirement depends on the problem, model, and host machine,
but you should not set WSL2 memory too close to the theoretical worker maximum.

Example used in practice:

- `max_workers = 31`
- `max_memory_per_worker_mb = 1024` (about 1 GB per worker)
- WSL2 memory = `30GB`
- WSL2 swap = `8GB`

That example is a practical sizing choice, not an exact formula. It reflects
the need to consider worker count together with per-worker memory when sizing
the WSL2 VM.

## Note on Generated Code Execution

ATLAS executes LLM-generated Python code. Each candidate runs in a separate
worker process under a per-instance timeout and, on Linux/WSL2, a memory cap
via `RLIMIT_AS`, so runaway or excessively allocating algorithms are contained
rather than left to consume the machine. The operator prompts ask only for
self-contained optimization algorithms and do not request file, network, or
system access.

These are resource-control measures, not isolation: the generated code runs
with normal Python built-ins and import access, so ATLAS is not a security
sandbox.


## Installation

### 1. Create a Python 3.12 environment

```bash
conda create -n ATLAS python=3.12 -y
conda activate ATLAS
python -m pip install --upgrade pip setuptools wheel
```

### 2. Install PyTorch first

Install PyTorch **before** `requirements.txt`, especially for GPU setups.

Example for CUDA 12.8:

```bash
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0
```

If your machine needs a different CUDA wheel, choose the matching command from
the PyTorch install selector and then continue.

CPU-only fallback:

```bash
pip install torch==2.10.0
```

### 3. Install the rest of the dependencies

```bash
pip install -r requirements.txt
```


## Provider Setup (.env)

Copy the tracked template to a local `.env` file, then add only the variables
relevant to the provider(s) you will use:

```bash
cp .env.example .env
```

The `.env` file is ignored by Git. Never commit real credentials, and follow
the generated-code security warning above when choosing the environment and
API key.

Example template:

```dotenv
# OpenAI
OPENAI_API_KEY=sk-...

# Azure OpenAI
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_VERSION=2025-04-01-preview

# Together AI
TOGETHER_API_KEY=...

# Anthropic
ANTHROPIC_API_KEY=...

# Claude via Azure Foundry
AZURE_ANTHROPIC_API_KEY=...
AZURE_ANTHROPIC_ENDPOINT=...
```

Provider expectations:

- `api_provider="openai"` requires `OPENAI_API_KEY`.
- `api_provider="azure"` requires `AZURE_OPENAI_API_KEY` and
  `AZURE_OPENAI_ENDPOINT`. `AZURE_OPENAI_API_VERSION` is optional and defaults
  to `2025-04-01-preview`.
- `api_provider="together"` requires `TOGETHER_API_KEY`.
- `api_provider="anthropic"` requires `ANTHROPIC_API_KEY`.
- `api_provider="azure_anthropic"` requires `AZURE_ANTHROPIC_API_KEY` and
  `AZURE_ANTHROPIC_ENDPOINT`.

Provider/model notes:

- For Azure OpenAI and Azure Anthropic, `model` should be the deployment name.
- `use_openai_priority=True` only applies to `api_provider="openai"`.
- `reasoning_effort` controls GPT-5 reasoning and, only in Claude diagnostic
  mode, the returned thinking effort; it is otherwise ignored.

## How to Run ATLAS

> **API-cost notice:** the checked-in runner uses the paper-scale run count and
> search budget: five independent runs with up to 500 evaluated algorithms per
> run. It additionally enables optional post-paper validation selection by
> default; see [Validation Selection and Held-Out Test Protocol](#validation-selection-and-held-out-test-protocol).
> Running `python run_ATLAS.py` can therefore
> make many paid LLM calls. Review the complete configuration, provider,
> deployment name, token/evaluation budget, and expected cost before starting.

### Where to edit configuration

ATLAS intentionally keeps the user-facing edit surface small:

- Edit `n_runs` in `run_ATLAS.py` to choose single-run vs multi-run.
- Edit the `ATLAS_config(...)` block in `run_ATLAS.py` to set the experiment.
- Treat `framework/atlas_config.py` as the canonical reference for parameter
  types and semantics.

In other words:

- `run_ATLAS.py` is for experiment-specific choices.
- `framework/atlas_config.py` is for parameter definitions and semantics.


### Multi-run mode

Set:

```python
n_runs = 5
```

Then run the following command:

```bash
python run_ATLAS.py
```

Multi-run behavior:

- Run `i` uses `atlas_seed = config.seed + i`.
- `training_seed` stays fixed across runs.
- `validation_set_seed` stays fixed across runs.
- `test_set_seed` stays fixed across runs.
- `evaluation_random_seed` stays fixed across runs; per-instance execution
  seeds are derived deterministically and used to reset Python's global
  `random` and NumPy's legacy global RNG equally across candidates.
- A multirun summary directory is created under `LOG/`.
- Aggregate JSON, text summaries, and convergence plots are written there.


## Checkpoint and Resume

ATLAS automatically saves experiment state throughout a run. If the run is
interrupted — by a crash, a manual stop, or a system restart — it can resume
from the last saved checkpoint rather than starting over.

### Relevant parameters

- `enable_checkpointing`
- `resume_from_checkpoint`
- `checkpoint_dir`

### What is saved

Checkpoint state includes:

- current run index in a multirun experiment
- completed run results so far
- current in-progress run state
- archive contents
- counters, histories, and convergence state
- token usage state
- repair statistics
- random states
- config snapshot
- frozen validation pool, selected algorithm identity, and held-out evaluation
  state/outcomes

### When checkpoints are written

- at the **beginning of each iteration** of the search loop
- around post-search validation selection and the locked held-out evaluation
- between runs during multi-run execution

Resume granularity note:

- Because checkpoints are taken at the start of each iteration, resuming will
  restart from the beginning of that iteration.


Checkpoint file location:

```text
CHECKPOINT/checkpoint.json
```

or the path configured by `checkpoint_dir`.

### Resume after interruption

Typical resume workflow:

1. Leave the checkpoint directory untouched.
2. Ensure `enable_checkpointing=True`.
3. Set `resume_from_checkpoint=True`.
4. Re-run `python run_ATLAS.py`.

ATLAS will:

- detect `checkpoint.json`
- validate key config identity fields
- restore the current experiment state
- continue from the interrupted point

### Start fresh and ignore an old checkpoint

If you do **not** want to resume:

- set `resume_from_checkpoint=False` once and rerun, or
- manually delete the checkpoint directory

When `resume_from_checkpoint=False`, ATLAS deletes any stale checkpoint at
startup and starts a new run. During that new run it still writes fresh
checkpoints if `enable_checkpointing=True`.

### Important caveats

- Checkpoint schema and the full immutable experiment identity are validated,
  including run counts, seeds, and the effective configuration. An old or
  mismatched checkpoint is ignored and replaced when the fresh run next saves.
- ATLAS deletes only `checkpoint.json` and its temporary file after all
  aggregate artifacts and plots complete successfully. It removes the
  checkpoint directory only when that directory is empty; unrelated files are
  never recursively deleted.
- If a crash happens between runs, ATLAS resumes at the next run.
- If a crash happens mid-run, ATLAS restores the in-progress run state.
- Forward validation selection requires `enable_checkpointing=True`; config
  validation rejects disabling it because the locked-test start marker must be
  durable for the at-most-once guarantee. This constraint applies only when the
  validation split is active.

## Validation Selection and Held-Out Test Protocol

> **The validation split is a post-paper addition.** The experiments
> reported in the paper used a plain train/test protocol: 31 training instances
> (`training_seed=2024`) and 31 locked test instances (`test_set_seed=42`), with
> no validation split, taking the training-best algorithm directly as the
> deployable solver. Validation selection was added afterwards to make the
> protocol more robust, by choosing the deployable solver on held-out data
> instead of on the instances the search itself optimized. It is enabled by
> default in this release but is fully optional: set
> `validation_set_n_instances=0` to reproduce the train/test protocol reported
> in the paper exactly. Nothing
> else about the protocol changes.

ATLAS uses three disjoint instance splits. Search and archive construction use
only the training split (31 instances for each checked-in problem default,
`training_seed=2024`). After a run reaches its search budget, ATLAS constructs
the selection pool as the final training-best algorithm plus up to
`validation_elite_neighbors` embedding-nearest neighbours (four by default), union the
training-best representative of every final semantic cluster except the cluster
containing the training-best algorithm. The union is deduplicated by SHA-256 of
the exact UTF-8 source, ordered by training rank, and then
frozen. No validation or test result can add a candidate, resume the search, or
modify this pool.
If identical source occurs under multiple archive identities, the occurrence
with the better training rank supplies the retained metadata.

### Validation selection

Every frozen pool member is evaluated on all 100 validation instances
(`validation_set_seed=2025`). The complete candidate-by-instance ledger is
written even when failures occur; `validation_fail_fast` is fixed at `False`.
A candidate that fails or produces a non-finite objective on any validation
instance is ineligible for selection.

`validation_elite_neighbors=4` fixes the number of final neighbours used by
post-search selection independently of the synthesis-time Layer 1 group size.

For each validation instance, the evaluator also computes a deterministic,
problem-specific reference objective independently of the synthesized
candidates. Candidate quality is the mean per-instance relative deviation:

```text
deviation_i (%) = 100 * (objective_i - reference_i) / reference_i
validation score = mean_i deviation_i
```

This normalization prevents large-magnitude instances from dominating the
selection. The reference is a measurement anchor, not a post hoc best value or
a claim that the reference is globally optimal. The dependency-free,
deterministic anchors are NEH for FSS; parallel Clarke-Wright savings for CVRP;
earliest-due-date seeding followed by cheapest capacity/time-window-feasible
insertion for CVRPTW; and total-flow/central-location greedy assignment followed
by at most `n` best-improving pair swaps for QAP. Accordingly, the reported
quantity is a **relative deviation**, not an optimality gap.

Selection is the plain minimum of that score: the candidate with the lowest mean
validation deviation wins. `validation_tie_tolerance_pp` defaults to `0.0`, so
the deterministic tiebreak (training rank, then exact-source SHA-256) fires only
when two scores are exactly equal, where it serves reproducibility rather than
statistics.

A positive margin is still accepted, but is not recommended: it lets training
rank override a strictly better validation score, which double-counts the
training evidence that already determined pool membership, and the margin
itself would be an uncalibrated free parameter. Because all pool members are
evaluated on the *same* validation instances with common execution seeds, the
comparison is paired and instance difficulty largely cancels, so genuine
differences are resolved more sharply than an unpaired standard error would
suggest. The resulting single solver is frozen before any test evaluation.

### Fresh locked test

The selected solver is evaluated once on all 31 fresh test instances
(`test_set_seed=42`) -- matching the training-set size, since every comparator
method under comparison is evaluated on the locked test set and its size
therefore multiplies across the whole comparison. When the validation split is
disabled, the solver reaching this stage is the training-best algorithm; the
locked-test procedure itself is identical either way.
Test success, failure, or objective value cannot change
the selected solver and never triggers a fallback to another archive member.
A failure on any test instance marks that run's locked test evaluation as
failed; aligned objectives, runtimes, per-instance records, and failure reasons
are retained. Validity and quality among valid evaluations are reported
separately. Failures are not converted into a PAR-style objective penalty.
If a process stops after the durable test-start marker, the outcome is recorded
as interrupted/unknown and is not re-run; unobserved instances are not mislabeled
as algorithm failures. If that interruption occurs before the test manifest is
materialized, planned ledger rows use synthetic slot identifiers and retain
instance-specific IDs, hashes, and execution seeds as `null`.

For synthesis methods, aggregate reporting keeps three estimands separate:

- validation-selection success over all synthesis runs
- end-to-end deployable-run yield over all synthesis runs
- conditional locked-test validity among runs with a known attempted outcome

Each proportion receives a Wilson 95% interval. Not-attempted and
interrupted/unknown counts remain explicit, while conditional solution-quality
statistics use only complete valid test vectors.

The seeds of all active splits must be pairwise distinct. Solver
executions use deterministic per-split/per-instance seeds derived from
`evaluation_random_seed=2027`, with the same execution seed supplied to every
candidate on a given instance. The evaluator resets Python's global `random`
and NumPy's legacy global RNG; independently created generators (including
`numpy.random.default_rng()`), library-specific RNGs, and hash-order effects are
outside this guarantee. The validation protocol does not impose a
shorter design-time limit: the configured per-instance evaluation cap is
unchanged.

`evaluate_frozen_repertoire_on_test=False` by default. If explicitly enabled
before the run, ATLAS may evaluate a prespecified frozen repertoire for a
secondary diagnostic analysis. Those results cannot alter the
validation-selected solver or the primary locked-test result.

## Output Files and Directories

ATLAS writes three classes of outputs:

- per-run outputs inside `LOG/atlas_<problem>_<tag?>_<timestamp>/`
- multirun outputs inside `LOG/multirun_<problem>_<tag?>_<n_runs>runs_<timestamp>/`
- repository-style exports under `Algorithm_repository/`,
  `Final_archive_repository/`, and `Final_archive_representatives/`

### Per-run output directory

Run directory naming:

```text
LOG/atlas_<problem_type>_<timestamp>/
LOG/atlas_<problem_type>_<run_tag>_<timestamp>/
```

Typical contents:

```text
atlas_run.log
convergence_by_evaluated_alg.csv
convergence_by_iteration.csv
archive_size_per_iteration.csv
convergence_data.json
plots.pdf
repair_statistics.json
token_usage.json
train_validation_test_statistics.json
validation_selection.json
validation_pool.json
split_manifest.json
evaluation_ledger.json
best_found_algorithm.json
selected_on_validation_<ID>.py
selected_on_validation_<ID>.json
archive_iter<N>.json
```

Notes:

- Some files are controlled by output flags such as `save_run_logs`,
  `save_convergence_data`, `plot_results`, `periodic_archive_every`,
  `save_code`, and `save_best_code`.
- `token_usage.json` is primarily relevant for OpenAI/Azure-style providers.
- `repair_statistics.json` contains per-run granular repair counts by error
  class.
- `best_found_algorithm.json` is the canonical run-level summary of the single
  validation-selected algorithm under `selected_algorithm`, together with its
  validation record and locked test outcome.
- `validation_selection.json` records the complete frozen pool, eligibility,
  normalized scores, tie set, deterministic tie-break, and selected identity.
- `validation_pool.json` records the exact pool plus the training objectives,
  exact-source identities, embedding hashes, best-neighbour similarities, and
  full-archive cluster membership used to construct it.
- `split_manifest.json` records stable instance IDs and hashes. Its
  `normalization_binding_sha256` binds the immutable instance manifest to the
  versioned deterministic-reference identity and ordered reference-objective
  vector; validation creates this binding without materializing the test set.
  `evaluation_ledger.json` stores aligned objectives, runtimes, execution seeds,
  constraint/failure status, and errors for every held-out evaluation.
- Failed validation and test outcomes retain aligned `per_instance` values and
  `instance_errors`; failed runs are not silently dropped or replaced.

### Algorithm repository exports

These are separate from run folders:

```text
Algorithm_repository/<ProblemType>/
Final_archive_repository/<ProblemType>/<run_id>/
Final_archive_representatives/<ProblemType>/<run_id>/
```

Meaning:

- `Algorithm_repository/<ProblemType>/`: every successfully evaluated algorithm
  exported as a standalone JSON during the run.
- `Final_archive_repository/<ProblemType>/<run_id>/`: surviving final archive for
  that run.
- `Final_archive_representatives/<ProblemType>/<run_id>/`: the final selected
  representatives and their test-set outputs.

### Multi-run output directory

Multirun directory naming:

```text
LOG/multirun_<problem_type>_<n_runs>runs_<timestamp>/
LOG/multirun_<problem_type>_<run_tag>_<n_runs>runs_<timestamp>/
```

Typical contents:

```text
multirun_results.json
multirun_summary.txt
repair_statistics.json
convergence_by_evaluated_alg.csv
convergence_by_evaluated_alg.pdf
convergence_by_iteration_data.csv
convergence_by_iteration.pdf
```

Meaning:

- `multirun_results.json`: aggregated results and per-run data.
- `multirun_summary.txt`:  experiment summary.
- `repair_statistics.json`: aggregated repair counts across runs plus per-run
  repair payloads.
- convergence CSV/PDF artifacts: aggregate plots across runs.

## Child Processes, Memory Limits, and Timing

### Evaluation model

- Each candidate algorithm is evaluated on a set of benchmark instances.
- Evaluation runs inside persistent worker processes.


### Worker count

`max_workers` controls the worker-process pool:

- `None`: auto-select `min(CPU cores, n_instances)`.
- integer `N`: use up to `N`, but still cap at CPU count and instance count.

Effective workers are therefore:

```text
actual_workers = min(requested_workers_or_cpu_count, cpu_count, n_instances)
```

Lowering `max_workers` below the number of instances makes evaluation slower,
because instances must be processed in batches.

### Memory limits

`max_memory_per_worker_mb` limits additional virtual-address-space allocation
by each worker above its inherited process footprint:

- `0`: unlimited
- `>0`: allow approximately that many additional MB per worker

On Linux/WSL, this uses `RLIMIT_AS`. If an allocation exceeds the limit:

- the worker raises a memory failure
- the algorithm is tagged as a memory-limit failure
- REPAIR can target it as `memory_limit`

### Timeout model

`timeout_per_instance` is the only user-tunable timeout. It limits the runtime
of a single `(algorithm, instance)` evaluation.


### Failure semantics relevant to repair

Failed evaluations can be classified as:

- memory limit
- timeout
- partial failure
- constraint violation
- runtime error
- unknown

## Configuration Reference

The values shown below are the **checked-in release defaults**. They retain the
paper-scale search settings, while optional validation selection is a post-paper
addition enabled by default. Set `validation_set_n_instances=0` to reproduce
the train/test protocol reported in the paper. The defaults are shared by
`framework/atlas_config.py` and the explicitly listed configuration in
`run_ATLAS.py`, avoiding hidden fallback differences.

For reproducibility, archive the complete effective configuration used for each
experiment. When changing a default in future, update the paper, dataclass,
entrypoint, and this reference together.

### Top-level runner setting in `run_ATLAS.py`

- `n_runs` (`5`; not part of `ATLAS_config`): number of independent runs.
  - `1` means single-run mode.
  - `>1` means multi-run mode with aggregation.

### Search budget and experiment identity

- `termination_criterion` (`"evaluations"`): which budget gates termination.
  - `"evaluations"`: stop when `evaluated_alg_count >= max_evaluated_alg`.
  - `"tokens"`: stop when cumulative LLM input + output tokens ≥ `max_total_tokens`.
    Only supported for `api_provider` in `{"openai", "azure"}`; construction fails
    fast with a clear error for other providers.
    Tokens are counted from every API call that returns a response — including
    calls whose output fails Pydantic/LangChain validation — because those calls
    are still billed. Network errors that never return a response are not counted.
    The budget resets at the start of each run in a multi-run experiment.
- `max_evaluated_alg` (`500`): stop after this many evaluated algorithms
  (active when `termination_criterion = "evaluations"`).
- `max_total_tokens` (`10_000_000`): cumulative input + output token cap
  (active when `termination_criterion = "tokens"`).
- `initial_archive_size` (`50`): number of candidate algorithms generated during initialization and
  added to the archive before the iterative search begins.
- `seed` (`42`): base search seed. In multi-run mode, run `i` uses `seed + i`.
- `training_seed` (`2024`): seed for training-instance generation.

### Validation selection and locked test

- `validation_selection_enabled` (`True`): freeze the post-search candidate
  pool and select one deployable solver using only the validation split.
  Post-paper addition; set to `False` (or set
  `validation_set_n_instances=0`) for the train/test protocol reported in the
  paper, in which the training-best algorithm is taken directly as the
  deployable solver.
- `validation_set_seed` (`2025`): validation-instance generation seed. Ignored
  when the validation split is disabled.
- `validation_set_n_instances` (`100`): validation-set size; must be a
  non-negative integer and cannot be a Boolean value. **`0` disables the
  validation split**, reducing the protocol to train/test as used for the
  reported results. This is the only split-size parameter that may be zero.
- `validation_elite_neighbors` (`4`): number of final-embedding neighbours
  added to the training best in the frozen post-search pool; independent of
  synthesis-time `elite_group_size`.
- `validation_reference` (`"deterministic_problem_reference"`): built-in,
  independently generated reference objective vector used for per-instance
  normalization.
- `validation_tie_tolerance_pp` (`0.0`): tie margin in percentage points; must
  be finite and non-negative. At the `0.0` default, selection is the plain
  minimum of the validation score and the tiebreak applies only to exactly
  equal scores. A positive value is accepted but not recommended (see
  [Validation selection](#validation-selection)).
- `validation_fail_fast` (`False`): fixed at `False` so every candidate and
  instance has a ledger record. A validation failure makes that candidate
  ineligible rather than terminating validation of the pool.
- `evaluation_random_seed` (`2027`): base for deterministic common execution
  seeds that reset Python's global `random` and NumPy's legacy global RNG on
  validation and test instances; independent RNG objects are not controlled.
- `test_set_seed` (`42`): fresh test-instance generation seed.
- `test_set_n_instances` (`31`): fresh test-set size; must be a positive
  integer and cannot be a Boolean value. Kept equal to the training-set size,
  since every comparator method (not only ATLAS and EoH-Full) is evaluated on
  the locked test set and its size therefore multiplies across the whole
  comparison.
- `evaluate_frozen_repertoire_on_test` (`False`): optional secondary diagnostic
  evaluation of a repertoire frozen before test access. It cannot affect
  primary selection or reporting.

`training_seed` and `test_set_seed` are checked for pairwise distinctness when
`ATLAS_config` is constructed, and `validation_set_seed` joins that check
whenever the validation split is active. With validation disabled its seed is
inert and is excluded, so it may take any integer value. Setting
`validation_set_n_instances=0` clears `validation_selection_enabled`, and
clearing `validation_selection_enabled` zeroes `validation_set_n_instances`, so
the two are always consistent regardless of which one you set.

### Archive management and duplicate removal

- `max_archive_size` (`100`): maximum number of algorithms kept in the archive.
- `deduplication_similarity_threshold_strict` (`0.95`): if similarity is above
  this, remove as a duplicate regardless of objective value.
- `deduplication_similarity_threshold_moderate` (`0.90`): moderate duplicate
  threshold that also requires close objective values.
- `deduplication_obj_val_threshold` (`0.01`): maximum absolute objective-value
  gap for moderate-threshold duplicate removal.

### Archive structure and clustering

- `elite_group_size` (`5`): size of Layer 1 elite group (best + nearest
  neighbors).
- `min_cluster_size` (`2`): minimum cluster size after clustering; smaller
  clusters are merged into larger nearby clusters.
- `kmedoids_n_init` (`10`): number of random initializations for k-medoids.
- `kmedoids_max_iter` (`300`): maximum iterations for k-medoids convergence.
- `auto_k_min` (`3`): lower bound for automatic K selection.
- `auto_k_max` (`10`): upper bound for automatic K selection.
- `min_cluster_size_for_combine_in_layer2` (`2`): minimum cluster size needed
  to run Layer 2 Combine for that cluster.

### Operator counts, probabilities, and diversification

- `combine_num_references` (`2`): number of references used for every Combine
  call.
- `diverge_num_references` (`3`): number of references used for every Diverge
  call.
- `improve_prob` (`0.5`): probability of Improve at Layer 1 and Layer 2.
- `tune_prob` (`0.5`): probability of Tune at Layer 1 and Layer 2.
- `simplify_prob` (`0.2`): probability of Simplify at Layer 1 and Layer 2.
- `num_intensive_best_refinement` (`{"improve": 2, "tune": 2, "simplify": 2}`):
  extra calls applied to the best algorithm in addition to the mandatory
  first call for each operator. For example, a value of `2` means the
  operator is applied `1` (mandatory) + `2` (extra) = `3` times to the best
  algorithm. 
- `init_phase2_fraction` (`0.6`): fraction of the initial archive created via
  Phase 2 Diverge.

### Embedding configuration

- `text_embedding_model` (`"Alibaba-NLP/gte-large-en-v1.5"`): embedding model
  used for algorithm representations.


### LLM configuration

- `model` (`"gpt-5-mini"`): model or deployment name.
- `api_provider` (`"azure"`): one of `openai`, `azure`,
  `together`, `anthropic`, or `azure_anthropic`.
- `llm_model_family` (`None`): optional explicit model capability profile;
  configure it when an Azure deployment name does not identify its model.
- `max_output_tokens` (`None`): optional positive per-call output-token limit.
  Canonical GPT-5 reasoning models use 128,000 when this is `None`; other
  models use their provider/model default.
- `use_openai_priority` (`False`): OpenAI-only priority tier toggle.
- `reasoning_effort` (`low`): GPT-5 reasoning level, or Claude thinking level
  when diagnostic logging is enabled. One of `minimal`, `low`, `medium`, or
  `high`.
- LLM sampling temperature is fixed to `1.0` by default (`LLM_TEMPERATURE`)
  and can be changed in `framework/constants.py`.
- `system_message` (`DEFAULT_PERSONA`): system prompt prepended to every
  operator request.

### Evaluation, worker processes, and failure handling

- `timeout_per_instance` (`210.0` for the checked-in FSS default): wall-clock
  timeout for one `(algorithm, instance)` evaluation. The paper uses 30 seconds
  for CVRP, 120 for CVRPTW, and 240 for QAP; update this field when switching
  `problem_type`.
- `repair_max_attempts` (`1`): how many repair attempts to make on a failed
  algorithm before discarding it.
- `max_workers` (`31`): requested worker-process count, capped internally by
  CPU count and instance count.
- `max_memory_per_worker_mb` (`1024`): additional virtual-address-space
  allowance per worker in MB on Linux/WSL; `0` would disable the limit.

### Logging and output control

- `log_dir` (`"./LOG"`): root directory for run folders and multirun folders.
- `run_tag` (`""`): optional output-only tag inserted into folder names; it
  does not alter the search method.
- `save_code` (`True`): gate for the `selected_on_validation_<ID>` code/JSON output
  in the run folder. `save_best_code` only has effect when this is `True`.
- `verbose` (`2`): console verbosity level.
- `plot_results` (`True`): write the composite per-run `plots.pdf`.
- `show_prompts` (`False`): print prompts to stdout during execution.
- `show_generated_algorithms` (`False`): print generated code to stdout.
- `log_reasoning_summary` (`False`): debugging and education only; it increases
  token usage, so keep it `False` for every reported experiment.
- `save_run_logs` (`True`): write `atlas_run.log`.
- `save_convergence_data` (`True`): write convergence CSV/JSON artifacts.
- `periodic_archive_every` (`1`): write `archive_iter<N>.json` every N
  iterations. Set `None` or `0` to disable.
- `export_algorithm_repository` (`True`): export every successful algorithm to
  `Algorithm_repository/<ProblemType>/`.
- `export_final_archive_repository` (`True`): export final archive and
  representative subsets to `Final_archive_repository/` and
  `Final_archive_representatives/`.
- `save_best_code` (`True`): write the validation-selected
  `selected_on_validation_<ID>.py/.json`, including its validation selection
  record and locked test outcome. Requires
  `save_code=True`.

### Checkpoint and resume settings

- `enable_checkpointing` (`True`): enable checkpoint saving; required when
  `validation_selection_enabled=True` so locked-test access is durably marked.
- `resume_from_checkpoint` (`True`): whether to resume from an existing
  checkpoint on startup.
- `checkpoint_dir` (`"./CHECKPOINT"`): directory containing `checkpoint.json`.

### Problem selection

- `problem_type` (`"FSS"`): choose one of `FSS`, `CVRP`, `CVRPTW`, or `QAP`.

### FSS parameters

- `fss_n_jobs` (`50`): number of jobs.
- `fss_n_machines` (`10`): number of machines.
- `fss_n_instances` (`31`): number of training instances evaluated per
  algorithm.
- `fss_processing_min` (`10`): minimum processing time.
- `fss_processing_max` (`100`): exclusive upper bound for generated processing
  times; sampled values are in `[fss_processing_min, fss_processing_max)`.

### CVRP parameters

- `cvrp_n_customers` (`50`): number of customers.
- `cvrp_capacity` (`40`): vehicle capacity.
- `cvrp_n_instances` (`31`): number of training instances.
- `cvrp_coord_min` (`0.0`): minimum coordinate value.
- `cvrp_coord_max` (`1.0`): maximum coordinate value.
- `cvrp_demand_min` (`1`): minimum demand.
- `cvrp_demand_max` (`9`): maximum demand.

### CVRPTW parameters

- `cvrptw_n_customers` (`50`): number of customers.
- `cvrptw_capacity` (`40`): vehicle capacity.
- `cvrptw_n_instances` (`31`): number of training instances.
- `cvrptw_coord_min` (`0.0`): minimum coordinate value.
- `cvrptw_coord_max` (`1.0`): maximum coordinate value.
- `cvrptw_demand_min` (`1`): minimum demand.
- `cvrptw_demand_max` (`10`): exclusive upper bound for generated customer
  demand; sampled values are in `[cvrptw_demand_min, cvrptw_demand_max)`.
- `cvrptw_max_time` (`4.6`): route-completion horizon.
- `cvrptw_service_time_min` (`0.15`): minimum service time.
- `cvrptw_service_time_max` (`0.20`): upper bound passed to the service-time
  generator; sampled values are in `[cvrptw_service_time_min, cvrptw_service_time_max)`.
- `cvrptw_time_window_length_min` (`0.15`): minimum time-window length.
- `cvrptw_time_window_length_max` (`0.20`): upper bound passed to the time-
  window-length generator; sampled values are in
  `[cvrptw_time_window_length_min, cvrptw_time_window_length_max)`.

### QAP parameters

- `qap_n_facilities` (`50`): number of facilities/locations.
- `qap_n_instances` (`31`): number of training instances.
- `qap_matrix_min` (`1`): minimum matrix entry.
- `qap_matrix_max` (`100`): maximum matrix entry.

## Troubleshooting

### CUDA is not visible

If `torch.cuda.is_available()` returns `False`:

- install the correct PyTorch wheel for your CUDA runtime
- verify the GPU is visible from inside Linux/WSL
- rerun the verification snippet from the Installation section

### Install conflicts or broken environments

Create a fresh environment and reinstall in this order:

1. Python 3.12 environment
2. PyTorch
3. `pip install -r requirements.txt`

### Missing provider credentials

If ATLAS raises errors such as `OPENAI_API_KEY missing in environment (.env)`:

- create or fix `.env`
- ensure the variable names match the provider exactly
- rerun from the repository root so `.env` is discovered

### Checkpoint found but ignored

ATLAS will ignore a checkpoint if its schema or immutable experiment identity
does not match. Common causes include:

- `problem_type` changed
- `training_seed` changed
- run count, base/test seed, or another configuration field changed
- the checkpoint was created by an older release schema

If you intended to start fresh, set `resume_from_checkpoint=False` or delete the
checkpoint directory.

### Runs are timing out too often

Try one or more of the following:

- increase `timeout_per_instance`
- reduce problem size for debugging
- reduce `max_workers` if the host is overloaded
- use a stronger model or more conservative search budget during debugging

### Runs hit memory errors too often

Try one or more of the following:

- increase `max_memory_per_worker_mb`
- reduce instance sizes during debugging
- reduce `max_workers` if total system memory is tight
- inspect `repair_statistics.json` to confirm memory-limit failures dominate


## Repository Map

For normal use, you only need two files:

- `run_ATLAS.py`: the user entrypoint. Set `n_runs` and edit the
  `ATLAS_config(...)` block here.
- `README.md`: the setup guide and user manual.

The rest of the code is framework internals and is usually only relevant if you
are extending or modifying ATLAS itself.

### Source tree

```text
.
├── README.md
├── .env.example
├── .gitignore
├── requirements.txt
├── LICENSE
├── run_ATLAS.py
├── SAMPLE_SYNTHESIZED_ALGORITHMS/
│   ├── README.md
│   ├── FSS/
│   ├── CVRP/
│   ├── CVRPTW/
│   └── QAP/
├── framework/
│   ├── __init__.py
│   ├── archive_clustering.py
│   ├── archive_manager.py
│   ├── atlas_config.py
│   ├── atlas_search.py
│   ├── code_validation.py
│   ├── constants.py
│   ├── core_models.py
│   ├── embedding_system.py
│   ├── evaluation_system.py
│   ├── llm_operators.py
│   ├── multi_runner.py
│   ├── problem_definitions.py
│   ├── prompt_system.py
│   ├── similarity_metrics.py
│   └── validation_protocol.py
```

### What each framework module does

- `framework/atlas_config.py`: the `ATLAS_config` dataclass and default values.
- `framework/atlas_search.py`: archive initialization, iterative search,
  operator execution, repair, logging, final evaluation, and per-run outputs.
- `framework/multi_runner.py`: single-run/multi-run wrapper, checkpointing,
  result aggregation, multirun summaries, and multirun plots.
- `framework/evaluation_system.py`: worker-process evaluation, instance
  generation, timeouts, and memory limits.
- `framework/validation_protocol.py`: normalized validation scoring,
  deterministic execution-seed derivation, eligibility, and tie-breaking.
- `framework/embedding_system.py`: text embedding model loading and embedding
  generation.
- `framework/similarity_metrics.py`: similarity computation for archive search
  and duplicate removal.
- `framework/archive_manager.py`: archive storage, pruning, and duplicate
  removal.
- `framework/archive_clustering.py`: k-medoids clustering and auto-K selection.
- `framework/llm_operators.py`: Create, Improve, Tune, Simplify, Combine,
  Diverge, and Repair calls to the configured LLM provider.
- `framework/prompt_system.py`: prompt construction for all operator types.
- `framework/problem_definitions.py`: benchmark-specific interfaces and
  instance-generation definitions.
- `framework/code_validation.py`: required solver-entry-point check for
  generated Python code before execution. This is not a security sandbox or
  general-purpose code sanitizer.
- `framework/core_models.py`: candidate-algorithm data structures and response
  models.
- `framework/constants.py`: shared constants and default persona text.

### Generated directories at runtime

These are created or populated when you run experiments:

```text
LOG/
Algorithm_repository/
Final_archive_repository/
Final_archive_representatives/
CHECKPOINT/            # only while a checkpointed run is in progress
```

## Contact

Danial Yazdani — [danial.yazdani@gmail.com](mailto:danial.yazdani@gmail.com)
