# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

"""
Prompt System for ATLAS
========================

Constructs LLM prompts for all operator types in ATLAS's three-layer search.
Includes the PromptBuilder class and utility functions for displaying generated algorithms.
"""

from typing import List, Optional, Dict, Any
from .core_models import CandidateAlgorithm, AlgorithmResponse
from .problem_definitions import ProblemConfig
from .constants import DEFAULT_PERSONA


class PromptBuilder:
    """Flexible prompt builder for different operators and problems"""
    
    # ========== SYSTEM MESSAGE COMPONENTS ==========
    
    # JSON instruction (constant across all operators)
    JSON_INSTRUCTION = "Your response must be a single, valid JSON object that strictly adheres to the requested schema."
    
    # ========== COMMON PROMPT SECTIONS ==========
    
    AVAILABLE_LIBRARIES = """
Available Python libraries (pre-imported as globals):
- numpy (as np), random, itertools, math, collections, heapq, copy, time
- You may import additional standard library modules within your function if needed"""
    
    RANDOMNESS_NOTE = "- If using randomness, set random seed to 42 inside the function."
    
    @staticmethod
    def get_json_format_instructions(function_name: str, operator_type: str = "create") -> str:
        """Generate operator-specific JSON format instructions
        
        Args:
            function_name: Name of the function to implement (e.g., 'solve_fssp')
            operator_type: One of: 'create', 'combine', 'diverge',
                          'improve', 'tune', 'simplify', 'repair'
        
        Returns:
            JSON format instructions with operator-specific description guidance
        """
        # Base JSON format (common to all operators)
        base_format = f"""Return exactly one valid JSON object, with no text before or after it. The object must contain exactly these three required string fields:
- "python_code": Complete Python source code containing the {function_name} function. Encode it as one JSON string using standard JSON escaping. After JSON parsing, the value must be normal multi-line Python source code with correct indentation. Do not use Markdown code fences or return the code as a list of lines.
- "algorithm_name": A descriptive name for the algorithm, written as a natural phrase with spaces rather than underscore-concatenated terms.
- "description": A self-contained explanation of what the algorithm does and how it works, including its approach, mechanisms, logic, and key characteristics.

Use only ASCII characters in the decoded values of all three fields."""
        
        # Operator-specific additional instructions
        if operator_type == "create":
            # No additional instructions for create
            return base_format
        
        elif operator_type == "combine":
            return base_format + """

NOTES ON ALGORITHM DESCRIPTION (in JSON response):
When writing the 'description' field in your JSON response:
- Write as if explaining to someone who does NOT have access to the reference algorithms
- Describe what the algorithm does and how it works in a self-contained way
- If someone reads only the description (without seeing the reference algorithms), it should make complete sense"""
        
        elif operator_type == "diverge":
            return base_format + """

NOTES ON ALGORITHM DESCRIPTION (in JSON response):
When writing the 'description' field in your JSON response:
- Do not mention the reference algorithms or make any comparisons to them"""
        
        elif operator_type == "improve":
            return base_format + """

NOTES ON ALGORITHM NAME AND DESCRIPTION (in JSON response):
When writing the 'algorithm_name' and 'description' fields in your JSON response:
- Write as if describing the algorithm to someone who does NOT have access to the original algorithm
- DO NOT mention: improved, enhanced, optimized, better, or upgraded in the name or description
- The algorithm name should describe WHAT it does, not that it is an improvement"""
        
        elif operator_type == "tune":
            return base_format + """

NOTES ON ALGORITHM NAME AND DESCRIPTION (in JSON response):
When writing the 'algorithm_name' and 'description' fields in your JSON response:
- Keep the original algorithm name and description unchanged, UNLESS they explicitly mention specific parameter values
- If parameter values appear in the original name or description, update ONLY those values to reflect the new configuration
- Do not add terms like: tuned, adjusted, calibrated, refined, or optimized in the name or description"""
        
        elif operator_type == "simplify":
            return base_format + """

NOTES ON ALGORITHM NAME AND DESCRIPTION (in JSON response):
When writing the 'algorithm_name' and 'description' fields in your JSON response:
- Write as if describing the algorithm to someone who does NOT have access to the original algorithm
- DO NOT mention: simplified, streamlined, reduced, lighter, lightweight, removed complexity, pruned, or trimmed in the name or description"""
        
        elif operator_type == "repair":
            return base_format + """

NOTES ON ALGORITHM NAME AND DESCRIPTION (in JSON response):
When writing the 'algorithm_name' and 'description' fields in your JSON response:
- Write it as a standalone algorithm and as if describing it to someone who does NOT have access to the failed version
- DO NOT mention: repaired, fixed, debugged, corrected, or patched in the name or description"""
        
        else:
            # Default to base format for unknown operator types
            return base_format
    
    # ========== SYSTEM MESSAGE BUILDER ==========
    
    @classmethod
    def build_system_message(cls, persona: Optional[str] = None) -> str:
        """Build the LLM system message: persona text + JSON instruction.

        Args:
            persona: Optional system-message text. When None or empty, falls
                back to DEFAULT_PERSONA from `framework.constants`.
        """
        prefix = persona if persona else DEFAULT_PERSONA
        return f"{prefix} {cls.JSON_INSTRUCTION}"
    
    # ========== USER MESSAGE BUILDERS ==========
    
    @classmethod
    def build_problem_description_section(cls, problem_config: ProblemConfig, include_example: bool = True) -> str:
        """Build the problem description section
        
        Args:
            problem_config: Problem configuration
            include_example: If False, skip example even if provided (useful when reference/current code serves as example)
        """
        sections = [
            problem_config.problem_description,
            "",
            f"Input: {problem_config.get_input_description()}",
            f"Output: {problem_config.output_description}",
        ]
        
        # Add constraints section if provided (BEFORE example for better logical flow)
        if problem_config.constraints:
            sections.append("")
            sections.append("Constraints:")
            sections.extend([f"- {constraint}" for constraint in problem_config.constraints])
        
        # Add example section if provided AND requested
        # (Skip for operators with reference/current code, as that code serves as the real example)
        # Example comes AFTER constraints to demonstrate how constraints apply in practice
        if include_example and problem_config.example:
            sections.append("")
            sections.append("Example:")
            sections.append(problem_config.example)
        
        return "\n".join(sections)
    
    @classmethod
    def build_technical_requirements_section(cls, problem_config: ProblemConfig) -> str:
        """Build requirements and additional information section"""
        requirements = [
            "Requirements and Additional Information:",
            f"- Provide a Python function: {problem_config.get_function_signature()}"
        ]
        # Escape curly braces in requirements to prevent LangChain template interpretation
        escaped_requirements = [cls.escape_template_braces(req) for req in problem_config.specific_requirements]
        requirements.extend([f"- {req}" for req in escaped_requirements])
        
        # Only add randomness note for problems where randomness is appropriate
        if problem_config.allow_randomness:
            requirements.append(cls.RANDOMNESS_NOTE)
        
        return "\n".join(requirements)
    
    @classmethod
    def build_create_prompt(cls, problem_config: ProblemConfig) -> str:
        """Build complete user prompt for create operator
        
        Note: Create INCLUDES example because there's no reference code to learn from.
        """
        sections = [
            "",
            problem_config.task_description,
            "",
            cls.build_problem_description_section(problem_config, include_example=True),
            "",
            cls.build_technical_requirements_section(problem_config),
            "",
            cls.AVAILABLE_LIBRARIES,
            "",
            cls.get_json_format_instructions(problem_config.function_name, operator_type="create"),
            "",
            problem_config.approach_guidance
        ]
        return "\n".join(sections)
    
    @staticmethod
    def escape_template_braces(text: str) -> str:
        """Escape curly braces to prevent LangChain template interpretation
        
        LangChain's ChatPromptTemplate treats strings as format strings,
        so we need to escape { and } by doubling them: {{ and }}
        """
        return text.replace("{", "{{").replace("}", "}}")
    
    @classmethod
    def format_reference_info(cls, reference: CandidateAlgorithm, reference_num: int) -> str:
        """Format information about a single reference.

        The archive only ever stores working algorithms (failed evaluations are
        discarded after one repair attempt), so no status field is rendered.

        Args:
            reference: The reference algorithm to format
            reference_num: Reference number (1, 2, 3, ...)
        """
        info_lines = [
            f"REFERENCE ALGORITHM {reference_num}:",
            f"Name: {cls.escape_template_braces(reference.algorithm_name)}",
            f"Description: {cls.escape_template_braces(reference.description)}",
        ]

        # Add code with escaped braces to prevent LangChain template interpretation
        escaped_code = cls.escape_template_braces(reference.python_code)
        info_lines.append(f"Code:\n{escaped_code}\n")
        
        return "\n".join(info_lines)
    
    @classmethod
    def build_combine_context(cls, references: List[CandidateAlgorithm]) -> Dict[str, Any]:
        """Analyze references and build context for combine/diverge prompts
        
        Args:
            references: List of reference algorithms
        """
        # Format all reference information
        reference_descriptions = [cls.format_reference_info(p, i+1) for i, p in enumerate(references)]
        references_info = "\n\n".join(reference_descriptions)
        
        return {
            "references_info": references_info,
            "num_references": len(references)
        }
    
    @classmethod
    def build_combine_prompt(cls, problem_config: ProblemConfig, references: List[CandidateAlgorithm]) -> str:
        """Build complete user prompt for combine operator
        
        This operator combines strengths from multiple reference algorithms.
        
        Note: Combine EXCLUDES example because reference codes serve as concrete examples.
        
        Args:
            problem_config: Problem configuration
            references: List of reference algorithms
        """
        context = cls.build_combine_context(references)

        sections = [
            f"We have {context['num_references']} different algorithms for the following problem.",
            "",
            cls.build_problem_description_section(problem_config, include_example=False),
            "",
            f"Your task is to design a new algorithm by combining insights from these algorithms, which are listed below.",
            "",
            context['references_info'],
            "",
            "Your goals in designing a NEW algorithm are:",
            "1. Designing a new algorithm that is different from the given ones but motivated by them",
            "2. Combining strengths of the given algorithms",
            "3. Introducing improvements that enhance performance",
            "4. Maintaining robustness while improving efficiency",
            "",
            cls.build_technical_requirements_section(problem_config),
            "",
            cls.AVAILABLE_LIBRARIES,
            "",
            cls.get_json_format_instructions(problem_config.function_name, operator_type="combine")
        ]
        return "\n".join(sections)
    
    @classmethod
    def build_diverge_prompt(cls, problem_config: ProblemConfig, references: List[CandidateAlgorithm]) -> str:
        """Build complete user prompt for diverge operator
        
        This operator encourages exploration by asking the LLM to create algorithms
        that are fundamentally different from the provided references.
        
        Note: Diverge EXCLUDES example because reference codes serve as reference.
        
        Args:
            problem_config: Problem configuration
            references: List of reference algorithms (used as reference for what NOT to do)
        """
        context = cls.build_combine_context(references)
        
        sections = [
            f"We have {context['num_references']} different algorithms for the following problem.",
            "",
            cls.build_problem_description_section(problem_config, include_example=False),
            "",
            f"Your task is to design a NEW algorithm that takes a COMPLETELY DIFFERENT approach from these algorithms, which are listed below.",
            "",
            context['references_info'],
            "",
            "Your goals in designing a NEW algorithm are:",
            "1. Use fundamentally different algorithmic paradigms and techniques",
            "2. Avoid replicating the strategies, patterns, and methods used in the reference algorithms",
            "3. Introduce novel heuristics, search strategies, or problem-solving approaches",
            "4. Think creatively about alternative algorithmic approaches and methodologies",
            "",
            "IMPORTANT:",
            "- The reference algorithms above show what has already been explored",
            "- Your goal is to explore NEW directions, not to combine or refine these approaches",
            "- Be creative and consider unconventional methods that have not been tried",
            "- Still ensure your algorithm is correct, efficient, and follows all technical requirements",
            "",
            cls.build_technical_requirements_section(problem_config),
            "",
            cls.AVAILABLE_LIBRARIES,
            "",
            cls.get_json_format_instructions(problem_config.function_name, operator_type="diverge"),
            "",
            problem_config.approach_guidance
        ]
        
        return "\n".join(sections)
    
    @classmethod
    def format_candidate_info(
        cls,
        candidate: CandidateAlgorithm,
        heading: str = "REFERENCE ALGORITHM",
    ) -> str:
        """Format information about a single candidate for single-reference operator prompts.

        Refinement operators (improve/tune/simplify) only run on working
        algorithms drawn from the archive. Repair runs on the just-failed
        candidate, but the repair prompt provides explicit error context via
        ``error_info`` — no status field is needed in either case.

        Args:
            candidate: The candidate to format
            heading: Heading used to identify the candidate in the prompt
        """
        info_lines = [
            f"{heading}:",
            f"Name: {cls.escape_template_braces(candidate.algorithm_name)}",
            f"Description: {cls.escape_template_braces(candidate.description)}",
        ]

        # Add code with escaped braces to prevent LangChain template interpretation
        escaped_code = cls.escape_template_braces(candidate.python_code)
        info_lines.append(f"Code:\n{escaped_code}\n")
        
        return "\n".join(info_lines)
    
    @classmethod
    def build_improve_prompt(cls, problem_config: ProblemConfig, candidate: CandidateAlgorithm) -> str:
        """Build complete user prompt for improve operator
        
        This operator aims to enhance the algorithm's performance while keeping its core approach.
        
        Note: Improve EXCLUDES example because current code is the example to improve.
        
        Args:
            problem_config: Problem configuration
            candidate: The candidate to improve
        """
        candidate_info = cls.format_candidate_info(candidate)
        
        sections = [
            "We have an algorithm for the following problem.",
            "",
            cls.build_problem_description_section(problem_config, include_example=False),
            "",
            "Your task is to IMPROVE the algorithm shown below while maintaining its core approach and strategy.",
            "",
            candidate_info,
            "",
            "Your goals in creating an IMPROVED version are:",
            "1. Keep the fundamental approach and strategy intact",
            "2. Enhance the algorithm's performance and solution quality",
            "3. Improve efficiency, convergence speed, or solution refinement",
            "4. Fix any potential issues or weaknesses in the current implementation",
            "",
            "IMPORTANT:",
            "- Focus on making it BETTER, not fundamentally different",
            "- Improvements can include: better data structures, smarter heuristics, more efficient operations, refined algorithmic components",
            "- Ensure the improved version is still correct and follows all technical requirements",            
            "",
            cls.build_technical_requirements_section(problem_config),
            "",
            cls.AVAILABLE_LIBRARIES,
            "",
            cls.get_json_format_instructions(problem_config.function_name, operator_type="improve")
        ]
        return "\n".join(sections)
    
    @classmethod
    def build_tune_prompt(cls, problem_config: ProblemConfig, candidate: CandidateAlgorithm) -> str:
        """Build complete user prompt for tune operator
        
        This operator optimizes parameter settings without changing the algorithm structure.
        
        Note: Tune EXCLUDES example because current code is the example to tune.
        
        Args:
            problem_config: Problem configuration
            candidate: The candidate to tune
        """
        candidate_info = cls.format_candidate_info(candidate)
        
        sections = [
            "We have an algorithm for the following problem.",
            "",
            cls.build_problem_description_section(problem_config, include_example=False),
            "",
            "Your task is to OPTIMIZE THE PARAMETERS of the algorithm shown below WITHOUT changing its logic or structure.",
            "",
            candidate_info,
            "",
            "Your goals in creating a PARAMETER-TUNED version are:",
            "1. Keep the algorithm's logic, structure, and flow EXACTLY the same",
            "2. ONLY adjust numerical parameter values (e.g., iteration counts, thresholds, probabilities, weights, temperature values, set sizes)",
            "3. Optimize parameter settings for better performance",
            "",
            cls.build_technical_requirements_section(problem_config),
            "",
            cls.AVAILABLE_LIBRARIES,
            "",
            cls.get_json_format_instructions(problem_config.function_name, operator_type="tune")
        ]
        return "\n".join(sections)
    
    @classmethod
    def build_simplify_prompt(cls, problem_config: ProblemConfig, candidate: CandidateAlgorithm) -> str:
        """Build complete user prompt for simplify operator
        
        This operator removes redundancies without sacrificing performance.
        
        Note: Simplify EXCLUDES example because current code is the example to simplify.
        
        Args:
            problem_config: Problem configuration
            candidate: The candidate to simplify
        """
        candidate_info = cls.format_candidate_info(candidate)
        
        sections = [
            "We have an algorithm for the following problem.",
            "",
            cls.build_problem_description_section(problem_config, include_example=False),
            "",
            "Your task is to SIMPLIFY the algorithm shown below by removing redundancies WITHOUT sacrificing performance.",
            "",
            candidate_info,
            "",
            "Your goals in creating a SIMPLIFIED version are:",
            "1. Remove redundant code, unnecessary computations, or duplicate operations",
            "2. Simplify overly complex logic that does not contribute to solution quality or performance",
            "3. Make the code cleaner and more elegant",
            "",
            "IMPORTANT:",
            "- Safe to remove: unused variables, duplicate calculations, unnecessary intermediate steps, overly verbose code",
            "- Unsafe to remove: core algorithmic components, important heuristics, performance-critical operations",
            "",
            cls.build_technical_requirements_section(problem_config),
            "",
            cls.AVAILABLE_LIBRARIES,
            "",
            cls.get_json_format_instructions(problem_config.function_name, operator_type="simplify")
        ]
        return "\n".join(sections)
    
    @classmethod
    def build_repair_prompt(cls, problem_config: ProblemConfig, candidate: CandidateAlgorithm, 
                                      error_info: Dict[str, Any]) -> str:
        """Build complete user prompt for repair operator
        
        This operator is specifically designed to fix failed algorithms by addressing
        the specific failure reason (timeout, runtime error, or template violation).
        
        Note: Repair EXCLUDES example because current failed code is what needs fixing.
        
        Args:
            problem_config: Problem configuration
            candidate: The failed candidate to repair
            error_info: Dictionary containing error details (error, traceback, timeout, etc.)
        """
        candidate_info = cls.format_candidate_info(candidate, heading="FAILED ALGORITHM")
        
        # Determine failure type and create specific guidance
        error_msg = error_info.get("error", "Unknown error")
        traceback_msg = error_info.get("traceback", "")
        
        # Check for partial failure (new strict all-or-nothing policy)
        is_partial_failure = candidate.is_partial_failure if hasattr(candidate, 'is_partial_failure') else False
        total_attempted = candidate.total_instances_attempted if hasattr(candidate, 'total_instances_attempted') else None
        failed_count = candidate.failed_instances_count if hasattr(candidate, 'failed_instances_count') else None
        
        # Detect failure type
        is_timeout = "timeout" in error_msg.lower() or "timeouterror" in error_msg.lower()
        
        # Detect constraint violations (these are NOT runtime errors - the code runs but produces invalid solutions)
        # These are typically raised by validation functions in evaluators when checking:
        # - Capacity constraints (bins, vehicles exceed limits)
        # - Completeness (missing items/customers/jobs)
        # - Uniqueness (duplicates, items appearing multiple times)
        # - Permutation validity (not a valid permutation)
        # - Feasibility (invalid indices, out of range)
        constraint_keywords = [
            # Capacity and resource constraints
            "exceeds capacity", "capacity constraint", "over capacity",
            # Completeness constraints
            "not all customers visited", "not all items packed", "missing jobs", "missing items", "missing customers",
            # Uniqueness constraints  
            "visited multiple times", "appears in multiple bins", "duplicate", "appears multiple times",
            # Permutation/sequence constraints
            "not a valid permutation", "job sequence length", "invalid permutation", "sequence length",
            # General validity
            "constraint violation", "invalid solution", "feasibility", "infeasible",
            "out of range", "invalid index", "invalid customer", "invalid item"
        ]
        is_constraint_violation = any(keyword in error_msg.lower() for keyword in constraint_keywords)
        
        # Runtime errors are coding bugs (not constraint violations)
        # These include: IndexError, TypeError, AttributeError, NameError, KeyError, etc.
        is_runtime_error = (any(err in error_msg for err in ["Error:", "Exception:", "Traceback"]) 
                           and not is_constraint_violation and not is_timeout)
        
        # Detect memory limit failure
        is_memory_limit = error_info.get("is_memory_limit", False) or "memoryerror" in error_msg.lower()
        memory_limit_mb = error_info.get("memory_limit_mb", 0)
        
        if is_memory_limit:
            # MEMORY LIMIT EXCEEDED
            limit_info = f" of {memory_limit_mb} MB" if memory_limit_mb > 0 else ""
            failure_guidance = f"""FAILURE REASON: MEMORY LIMIT EXCEEDED

The algorithm was terminated because it exceeded the per-process memory limit{limit_info}.
This means the algorithm allocates too much memory; likely creating very large data structures, 
matrices, or keeping unnecessary data in memory.

Your task: DRASTICALLY REDUCE MEMORY USAGE

Common causes of excessive memory:

1. Large matrices/arrays: Creating NxN distance matrices, adjacency matrices, or 3D+ arrays
   - Fix: Compute distances on-the-fly instead of pre-computing full matrices
   - Fix: Use sparse representations if most values are zero

2. Exponential data structures: Storing all permutations, subsets, or combinations
   - Fix: Use iterative/streaming approaches instead of generating all at once
   - Fix: Use generators instead of lists for large sequences

3. Unbounded growth: Lists, dicts, or sets that grow without limit during iteration
   - Fix: Add size caps, prune periodically, or use fixed-size buffers
   - Fix: Use deque(maxlen=N) instead of unbounded lists

4. Redundant copies: Deep copying large structures unnecessarily
   - Fix: Use in-place operations or shallow copies where safe

5. Recursive algorithms: Deep recursion with large stack frames
   - Fix: Convert to iterative approach with explicit stack

IMPORTANT: Optimize the EXISTING algorithm to use memory efficiently. Avoid pre-computing or materializing large data structures when values can be computed on-the-fly. Release references to large objects as soon as they are no longer needed."""

        elif is_partial_failure and total_attempted and failed_count:
            # PARTIAL FAILURE: Algorithm works on some instances but fails on others
            success_count = total_attempted - failed_count
            # Include traceback if available for better debugging context
            traceback_section = ""
            if traceback_msg:
                traceback_section = f"""

Error on failing instances:
{error_msg}

Traceback (from one of the failing instances):
```
{traceback_msg}
```
"""
            else:
                traceback_section = f"""

Error on failing instances:
{error_msg}
"""
            failure_guidance = f"""FAILURE REASON: PARTIAL FAILURE (UNRELIABLE ALGORITHM)

The algorithm succeeded on {success_count} out of {total_attempted} instances but FAILED on {failed_count} instances.
{traceback_section}
IMPORTANT: This framework uses a STRICT ALL-OR-NOTHING POLICY for reliability:
- An algorithm that "usually works" is NOT acceptable
- Partial failures indicate bugs, edge case issues, or robustness problems
- The algorithm must pass ALL instances to be considered working

Your task: FIX RELIABILITY ISSUES
- The algorithm has a sound core approach (it works on some instances)
- However, it has bugs or edge case issues that cause failures on other instances

Common issues causing partial failures:
1. Edge cases not handled (empty inputs, single elements, boundary conditions)
2. Index out of bounds errors for certain input sizes (check: `if i < len(list)` before accessing)
3. Empty list access (check: `if len(list) > 0` before list[0] or list.pop())
4. Division by zero or numerical instability
5. Incorrect assumptions about input properties
6. Missing validation or error handling
7. Logic errors that only trigger on specific input patterns

Debugging approach:
- The algorithm works on {success_count} instances, so the core logic is sound
- Focus on what makes the {failed_count} failing instances different
- Add robust input validation and bounds checking
- Handle edge cases explicitly
- Test with extreme cases (smallest/largest inputs, empty sets, single elements)
- Ensure all array accesses are within bounds
- Check for division by zero and numerical edge cases"""

        elif is_timeout:
            # Timeout/Complexity issue
            failure_guidance = """FAILURE REASON: TIMEOUT / EXCESSIVE COMPLEXITY

The algorithm exceeded the time limit during execution. This indicates the algorithm is too slow or complex.

Your task: REDUCE COMPLEXITY

Aggressively optimize to reduce execution time:
- Remove nested loops or reduce iteration counts
- Use more efficient data structures
- Eliminate redundant computations or expensive operations
- Reduce search space or add early termination conditions
- Cache frequently computed values to avoid re-computation

IMPORTANT: Optimize the EXISTING approach - do not fundamentally change the algorithmic paradigm."""

        elif is_constraint_violation:
            # Constraint violation - algorithm runs but produces invalid solutions
            failure_guidance = f"""FAILURE REASON: CONSTRAINT VIOLATION

The algorithm executed successfully but produced an INVALID SOLUTION that violates problem constraints:
{error_msg}

IMPORTANT: This is NOT a coding bug - the code runs without crashing. The problem is that the algorithm's 
logic produces solutions that do not satisfy the problem's requirements.

Your task: FIX THE ALGORITHM LOGIC
- The code executes correctly, but the algorithm strategy produces invalid solutions
- Review the problem constraints section carefully - the solution violates at least one constraint
- Common types of constraint violations:
  * Capacity/Resource constraints: Solutions exceed available capacity or resources
  * Completeness constraints: Not all required elements are included in the solution
  * Uniqueness constraints: Elements appear multiple times or are duplicated
  * Permutation constraints: Solution is not a valid permutation when required
  * Range/Validity constraints: Indices or values are out of valid range
  * Structural constraints: Solution format or structure doesn't match requirements

Debugging approach:
1. Identify which constraint is violated from the error message
2. Review the algorithm's logic for building/modifying the solution
3. Add validation WITHIN the algorithm to verify constraints during construction"""

        elif is_runtime_error:
            # Runtime error (IndexError, ValueError, etc.)
            # Include traceback if available for better debugging context
            traceback_section = ""
            if traceback_msg:
                traceback_section = f"""

Full traceback (with line numbers):
```
{traceback_msg}
```
"""
            failure_guidance = f"""FAILURE REASON: RUNTIME ERROR

The algorithm crashed during execution with the following error:
{error_msg}
{traceback_section}
Your task: FIX THE BUG
- Carefully analyze the error message and traceback to identify the EXACT line causing the error
- Common issues to check:
  * Index out of bounds (accessing invalid array indices - e.g., accessing list[i] when i >= len(list))
  * Empty list access (e.g., list[0] when list is empty, or list.pop() on empty list)
  * Type errors (wrong data types in operations)
  * Division by zero or invalid mathematical operations
  * Incorrect variable initialization or None values
  * Logic errors in conditionals or loops

- Fix the specific bug causing the failure
- Add proper bounds checking and input validation (check list length before accessing)
- Handle edge cases (empty inputs, single elements, etc.)
- Ensure all variables are properly initialized before use
- Add defensive checks: `if len(list) > 0` before accessing, `if i < len(list)` before indexing"""

        else:
            # Template/signature violation or other framework error
            failure_guidance = f"""FAILURE REASON: FRAMEWORK VIOLATION OR TEMPLATE ERROR

The algorithm failed validation with the following issue:
{error_msg}

Your task: FIX STRUCTURE AND REQUIREMENTS
- Ensure the function signature EXACTLY matches requirements
- Return the correct data type as specified
- Follow all technical constraints and requirements
- Check that all framework requirements are met

Common issues:
- Wrong function name or parameters
- Incorrect return type (should return {problem_config.output_description})
- Missing required function
- Violating problem constraints

IMPORTANT: The algorithm must strictly follow the technical requirements."""
        
        sections = [
            "We have a FAILED algorithm for the following problem.",
            "",
            cls.build_problem_description_section(problem_config, include_example=False),
            "",
            "Your task is to REPAIR this failed algorithm by addressing the specific failure.",
            "",
            candidate_info,
            "",
            failure_guidance,
            "",
            cls.build_technical_requirements_section(problem_config),
            "",
            cls.AVAILABLE_LIBRARIES,
            "",
            cls.get_json_format_instructions(problem_config.function_name, operator_type="repair")
        ]
        return "\n".join(sections)


# ============================================================================
# GENERATED ALGORITHM DISPLAY HELPER
# ============================================================================

def print_generated_algorithm(algo: AlgorithmResponse, operator_type: str = "GENERATED"):
    """Print generated algorithm details (name, description, and code)
    
    This function displays the LLM's output when an algorithm is successfully generated.
    Used when show_generated_algorithms=True.
    
    Args:
        algo: The AlgorithmResponse object from LLM
        operator_type: Type of operator that generated this algorithm (for display header)
    """
    print("\n" + "=" * 100)
    print(f"{operator_type.upper()} ALGORITHM OUTPUT")
    print("=" * 100)
    print(f"Name: {algo.algorithm_name}")
    print("\n" + "-" * 100)
    print("Description:")
    print("-" * 100)
    print(algo.description)
    print("\n" + "-" * 100)
    print("Code:")
    print("-" * 100)
    print(algo.python_code)
    print("=" * 100 + "\n")
