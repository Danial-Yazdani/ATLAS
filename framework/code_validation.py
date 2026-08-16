# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

"""
Code Validation for ATLAS
==========================

Checks that LLM-generated algorithms contain the required problem-specific entry
point before evaluation. This is a compatibility check, not code sanitization or
a security sandbox; generated code must be treated as untrusted.
"""

from .problem_definitions import PROBLEM_REGISTRY


# ============================================================================
# SIGNATURE VALIDATION
# ============================================================================


def validate_code(code_str: str, problem_type: str) -> str:
    """Validate that generated code contains the required function for the problem type"""
    code = code_str.strip()

    if problem_type not in PROBLEM_REGISTRY:
        raise ValueError(f"Unknown problem type: {problem_type}")
    function_name = PROBLEM_REGISTRY[problem_type].function_name

    if f"def {function_name}" not in code:
        raise ValueError(f"No '{function_name}' function found")

    return code
