# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

"""
Constants for ATLAS
====================

Shared constants and default values used across the ATLAS framework.
"""

import os

# ============================================================================
# ERROR HANDLING CONSTANTS
# ============================================================================

# Maximum length for error messages in logs to prevent excessive output
MAX_ERROR_MSG_LENGTH = 200

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

# Default model from environment (can be overridden in ATLAS_config)
DEFAULT_MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-5-mini")
DEFAULT_CHILD_SEED = os.getenv("CHILD_RANDOM_SEED")
DEFAULT_CHILD_SEED = int(DEFAULT_CHILD_SEED) if (DEFAULT_CHILD_SEED and DEFAULT_CHILD_SEED.isdigit()) else None

# Single fixed LLM sampling temperature used for all framework LLM calls.
LLM_TEMPERATURE = 1.0

# ============================================================================
# ENVIRONMENT CONFIGURATION
# ============================================================================

# Limit BLAS threads in child processes to avoid oversubscription
# These should be set early in the process
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

# ============================================================================
# PERSONA SYSTEM
# ============================================================================

# Default persona used as the LLM system message prefix.
DEFAULT_PERSONA = "You are an expert computer scientist specializing in algorithm design for combinatorial optimization problems."
