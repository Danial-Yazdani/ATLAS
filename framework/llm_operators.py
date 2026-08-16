# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

"""
LLM Operators for ATLAS
========================

Implements all LLM-driven operators used in ATLAS's three-layer search:
- Creation:    create_algorithm
- Synthesis:   combine_algorithms, diverge_algorithms
- Refinement:  improve_algorithm, tune_algorithm, simplify_algorithm
- Recovery:    repair_algorithm
"""

from datetime import datetime, timezone
import hashlib
import json
import os
import re
import time
import uuid
from typing import Callable, List, Dict, Any, Tuple, Optional, Union, TYPE_CHECKING
from langchain_openai import ChatOpenAI, AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# Anthropic support (lazy import to avoid dependency if not used)
try:
    from langchain_anthropic import ChatAnthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    ChatAnthropic = None  # type: ignore[assignment,misc]

if TYPE_CHECKING:
    from langchain_anthropic import ChatAnthropic as _ChatAnthropicType

from .core_models import CandidateAlgorithm, AlgorithmResponse
from .problem_definitions import PROBLEM_REGISTRY
from .constants import DEFAULT_MODEL_NAME, LLM_TEMPERATURE
from .prompt_system import PromptBuilder, print_generated_algorithm


# ============================================================================
# MODEL CAPABILITIES AND OUTPUT-TOKEN LIMITS
# ============================================================================
# Only the canonical GPT-5 reasoning models below have a repository-defined
# default output limit. Other models use the provider/model default unless the
# user explicitly configures ``max_output_tokens``. This avoids sending a limit
# inferred from a broad name prefix to a model that does not support it (for
# example, gpt-5-chat-latest is not the same capability profile as gpt-5-mini).
GPT5_MAX_OUTPUT_TOKENS = 128000

MODEL_FAMILIES = {
    "gpt5_reasoning",
    "openai_chat",
    "openai_compatible",
    "claude_standard",
    "claude_manual_thinking",
    "claude_adaptive_thinking",
    "claude_adaptive_summarized",
}

_GPT5_REASONING_MODEL_RE = re.compile(
    r"^gpt-5(?:-mini|-nano)?(?:-\d{4}-\d{2}-\d{2})?$",
    re.IGNORECASE,
)
_OPENAI_CHAT_MODEL_RE = re.compile(
    r"^(?:"
    r"gpt-(?:4(?:\.\d+)?|4o)(?:-(?:mini|nano|turbo))?"
    r"|gpt-5-chat-latest"
    r"|chatgpt-4o-latest"
    r"|o[1-4](?:-(?:mini|pro))?"
    r"|computer-use-preview"
    r")(?:-\d{4}-\d{2}-\d{2})?$",
    re.IGNORECASE,
)
_CANONICAL_CLAUDE_MODEL_RE = re.compile(
    r"^claude-(?:"
    r"(?:opus|sonnet|haiku)-\d+(?:-\d{1,2})?(?:-\d{8})?"
    r"|\d+(?:-\d{1,2})?-(?:opus|sonnet|haiku)(?:-\d{8})?"
    r")$",
    re.IGNORECASE,
)
_CLAUDE_NEW_STYLE_VERSION_RE = re.compile(
    r"^claude-(?:opus|sonnet|haiku)-(\d+)(?:-(\d{1,2}))?(?:-\d{8})?$",
    re.IGNORECASE,
)
_CLAUDE_OLD_STYLE_VERSION_RE = re.compile(
    r"^claude-(\d+)(?:-(\d{1,2}))?-(?:opus|sonnet|haiku)(?:-\d{8})?$",
    re.IGNORECASE,
)

# Extended-thinking budgets for Claude, indexed by ``reasoning_effort``.  Only
# used when reasoning summaries are explicitly requested (see
# ``log_reasoning_summary``); Anthropic requires budget_tokens >= 1024 and
# max_tokens > budget_tokens.
ANTHROPIC_THINKING_BUDGETS = {
    "minimal": 1024,
    "low": 2048,
    "medium": 4096,
    "high": 8192,
}
ANTHROPIC_THINKING_DEFAULT_BUDGET = 2048
# Headroom for the visible answer on top of the thinking budget.
ANTHROPIC_THINKING_ANSWER_TOKENS = 8192


def _is_gpt5_model(model: str) -> bool:
    """Return whether ``model`` is a canonical GPT-5 reasoning model.

    This intentionally does not use ``startswith('gpt-5')``: similarly named
    chat models can have different capabilities and output limits.
    """
    return bool(_GPT5_REASONING_MODEL_RE.fullmatch((model or "").strip()))


def _infer_openai_family(model: str) -> Optional[str]:
    """Infer a family only from an exact canonical OpenAI model name."""
    normalized = (model or "").strip()
    if _is_gpt5_model(normalized):
        return "gpt5_reasoning"
    if _OPENAI_CHAT_MODEL_RE.fullmatch(normalized):
        return "openai_chat"
    return None


def _azure_deployment_name_is_informative(api_provider: str, model: str) -> bool:
    """Return whether an Azure deployment name exposes its underlying family."""
    if api_provider == "azure_anthropic":
        return bool(_CANONICAL_CLAUDE_MODEL_RE.fullmatch((model or "").strip()))
    if api_provider == "azure":
        return _infer_openai_family(model) is not None
    return True


def _infer_claude_family(model: str) -> str:
    """Infer a conservative Claude capability profile from a canonical name."""
    normalized = (model or "").lower().replace(".", "-")
    version_match = (
        _CLAUDE_NEW_STYLE_VERSION_RE.fullmatch(normalized)
        or _CLAUDE_OLD_STYLE_VERSION_RE.fullmatch(normalized)
    )
    if version_match:
        major = int(version_match.group(1))
        minor = int(version_match.group(2) or 0)
        if major >= 5 or (major == 4 and minor >= 7):
            return "claude_adaptive_summarized"
        if major == 4 and minor == 6:
            return "claude_adaptive_thinking"
        # ATLAS combines thinking with native JSON-schema output, which is
        # available from Claude 4.5 onward. Older thinking-capable models stay
        # on the conservative standard profile because that combination is not
        # supported by the provider.
        if major == 4 and minor == 5:
            return "claude_manual_thinking"

    # Future generation-five family names may extend beyond the three current
    # Claude variants and therefore may not match the strict canonical-ID regex.
    generation_five = re.search(
        r"claude-(?:opus|sonnet|haiku|fable|mythos)-5(?:-|$)", normalized
    )
    if generation_five:
        return "claude_adaptive_summarized"
    return "claude_standard"


def _resolve_model_family(
    api_provider: str,
    model: str,
    model_family: Optional[str] = None,
) -> str:
    """Resolve and validate the capability family used for request settings."""
    provider = (api_provider or "").lower()
    allowed_providers = {
        "openai", "azure", "together", "anthropic", "azure_anthropic"
    }
    if provider not in allowed_providers:
        raise ValueError(
            f"Unsupported api_provider={api_provider!r}; expected one of "
            f"{sorted(allowed_providers)}"
        )

    if model_family is not None:
        if not isinstance(model_family, str) or not model_family.strip():
            raise ValueError("llm_model_family must be None or a non-empty string")
        family = model_family.strip().lower()
        if family not in MODEL_FAMILIES:
            raise ValueError(
                f"Unsupported llm_model_family={model_family!r}; expected one of "
                f"{sorted(MODEL_FAMILIES)}"
            )
        inferred_family: Optional[str] = None
        if provider in {"openai", "azure"}:
            inferred_family = _infer_openai_family(model)
        elif (
            provider in {"anthropic", "azure_anthropic"}
            and _CANONICAL_CLAUDE_MODEL_RE.fullmatch((model or "").strip())
        ):
            inferred_family = _infer_claude_family(model)
        if inferred_family is not None and family != inferred_family:
            raise ValueError(
                f"llm_model_family={family!r} conflicts with canonical model "
                f"name {model!r}, which identifies {inferred_family!r}"
            )
    elif provider in {"openai", "azure"}:
        family = _infer_openai_family(model) or "openai_chat"
    elif provider == "together":
        family = "openai_compatible"
    else:
        family = _infer_claude_family(model)

    allowed_families = {
        "openai": {"gpt5_reasoning", "openai_chat"},
        "azure": {"gpt5_reasoning", "openai_chat"},
        "together": {"openai_compatible"},
        "anthropic": {
            "claude_standard",
            "claude_manual_thinking",
            "claude_adaptive_thinking",
            "claude_adaptive_summarized",
        },
        "azure_anthropic": {
            "claude_standard",
            "claude_manual_thinking",
            "claude_adaptive_thinking",
            "claude_adaptive_summarized",
        },
    }
    if family not in allowed_families[provider]:
        raise ValueError(
            f"llm_model_family={family!r} is incompatible with "
            f"api_provider={provider!r}"
        )
    return family


def _resolve_max_output_tokens(
    requested: Optional[int],
    default: Optional[int] = None,
    ceiling: Optional[int] = None,
) -> Optional[int]:
    """Validate and resolve an output-token limit without silent coercion."""
    if requested is not None:
        if isinstance(requested, bool) or not isinstance(requested, int) or requested <= 0:
            raise ValueError("max_output_tokens must be None or a positive integer")
        if ceiling is not None and requested > ceiling:
            raise ValueError(
                f"max_output_tokens={requested:,} exceeds the supported maximum "
                f"of {ceiling:,} for this model family"
            )
        return requested
    return default


def resolve_llm_profile(
    api_provider: str,
    model: str,
    model_family: Optional[str] = None,
    max_output_tokens: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    log_reasoning_summary: bool = False,
) -> Dict[str, Any]:
    """Resolve the model family and effective request settings before a call."""
    provider = (api_provider or "").lower()
    family = _resolve_model_family(provider, model, model_family)

    if (
        provider in {"azure", "azure_anthropic"}
        and model_family is None
        and not _azure_deployment_name_is_informative(provider, model)
    ):
        raise ValueError(
            "Azure deployment names can be arbitrary. Set llm_model_family "
            "explicitly when the deployment name is not a canonical model name."
        )

    if log_reasoning_summary:
        supported = {
            "gpt5_reasoning",
            "claude_manual_thinking",
            "claude_adaptive_thinking",
            "claude_adaptive_summarized",
        }
        if family not in supported:
            raise ValueError(
                f"Reasoning diagnostics are not supported for model family {family!r}"
            )
        if family == "gpt5_reasoning" and reasoning_effort is None:
            raise ValueError(
                "log_reasoning_summary=True requires reasoning_effort for GPT-5"
            )

    if family == "gpt5_reasoning":
        effective_max = _resolve_max_output_tokens(
            max_output_tokens,
            default=GPT5_MAX_OUTPUT_TOKENS,
            ceiling=GPT5_MAX_OUTPUT_TOKENS,
        )
    else:
        effective_max = _resolve_max_output_tokens(max_output_tokens)

    if log_reasoning_summary and family == "claude_manual_thinking":
        budget = ANTHROPIC_THINKING_BUDGETS.get(
            (reasoning_effort or "").lower(), ANTHROPIC_THINKING_DEFAULT_BUDGET
        )
        if effective_max is None:
            effective_max = budget + ANTHROPIC_THINKING_ANSWER_TOKENS
        elif effective_max <= budget:
            raise ValueError(
                "Claude manual thinking requires max_output_tokens to be "
                "greater than its thinking budget"
            )

    return {
        "provider": provider,
        "model": model,
        "model_family": family,
        "requested_max_output_tokens": max_output_tokens,
        "effective_max_output_tokens": effective_max,
        "reasoning_effort": reasoning_effort,
        "reasoning_diagnostics": bool(log_reasoning_summary),
    }


def _anthropic_thinking_kwargs(
    log_reasoning_summary: bool,
    reasoning_effort: Optional[str],
    max_tokens: Optional[int],
    temperature: float,
    model: str,
    model_family: str = "claude_standard",
) -> Dict[str, Any]:
    """Build model-aware Claude request kwargs for diagnostic thinking."""
    if not log_reasoning_summary:
        kwargs: Dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        return kwargs

    if model_family in {
        "claude_adaptive_thinking", "claude_adaptive_summarized"
    }:
        effort = (reasoning_effort or "high").lower()
        if effort == "minimal":
            effort = "low"
        thinking = {"type": "adaptive"}
        if model_family == "claude_adaptive_summarized":
            thinking["display"] = "summarized"
        kwargs = {
            "thinking": thinking,
            "output_config": {"effort": effort},
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        print(
            f"    [Anthropic Adaptive Thinking] Diagnostic mode enabled: "
            f"effort={effort} (model={model})"
        )
        return kwargs

    if model_family != "claude_manual_thinking":
        raise ValueError(
            f"Reasoning diagnostics are not supported for Claude family "
            f"{model_family!r}"
        )

    budget = ANTHROPIC_THINKING_BUDGETS.get(
        (reasoning_effort or "").lower(), ANTHROPIC_THINKING_DEFAULT_BUDGET
    )
    if max_tokens is None or max_tokens <= budget:
        raise ValueError(
            "Claude manual thinking requires max_output_tokens greater than "
            "the thinking budget"
        )
    print(
        f"    [Anthropic Manual Thinking] Diagnostic mode enabled: "
        f"budget={budget} tokens, max_tokens={max_tokens} (model={model})"
    )
    return {
        "temperature": 1.0,
        "max_tokens": max_tokens,
        "thinking": {"type": "enabled", "budget_tokens": budget},
    }


# ============================================================================
# TOKEN USAGE TRACKING (OpenAI and Azure)
# ============================================================================

class TokenUsageTracker:
    """Global token usage tracker for OpenAI and Azure API calls.
    
    Tracks input (prompt) tokens and output (completion) tokens separately.
    Active when using OpenAI or Azure API providers.
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all token counters to zero."""
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.call_count = 0
        # Track last call tokens for per-operator display
        self.last_input_tokens = 0
        self.last_output_tokens = 0
        # Reasoning bookkeeping.  Reasoning tokens are already part of
        # output_tokens (the provider bills them as completion tokens); this is
        # a breakdown, not an additional total, and is never added to
        # total_tokens.
        self.reasoning_tokens = 0
        self.last_reasoning_tokens = None
        self.last_reasoning_summary = None

    def add_usage(self, input_tokens: int, output_tokens: int):
        """Add token usage from an API call."""
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += input_tokens + output_tokens
        self.call_count += 1
        # Store last call tokens
        self.last_input_tokens = input_tokens
        self.last_output_tokens = output_tokens

    def add_reasoning(self, reasoning_tokens: Optional[int], summary: Optional[str]):
        """Record the reasoning breakdown of the most recent API call.

        Safe to call with ``None`` for either field: providers that do not
        report reasoning tokens, or configurations that did not request a
        summary, simply leave the corresponding slot empty.

        Note: this stores *last-call* state.  It is only well defined because
        ATLAS issues LLM calls strictly sequentially (one operator at a time);
        it would need per-call plumbing under concurrent generation.
        """
        self.last_reasoning_tokens = reasoning_tokens
        self.last_reasoning_summary = summary
        if reasoning_tokens:
            self.reasoning_tokens += int(reasoning_tokens)

    def get_last_call_tokens(self) -> Tuple[int, int]:
        """Get token usage from the most recent API call.

        Returns:
            Tuple of (input_tokens, output_tokens) from last call
        """
        return (self.last_input_tokens, self.last_output_tokens)

    def get_last_reasoning(self) -> Tuple[Optional[int], Optional[str]]:
        """Get the reasoning breakdown of the most recent API call.

        Returns:
            Tuple of (reasoning_tokens, reasoning_summary); either element is
            None when the provider did not report it.
        """
        return (self.last_reasoning_tokens, self.last_reasoning_summary)

    def get_summary(self) -> Dict[str, int]:
        """Get token usage summary.

        ``reasoning_tokens`` is a subset of ``output_tokens``, reported
        separately for the reasoning-effort analysis.
        """
        return {
            'input_tokens': self.input_tokens,
            'output_tokens': self.output_tokens,
            'total_tokens': self.total_tokens,
            'call_count': self.call_count,
            'reasoning_tokens': self.reasoning_tokens
        }
    
    def print_summary(self, provider_name: str = "OpenAI/Azure"):
        """Print token usage summary to console."""
        if self.call_count > 0:
            print(f"\n{'='*80}")
            print(f"TOKEN USAGE SUMMARY ({provider_name})")
            print(f"{'='*80}")
            print(f"  Input Tokens:  {self.input_tokens:>12,}")
            print(f"  Output Tokens: {self.output_tokens:>12,}")
            if self.reasoning_tokens:
                print(f"    of which reasoning: {self.reasoning_tokens:>6,}")
            print(f"  Total Tokens:  {self.total_tokens:>12,}")
            print(f"  API Calls:     {self.call_count:>12,}")
            print(f"{'='*80}")


# Global token tracker instance
_token_tracker = TokenUsageTracker()


def get_token_tracker() -> TokenUsageTracker:
    """Get the global token usage tracker."""
    return _token_tracker


def reset_token_tracker():
    """Reset the global token usage tracker."""
    _token_tracker.reset()


# ============================================================================
# LLM CLIENT FACTORY
# ============================================================================

def create_llm_client(
    model: str,
    temperature: float,
    api_provider: str = "openai",
    use_priority: bool = False,
    max_output_tokens: Optional[int] = None,
    model_family: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    log_reasoning_summary: bool = False
) -> Union[ChatOpenAI, AzureChatOpenAI, "_ChatAnthropicType"]:
    """
    Create an LLM client based on the specified API provider.
    
    OpenAI and Together AI use the same ChatOpenAI class from langchain_openai,
    as Together AI provides an OpenAI-compatible API endpoint.
    Azure OpenAI uses AzureChatOpenAI from langchain_openai.
    Anthropic uses ChatAnthropic from langchain_anthropic.
    
    Args:
        model: Model name to use:
               - OpenAI: "gpt-5-mini", "gpt-5", "gpt-4.1-mini", "gpt-4o-mini", etc.
               - Azure: Deployment name (e.g., "gpt-5-mini" - must match Azure deployment)
               - Together: "meta-llama/Llama-4-Scout-17B-16E-Instruct", etc.
               - Anthropic: "claude-3-5-sonnet-20241022", "claude-3-5-haiku-20241022", etc.
               - Azure Anthropic: "claude-haiku-4-5", etc. (Azure Foundry deployment)
        temperature: Temperature parameter for generation (0.0 to 2.0)
                     Note: Ignored when reasoning_effort is active on GPT-5 models
        api_provider: API provider - "openai", "azure", "together", "anthropic", or "azure_anthropic"
        use_priority: Enable priority processing (OpenAI only, ignored for others including Azure)
        max_output_tokens: Optional positive output-token limit. ``None`` uses
                    128,000 for canonical GPT-5 reasoning models and otherwise
                    leaves the limit to the provider/model. Explicit values are
                    validated and never silently clamped.
        model_family: Optional explicit capability profile. This is required
                    for arbitrary Azure deployment aliases when reasoning
                    settings are used.
        reasoning_effort: Reasoning effort for GPT-5 models - "minimal", "low", "medium", "high", or None
                         When set AND model is GPT-5, uses OpenAI's Responses API with reasoning.
                         Applies to canonical GPT-5 models on OpenAI/Azure. In
                         Claude diagnostic mode it controls manual/adaptive
                         thinking depth; it is otherwise ignored for Claude.
        log_reasoning_summary: Enable provider-supported reasoning diagnostics.
                    This mode is for debugging/education only and must remain
                    disabled for every reported experiment.

    Returns:
        LLM client configured for the specified provider
    
    Raises:
        RuntimeError: If the required API key is not found in environment
        ImportError: If langchain-anthropic is not installed when using Anthropic
    
    Environment Variables Required:
        - OpenAI: OPENAI_API_KEY
        - Azure: AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, 
                 (optional) AZURE_OPENAI_API_VERSION (default: 2025-04-01-preview)
        - Together: TOGETHER_API_KEY
        - Anthropic: ANTHROPIC_API_KEY
        - Azure Anthropic: AZURE_ANTHROPIC_API_KEY, AZURE_ANTHROPIC_ENDPOINT
    """
    profile = resolve_llm_profile(
        api_provider=api_provider,
        model=model,
        model_family=model_family,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
        log_reasoning_summary=log_reasoning_summary,
    )
    provider = profile["provider"]
    family = profile["model_family"]
    resolved_max_tokens = profile["effective_max_output_tokens"]

    if provider == "together":
        # Together AI provider using OpenAI-compatible API
        # Note: reasoning_effort is not supported for Together AI (silently ignored)
        api_key = os.getenv("TOGETHER_API_KEY")
        if not api_key:
            raise RuntimeError("TOGETHER_API_KEY missing in environment (.env)")

        kwargs: Dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "api_key": api_key,
            "base_url": "https://api.together.xyz/v1",
            "timeout": 240.0,
            "max_retries": 3,
        }
        if resolved_max_tokens is not None:
            kwargs["max_tokens"] = resolved_max_tokens
        return ChatOpenAI(**kwargs)
    
    elif provider == "anthropic":
        # Anthropic Claude provider
        if not ANTHROPIC_AVAILABLE:
            raise ImportError(
                "langchain-anthropic is required for Anthropic support. "
                "Install with: pip install langchain-anthropic"
            )
        
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY missing in environment (.env)")

        kwargs = {
            "model": model,
            "api_key": api_key,
            "timeout": 240.0,
            "max_retries": 3,
        }
        kwargs.update(_anthropic_thinking_kwargs(
            log_reasoning_summary,
            reasoning_effort,
            resolved_max_tokens,
            temperature,
            model,
            family,
        ))

        return ChatAnthropic(**kwargs)
    
    elif provider == "azure_anthropic":
        # Azure Anthropic Foundry provider (Claude models deployed on Azure)
        # Uses ChatAnthropic with Azure Foundry endpoint
        if not ANTHROPIC_AVAILABLE:
            raise ImportError(
                "langchain-anthropic is required for Azure Anthropic support. "
                "Install with: pip install langchain-anthropic"
            )
        
        api_key = os.getenv("AZURE_ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("AZURE_ANTHROPIC_API_KEY missing in environment (.env)")
        
        endpoint = os.getenv("AZURE_ANTHROPIC_ENDPOINT")
        if not endpoint:
            raise RuntimeError("AZURE_ANTHROPIC_ENDPOINT missing in environment (.env)")

        kwargs = {
            "model": model,
            "anthropic_api_key": api_key,
            "anthropic_api_url": endpoint,
            "timeout": 240.0,
            "max_retries": 3,
        }
        kwargs.update(_anthropic_thinking_kwargs(
            log_reasoning_summary,
            reasoning_effort,
            resolved_max_tokens,
            temperature,
            model,
            family,
        ))

        return ChatAnthropic(**kwargs)
    
    elif provider == "azure":
        # Azure OpenAI provider
        # Note: Azure OpenAI uses deployment names, not model names
        # Note: Priority tier (service_tier) is not available for Azure
        # Note: GPT-5 models on Azure only support temperature=1 (default), so we don't set it
        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("AZURE_OPENAI_API_KEY missing in environment (.env)")
        
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        if not endpoint:
            raise RuntimeError("AZURE_OPENAI_ENDPOINT missing in environment (.env)")
        
        # Azure API version - use environment variable or default
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview")
        
        # GPT-5 models on Azure require special handling:
        # - Use max_completion_tokens instead of max_tokens
        # - Don't set temperature (only default value 1.0 is supported)
        # - Support reasoning_effort for GPT-5 reasoning models
        is_gpt5_model = family == "gpt5_reasoning"

        if is_gpt5_model:
            # GPT-5: Use max_completion_tokens, skip temperature (only 1.0 supported)
            if temperature != 1.0:
                print(f"    [Azure GPT-5] Temperature {temperature} ignored - only default (1.0) is supported")

            # Build kwargs for AzureChatOpenAI.
            # langchain_openai renames max_completion_tokens to max_output_tokens
            # when it routes the call through the Responses API, which it does
            # automatically as soon as ``reasoning`` is set.
            kwargs = {
                "azure_deployment": model,
                "azure_endpoint": endpoint,
                "api_key": api_key,
                "api_version": api_version,
                "timeout": 240.0,
                "max_retries": 3,
            }
            if resolved_max_tokens is not None:
                kwargs["max_completion_tokens"] = resolved_max_tokens

            # Add reasoning configuration for GPT-5 models
            if reasoning_effort is not None:
                kwargs["reasoning"] = {"effort": reasoning_effort}
                if log_reasoning_summary:
                    kwargs["reasoning"]["summary"] = "auto"
                    kwargs["output_version"] = "responses/v1"
                    print(f"    [Azure Reasoning Summary] Enabled (model={model})")
                print(f"    [Azure Reasoning Mode] Enabled: effort={reasoning_effort} (model={model})")
            return AzureChatOpenAI(**kwargs)
        else:
            # Non-GPT-5 models: Use temperature and max_tokens
            kwargs = {
                "azure_deployment": model,
                "azure_endpoint": endpoint,
                "api_key": api_key,
                "api_version": api_version,
                "temperature": temperature,
                "timeout": 240.0,
                "max_retries": 3,
            }
            if resolved_max_tokens is not None:
                kwargs["max_tokens"] = resolved_max_tokens
            return AzureChatOpenAI(**kwargs)
    
    else:  # OpenAI (all other providers were rejected by resolve_llm_profile)
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY missing in environment (.env)")
        
        # Add reasoning configuration ONLY for GPT-5 reasoning models
        # GPT-5 models: gpt-5, gpt-5-mini, gpt-5-nano (and potential future variants)
        # Non-reasoning models (gpt-4.1, gpt-4o, etc.) silently ignore reasoning_effort
        is_gpt5_model = family == "gpt5_reasoning"

        # Build kwargs for ChatOpenAI.  langchain_openai renames max_tokens to
        # max_output_tokens when the call is routed through the Responses API,
        # which happens automatically as soon as ``reasoning`` is set.
        kwargs = {
            "model": model,
            "timeout": 240.0,
            "max_retries": 3,
        }
        if resolved_max_tokens is not None:
            kwargs["max_tokens"] = resolved_max_tokens

        if reasoning_effort is not None and is_gpt5_model:
            # Reasoning models use the Responses API with reasoning parameter
            # Valid values: "minimal", "low", "medium", "high"
            # Temperature is controlled by reasoning effort, not explicitly set
            kwargs["reasoning"] = {"effort": reasoning_effort}
            if log_reasoning_summary:
                kwargs["reasoning"]["summary"] = "auto"
                kwargs["output_version"] = "responses/v1"
                print(f"    [Reasoning Summary] Enabled (model={model})")
            print(f"    [Reasoning Mode] Enabled: effort={reasoning_effort} (model={model})")
            # Note: When reasoning is set, temperature is ignored by the API
        else:
            # Standard chat completion mode - use temperature
            # (also used when reasoning_effort is set but model is not GPT-5)
            kwargs["temperature"] = temperature
            if reasoning_effort is not None and not is_gpt5_model:
                print(f"    [Reasoning Mode] Ignored: {model} is not a GPT-5 model (using temp={temperature})")
        
        # Add priority tier if enabled
        if use_priority:
            kwargs["service_tier"] = "priority"
        
        return ChatOpenAI(**kwargs)


def _extract_reasoning(raw_response) -> Dict[str, Any]:
    """Pull the reasoning token count and summary text out of a raw AIMessage.

    Every branch is defensive: a provider that reports nothing simply yields
    ``None`` for both fields and leaves the rest of ATLAS unaffected.

    Returns:
        Dict with keys ``reasoning_tokens`` (int or None) and ``summary``
        (str or None).
    """
    out: Dict[str, Any] = {
        "summary": None,
        "reasoning_tokens": None,
        "kind": None,
    }
    if raw_response is None:
        return out

    # 1) Reasoning token count.  Available on reasoning models even when no
    #    summary was requested; nested under completion_tokens_details.
    usage = getattr(raw_response, "usage_metadata", None) or {}
    if isinstance(usage, dict):
        details = usage.get("output_token_details") or {}
        if isinstance(details, dict):
            for key in ("reasoning", "priority_reasoning", "flex_reasoning"):
                if details.get(key) is None:
                    continue
                try:
                    out["reasoning_tokens"] = int(details[key])
                except (TypeError, ValueError):
                    pass
                break

    parts: List[str] = []
    content = getattr(raw_response, "content", None)
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            # 2a) OpenAI / Azure GPT-5: a "reasoning" block carrying a list of
            #     model-written summary items.
            if block_type == "reasoning":
                out["kind"] = "openai_summary"
                for item in block.get("summary") or []:
                    text = item.get("text") if isinstance(item, dict) else None
                    if text:
                        parts.append(text)
            # 2b) Anthropic extended thinking: a "thinking" block carrying the
            #     text directly.  Redacted blocks are encrypted and unreadable.
            elif block_type == "thinking":
                out["kind"] = "anthropic_thinking"
                text = block.get("thinking")
                if text:
                    parts.append(text)
            elif block_type == "redacted_thinking":
                out["kind"] = "anthropic_redacted_thinking"

    # 3) Fallback: some providers place the reasoning under additional_kwargs.
    if not parts:
        extra = getattr(raw_response, "additional_kwargs", None) or {}
        block = extra.get("reasoning")
        if isinstance(block, dict):
            out["kind"] = "openai_summary"
            parts = [
                item.get("text") for item in (block.get("summary") or [])
                if isinstance(item, dict) and item.get("text")
            ]

    if parts:
        out["summary"] = "\n\n".join(parts)
    return out


def _extract_token_usage(raw_response) -> Dict[str, Optional[int]]:
    """Extract input/output tokens while preserving unknown versus zero."""
    result: Dict[str, Optional[int]] = {
        "input_tokens": None,
        "output_tokens": None,
    }
    if raw_response is None:
        return result

    usage_meta = getattr(raw_response, "usage_metadata", None)
    if usage_meta:
        if isinstance(usage_meta, dict):
            input_value = usage_meta.get("input_tokens")
            output_value = usage_meta.get("output_tokens")
        else:
            input_value = getattr(usage_meta, "input_tokens", None)
            output_value = getattr(usage_meta, "output_tokens", None)
        if input_value is not None:
            result["input_tokens"] = int(input_value)
        if output_value is not None:
            result["output_tokens"] = int(output_value)

    if result["input_tokens"] is None and result["output_tokens"] is None:
        metadata = getattr(raw_response, "response_metadata", None) or {}
        if isinstance(metadata, dict):
            usage = metadata.get("token_usage") or metadata.get("usage") or {}
            if isinstance(usage, dict):
                input_value = usage.get("prompt_tokens", usage.get("input_tokens"))
                output_value = usage.get(
                    "completion_tokens", usage.get("output_tokens")
                )
                if input_value is not None:
                    result["input_tokens"] = int(input_value)
                if output_value is not None:
                    result["output_tokens"] = int(output_value)
    return result


def _extract_response_state(raw_response) -> Dict[str, Any]:
    """Extract provider completion state, including explicit truncation."""
    state: Dict[str, Any] = {
        "response_id": getattr(raw_response, "id", None),
        "status": None,
        "finish_reason": None,
        "incomplete_details": None,
    }
    if raw_response is None:
        return state

    containers = [
        getattr(raw_response, "response_metadata", None) or {},
        getattr(raw_response, "additional_kwargs", None) or {},
    ]
    for metadata in containers:
        if not isinstance(metadata, dict):
            continue
        if state["response_id"] is None:
            state["response_id"] = metadata.get("id") or metadata.get("response_id")
        if state["status"] is None:
            state["status"] = metadata.get("status")
        if state["finish_reason"] is None:
            state["finish_reason"] = (
                metadata.get("finish_reason") or metadata.get("stop_reason")
            )
        if state["incomplete_details"] is None:
            state["incomplete_details"] = metadata.get("incomplete_details")

    status = str(state["status"] or "").lower()
    finish = str(state["finish_reason"] or "").lower()
    state["is_incomplete"] = (
        status == "incomplete"
        or finish in {"length", "max_tokens", "max_output_tokens"}
        or state["incomplete_details"] is not None
    )
    return state


def _visible_response_content(raw_response) -> Optional[str]:
    """Return visible response content without encrypted reasoning payloads."""
    if raw_response is None:
        return None
    content = getattr(raw_response, "content", None)
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None

    parts: List[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") in {"text", "output_text"}:
            value = block.get("text")
            if isinstance(value, str):
                parts.append(value)
    return "\n".join(parts) if parts else None


def _try_parse_raw_response(raw_response, response_model) -> Any:
    """Attempt local JSON/Pydantic recovery without making another API call."""
    content = _visible_response_content(raw_response)
    if not content:
        raise ValueError("No visible JSON content was returned")
    parsed = json.loads(content)
    if isinstance(parsed, list) and len(parsed) == 1:
        parsed = parsed[0]
    return response_model.model_validate(parsed)


def _structured_output_method(api_provider: str, model_family: str) -> str:
    """Select a structured-output method supported by the provider client."""
    if api_provider in {"anthropic", "azure_anthropic"}:
        if model_family in {
            "claude_manual_thinking",
            "claude_adaptive_thinking",
            "claude_adaptive_summarized",
        }:
            return "json_schema"
        return "function_calling"
    return "json_mode"


def _emit_diagnostic(
    sink: Optional[Callable[[Dict[str, Any]], None]],
    record: Dict[str, Any],
) -> None:
    """Emit diagnostics without allowing logging failures to alter a run."""
    if sink is None:
        return
    try:
        sink(record)
    except Exception:
        pass


def _diagnostic_started_record(
    call_id: str,
    api_attempt: int,
    context: Dict[str, Any],
    request_mode: str,
    retry_of: Optional[str] = None,
) -> Dict[str, Any]:
    prompt_text = context.get("prompt")
    record = {
        "schema_version": 1,
        "event": "call_started",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "call_id": call_id,
        "api_attempt": api_attempt,
        "request_mode": request_mode,
        "retry_of": retry_of,
        "operator": context.get("operator"),
        "provider": context.get("provider"),
        "model": context.get("model"),
        "model_family": context.get("model_family"),
        "reasoning_effort": context.get("reasoning_effort"),
        "reasoning_diagnostics": context.get("reasoning_diagnostics", False),
        "requested_max_output_tokens": context.get("requested_max_output_tokens"),
        "effective_max_output_tokens": context.get("effective_max_output_tokens"),
        "reference_ids": context.get("reference_ids") or [],
    }
    if isinstance(prompt_text, str):
        record["prompt_sha256"] = hashlib.sha256(
            prompt_text.encode("utf-8")
        ).hexdigest()
        record["prompt"] = prompt_text
    return record


class LLMInvocationError(ValueError):
    """Raised for incomplete or malformed structured LLM responses."""


def invoke_structured_llm(
    llm: Any,
    prompt_messages: list,
    response_model,
    track_tokens: bool = True,
    *,
    api_provider: str = "openai",
    model: str = "",
    model_family: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    max_output_tokens: Optional[int] = None,
    log_reasoning_summary: bool = False,
    operator: Optional[str] = None,
    reference_ids: Optional[List[str]] = None,
    full_prompt_text: Optional[str] = None,
    diagnostic_sink: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Any:
    """Invoke one structured LLM call and account for every explicit attempt.

    When ``diagnostic_sink`` is supplied, each explicit application-level
    ``.invoke`` receives a start and terminal record. Parsing failures,
    incomplete responses, and the legacy Together-only raw-response fallback
    are therefore visible. Provider-internal HTTP retries remain governed by
    the client and are not individually observable here.
    """
    profile = resolve_llm_profile(
        api_provider=api_provider,
        model=model,
        model_family=model_family,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
        log_reasoning_summary=log_reasoning_summary,
    )
    context = dict(profile)
    context.update({
        "operator": operator,
        "reference_ids": list(reference_ids or []),
        "prompt": full_prompt_text,
    })

    # Clear last-call state so a failed call cannot expose the preceding call's
    # reasoning artifact to the human-readable logger.
    _token_tracker.add_reasoning(None, None)

    def observe(raw_response) -> Tuple[Dict[str, Optional[int]], Dict[str, Any], Dict[str, Any]]:
        try:
            usage = _extract_token_usage(raw_response)
        except Exception:
            usage = {"input_tokens": None, "output_tokens": None}
        try:
            reasoning = _extract_reasoning(raw_response)
        except Exception:
            reasoning = {
                "reasoning_tokens": None, "summary": None, "kind": None
            }
        try:
            state = _extract_response_state(raw_response)
        except Exception:
            state = {
                "response_id": None,
                "status": None,
                "finish_reason": None,
                "incomplete_details": None,
                "is_incomplete": False,
            }
        if track_tokens and (
            usage["input_tokens"] is not None
            or usage["output_tokens"] is not None
        ):
            _token_tracker.add_usage(
                usage["input_tokens"] or 0,
                usage["output_tokens"] or 0,
            )
        _token_tracker.add_reasoning(
            reasoning["reasoning_tokens"],
            reasoning["summary"] if log_reasoning_summary else None,
        )
        return usage, reasoning, state

    def terminal_record(
        *,
        call_id: str,
        started_at: float,
        status: str,
        raw_response=None,
        usage: Optional[Dict[str, Optional[int]]] = None,
        reasoning: Optional[Dict[str, Any]] = None,
        state: Optional[Dict[str, Any]] = None,
        parsed=None,
        parsing_error: Optional[BaseException] = None,
        local_parse_recovery: bool = False,
    ) -> Dict[str, Any]:
        usage = usage or {"input_tokens": None, "output_tokens": None}
        reasoning = reasoning or {
            "reasoning_tokens": None, "summary": None, "kind": None
        }
        state = state or {
            "response_id": None,
            "status": None,
            "finish_reason": None,
            "incomplete_details": None,
            "is_incomplete": False,
        }
        success = status in {"SUCCESS", "SUCCESS_LOCAL_PARSE"}
        record: Dict[str, Any] = {
            "schema_version": 1,
            "event": "call_completed" if success else "call_failed",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "call_id": call_id,
            "status": status,
            "duration_seconds": round(time.perf_counter() - started_at, 6),
            "response_id": state.get("response_id"),
            "provider_status": state.get("status"),
            "finish_reason": state.get("finish_reason"),
            "incomplete_details": state.get("incomplete_details"),
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "reasoning_tokens": reasoning.get("reasoning_tokens"),
            "reasoning_kind": reasoning.get("kind"),
            "reasoning_text": (
                reasoning.get("summary") if log_reasoning_summary else None
            ),
            "local_parse_recovery": local_parse_recovery,
        }
        if parsing_error is not None:
            record["error_type"] = type(parsing_error).__name__
            record["error"] = str(parsing_error)
        if success and parsed is not None:
            try:
                if hasattr(parsed, "model_dump"):
                    record["parsed_output"] = parsed.model_dump(mode="json")
                elif isinstance(parsed, (dict, list, str, int, float, bool)):
                    record["parsed_output"] = parsed
                else:
                    record["parsed_output"] = str(parsed)
            except Exception as serialization_error:
                record["parsed_output"] = str(parsed)
                record["diagnostic_warning"] = (
                    f"Could not serialize parsed output: {serialization_error}"
                )
        elif raw_response is not None:
            record["visible_output"] = _visible_response_content(raw_response)
        return record

    diagnostic_record_warning_emitted = False

    def warn_diagnostic_record_failure(error: BaseException) -> None:
        nonlocal diagnostic_record_warning_emitted
        if diagnostic_record_warning_emitted:
            return
        diagnostic_record_warning_emitted = True
        try:
            message = str(error)
        except Exception:
            message = type(error).__name__
        try:
            print(f"[Diagnostics] Warning: could not build diagnostic record: {message}")
        except Exception:
            pass

    def emit_started(
        call_id: str,
        api_attempt: int,
        request_mode: str,
        retry_of: Optional[str] = None,
    ) -> None:
        """Build and emit a start record without affecting model execution."""
        if diagnostic_sink is None:
            return
        try:
            record = _diagnostic_started_record(
                call_id,
                api_attempt,
                context,
                request_mode,
                retry_of=retry_of,
            )
            _emit_diagnostic(diagnostic_sink, record)
        except Exception as error:
            warn_diagnostic_record_failure(error)

    def emit_terminal(**kwargs) -> None:
        """Build and emit a terminal record without changing the call result."""
        if diagnostic_sink is None:
            return
        try:
            record = terminal_record(**kwargs)
            _emit_diagnostic(diagnostic_sink, record)
        except Exception as error:
            warn_diagnostic_record_failure(error)

    method = _structured_output_method(
        profile["provider"], profile["model_family"]
    )
    # Wrapper/schema construction is local setup, not an API request. Keep it
    # outside the invocation ledger so configuration failures are not mislabeled
    # as provider failures.
    structured_llm = llm.with_structured_output(
        response_model,
        method=method,
        include_raw=True,
    )
    call_id = str(uuid.uuid4())
    started_at = time.perf_counter()
    emit_started(call_id, 1, "structured")

    try:
        result = structured_llm.invoke(prompt_messages)
    except Exception as error:
        error_text = str(error)
        list_wrapper_error = (
            profile["provider"] == "together"
            and "input_type=list" in error_text
            and "Failed to parse AlgorithmResponse" in error_text
        )
        emit_terminal(
            call_id=call_id,
            started_at=started_at,
            status="PARSE_FAILED" if list_wrapper_error else "API_FAILED",
            parsing_error=error,
        )
        if not list_wrapper_error:
            raise

        # Compatibility fallback for providers that raise before exposing the
        # raw singleton-list response. This is a second paid API call and gets
        # its own accounting and diagnostic record.
        fallback_id = str(uuid.uuid4())
        fallback_started = time.perf_counter()
        emit_started(
            fallback_id,
            2,
            "raw_fallback",
            retry_of=call_id,
        )
        try:
            raw_response = llm.invoke(prompt_messages)
        except Exception as fallback_api_error:
            emit_terminal(
                call_id=fallback_id,
                started_at=fallback_started,
                status="API_FAILED",
                parsing_error=fallback_api_error,
            )
            raise LLMInvocationError(
                "Structured parsing failed and the Together raw-response "
                f"fallback API call also failed: {fallback_api_error}"
            ) from fallback_api_error

        usage, reasoning, state = observe(raw_response)
        if state["is_incomplete"]:
            fallback_error = LLMInvocationError(
                f"LLM response was incomplete: {state['incomplete_details'] or state['finish_reason']}"
            )
            emit_terminal(
                call_id=fallback_id,
                started_at=fallback_started,
                status="INCOMPLETE",
                raw_response=raw_response,
                usage=usage,
                reasoning=reasoning,
                state=state,
                parsing_error=fallback_error,
            )
            raise fallback_error from error

        try:
            parsed = _try_parse_raw_response(raw_response, response_model)
        except Exception as fallback_parse_error:
            emit_terminal(
                call_id=fallback_id,
                started_at=fallback_started,
                status="PARSE_FAILED",
                raw_response=raw_response,
                usage=usage,
                reasoning=reasoning,
                state=state,
                parsing_error=fallback_parse_error,
            )
            raise LLMInvocationError(
                "Structured parsing failed and the Together raw-response "
                f"fallback could not be parsed: {fallback_parse_error}"
            ) from fallback_parse_error

        emit_terminal(
            call_id=fallback_id,
            started_at=fallback_started,
            status="SUCCESS_LOCAL_PARSE",
            raw_response=raw_response,
            usage=usage,
            reasoning=reasoning,
            state=state,
            parsed=parsed,
            local_parse_recovery=True,
        )
        return parsed

    raw_response = result.get("raw") if isinstance(result, dict) else None
    parsed_response = result.get("parsed") if isinstance(result, dict) else result
    parsing_error = (
        result.get("parsing_error") if isinstance(result, dict) else None
    )
    usage, reasoning, state = observe(raw_response)

    if state["is_incomplete"]:
        error = LLMInvocationError(
            f"LLM response was incomplete: {state['incomplete_details'] or state['finish_reason']}"
        )
        emit_terminal(
            call_id=call_id,
            started_at=started_at,
            status="INCOMPLETE",
            raw_response=raw_response,
            usage=usage,
            reasoning=reasoning,
            state=state,
            parsing_error=error,
        )
        raise error

    local_parse_recovery = False
    if parsing_error is not None or parsed_response is None:
        try:
            parsed_response = _try_parse_raw_response(raw_response, response_model)
            local_parse_recovery = True
        except Exception as local_error:
            if parsing_error is not None:
                error = LLMInvocationError(
                    "Provider structured parsing failed "
                    f"({parsing_error}); local JSON recovery also failed "
                    f"({local_error})"
                )
            else:
                error = local_error
            emit_terminal(
                call_id=call_id,
                started_at=started_at,
                status="PARSE_FAILED",
                raw_response=raw_response,
                usage=usage,
                reasoning=reasoning,
                state=state,
                parsing_error=error,
            )
            raise LLMInvocationError(
                f"Failed to parse {response_model.__name__}: {error}"
            ) from local_error

    emit_terminal(
        call_id=call_id,
        started_at=started_at,
        status="SUCCESS_LOCAL_PARSE" if local_parse_recovery else "SUCCESS",
        raw_response=raw_response,
        usage=usage,
        reasoning=reasoning,
        state=state,
        parsed=parsed_response,
        local_parse_recovery=local_parse_recovery,
    )
    return parsed_response


# ============================================================================
# LLM PROMPT FUNCTIONS
# ============================================================================

def create_algorithm(temperature: float = 1.0, problem_type: str = "FSS", llm_model: str = DEFAULT_MODEL_NAME,
                               show_prompt: bool = False, show_generated_algorithms: bool = False, algorithm_number: int = 0,
                               use_openai_priority: bool = False, api_provider: str = "openai",
                               system_message: Optional[str] = None,
                               reasoning_effort: Optional[str] = None,
                               log_reasoning_summary: bool = False,
                               model_family: Optional[str] = None,
                               max_output_tokens: Optional[int] = None,
                               diagnostic_sink: Optional[Callable[[Dict[str, Any]], None]] = None) -> tuple:
    """Generate a single algorithm for the initial archive.
    
    Returns:
        tuple: (AlgorithmResponse, full_prompt_text) - The result and the exact prompt sent to LLM
    
    Args:
        temperature: LLM temperature parameter
        problem_type: Problem type identifier
        llm_model: LLM model name
        show_prompt: If True, print the full prompt being sent to LLM
        algorithm_number: Algorithm index for display purposes
        use_openai_priority: Enable priority processing (OpenAI only, ignored for Azure)
        api_provider: API provider - "openai", "azure", "together", or "anthropic"
    """
    # Get problem configuration
    problem_config = PROBLEM_REGISTRY.get(problem_type)
    if not problem_config:
        raise ValueError(f"Unknown problem type: {problem_type}. Available: {list(PROBLEM_REGISTRY.keys())}")

    # Create LLM client using factory
    llm = create_llm_client(
        model=llm_model,
        temperature=temperature,
        api_provider=api_provider,
        use_priority=use_openai_priority,
        reasoning_effort=reasoning_effort,
        log_reasoning_summary=log_reasoning_summary,
        model_family=model_family,
        max_output_tokens=max_output_tokens,
    )

    system_msg = PromptBuilder.build_system_message(persona=system_message)
    user_msg = PromptBuilder.build_create_prompt(problem_config)
    
    # Display prompt if requested
    if show_prompt:
        print("\n" + "=" * 100)
        print(f"CREATE PROMPT - Algorithm #{algorithm_number}")
        print("=" * 100)
        print(f"Temperature: {temperature:.2f}")
        print(f"Model: {llm_model}")
        print(f"API Provider: {api_provider}")
        print("\n" + "-" * 100)
        print("SYSTEM MESSAGE:")
        print("-" * 100)
        print(system_msg)
        print("\n" + "-" * 100)
        print("USER MESSAGE:")
        print("-" * 100)
        print(user_msg)
        print("=" * 100 + "\n")

    prompt = ChatPromptTemplate.from_messages([("system", system_msg), ("user", user_msg)])
    formatted_prompt = prompt.format_messages()
    # Build full prompt text for logging (same messages sent to LLM)
    full_prompt_text = "=== SYSTEM MESSAGE ===\n" + system_msg + "\n\n=== USER MESSAGE ===\n" + user_msg

    result = invoke_structured_llm(
        llm,
        formatted_prompt,
        AlgorithmResponse,
        api_provider=api_provider,
        model=llm_model,
        model_family=model_family,
        reasoning_effort=reasoning_effort,
        max_output_tokens=max_output_tokens,
        log_reasoning_summary=log_reasoning_summary,
        operator="create",
        full_prompt_text=full_prompt_text,
        diagnostic_sink=diagnostic_sink,
    )
    
    # Display generated algorithm if requested
    if show_generated_algorithms:
        print_generated_algorithm(result, "CREATE")
    
    return (result, full_prompt_text)

def combine_algorithms(references: List[CandidateAlgorithm], temperature: float = LLM_TEMPERATURE, problem_type: str = "FSS", llm_model: str = DEFAULT_MODEL_NAME,
                        show_prompt: bool = False, show_generated_algorithms: bool = False, algorithm_number: int = 0,
                        use_openai_priority: bool = False, api_provider: str = "openai",
                        system_message: Optional[str] = None,
                        reasoning_effort: Optional[str] = None,
                        log_reasoning_summary: bool = False,
                        model_family: Optional[str] = None,
                        max_output_tokens: Optional[int] = None,
                        diagnostic_sink: Optional[Callable[[Dict[str, Any]], None]] = None,
                        diagnostic_operator: str = "combine") -> tuple:
    """Create a hybrid algorithm from multiple references using flexible prompt system
    
    Returns:
        tuple: (AlgorithmResponse, full_prompt_text) - The result and the exact prompt sent to LLM
    
    This operator combines strengths from multiple reference algorithms.
    
    Args:
        references: List of reference algorithms to combine
        temperature: LLM temperature parameter
        problem_type: Problem type identifier
        llm_model: LLM model name
        show_prompt: If True, print the full prompt being sent to LLM
        algorithm_number: Algorithm index for display purposes
        use_openai_priority: Enable priority processing (OpenAI only, ignored for Azure)
        api_provider: API provider - "openai", "azure", "together", or "anthropic"
    """
    if not references:
        raise ValueError("At least one reference is required")

    # Get problem configuration
    problem_config = PROBLEM_REGISTRY.get(problem_type)
    if not problem_config:
        raise ValueError(f"Unknown problem type: {problem_type}. Available: {list(PROBLEM_REGISTRY.keys())}")

    # Create LLM client using factory
    llm = create_llm_client(
        model=llm_model,
        temperature=temperature,
        api_provider=api_provider,
        use_priority=use_openai_priority,
        reasoning_effort=reasoning_effort,
        log_reasoning_summary=log_reasoning_summary,
        model_family=model_family,
        max_output_tokens=max_output_tokens,
    )

    system_msg = PromptBuilder.build_system_message(persona=system_message)
    user_msg = PromptBuilder.build_combine_prompt(problem_config, references)
    
    # Display prompt if requested
    if show_prompt:
        print("\n" + "=" * 100)
        print(f"COMBINE PROMPT - Algorithm #{algorithm_number}")
        print("=" * 100)
        print(f"Temperature: {temperature:.2f}")
        print(f"Model: {llm_model}")
        print(f"API Provider: {api_provider}")
        print(f"Number of References: {len(references)}")

        # Show reference summary
        print("\nParent Summary:")
        for i, reference in enumerate(references, 1):
            print(f"  Reference {i}: {reference.algorithm_name}")
        
        print("\n" + "-" * 100)
        print("SYSTEM MESSAGE:")
        print("-" * 100)
        print(system_msg)
        print("\n" + "-" * 100)
        print("USER MESSAGE:")
        print("-" * 100)
        print(user_msg)
        print("=" * 100 + "\n")

    prompt = ChatPromptTemplate.from_messages([("system", system_msg), ("user", user_msg)])
    formatted_prompt = prompt.format_messages()
    
    # Build full prompt text for logging (same messages sent to LLM)
    full_prompt_text = "=== SYSTEM MESSAGE ===\n" + system_msg + "\n\n=== USER MESSAGE ===\n" + user_msg
    
    try:
        result = invoke_structured_llm(
            llm,
            formatted_prompt,
            AlgorithmResponse,
            api_provider=api_provider,
            model=llm_model,
            model_family=model_family,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            log_reasoning_summary=log_reasoning_summary,
            operator=diagnostic_operator,
            reference_ids=[reference.get_id() for reference in references],
            full_prompt_text=full_prompt_text,
            diagnostic_sink=diagnostic_sink,
        )
        
        # Display generated algorithm if requested
        if show_generated_algorithms:
            print_generated_algorithm(result, "COMBINE")
        
        return (result, full_prompt_text)
    except Exception as e:
        import traceback
        print(f"\n[ERROR] Failed to invoke LLM for combine:")
        print(f"  Exception type: {type(e).__name__}")
        print(f"  Exception message: {str(e)}")
        print(f"  Full traceback:\n{traceback.format_exc()}")
        raise  # Re-raise to be caught by outer exception handler

def diverge_algorithms(references: List[CandidateAlgorithm], temperature: float = LLM_TEMPERATURE, problem_type: str = "FSS", llm_model: str = DEFAULT_MODEL_NAME,
                                show_prompt: bool = False, show_generated_algorithms: bool = False, algorithm_number: int = 0,
                                use_openai_priority: bool = False, api_provider: str = "openai",
                                system_message: Optional[str] = None,
                                reasoning_effort: Optional[str] = None,
                                log_reasoning_summary: bool = False,
                                model_family: Optional[str] = None,
                                max_output_tokens: Optional[int] = None,
                                diagnostic_sink: Optional[Callable[[Dict[str, Any]], None]] = None) -> tuple:
    """Create an exploratory algorithm that diverges from reference approaches
    
    Returns:
        tuple: (AlgorithmResponse, full_prompt_text) - The result and the exact prompt sent to LLM
    
    This operator encourages exploration by prompting the LLM to create algorithms
    that use fundamentally different techniques from the provided references.
    
    Args:
        references: List of reference algorithms to diverge from
        temperature: LLM temperature parameter
        problem_type: Problem type identifier
        llm_model: LLM model name
        show_prompt: If True, print the full prompt being sent to LLM
        algorithm_number: Algorithm index for display purposes
        use_openai_priority: Enable priority processing (OpenAI only, ignored for Azure)
        api_provider: API provider - "openai", "azure", "together", or "anthropic"
    """
    if not references:
        raise ValueError("At least one reference is required")

    # Get problem configuration
    problem_config = PROBLEM_REGISTRY.get(problem_type)
    if not problem_config:
        raise ValueError(f"Unknown problem type: {problem_type}. Available: {list(PROBLEM_REGISTRY.keys())}")

    # Create LLM client using factory
    llm = create_llm_client(
        model=llm_model,
        temperature=temperature,
        api_provider=api_provider,
        use_priority=use_openai_priority,
        reasoning_effort=reasoning_effort,
        log_reasoning_summary=log_reasoning_summary,
        model_family=model_family,
        max_output_tokens=max_output_tokens,
    )

    system_msg = PromptBuilder.build_system_message(persona=system_message)
    user_msg = PromptBuilder.build_diverge_prompt(problem_config, references)
    
    # Display prompt if requested (show exact prompt sent to LLM)
    if show_prompt:
        print("\n" + "=" * 100)
        print(f"DIVERGE PROMPT - Algorithm #{algorithm_number}")
        print("=" * 100)
        print(f"Temperature: {temperature:.2f}")
        print(f"Model: {llm_model}")
        print(f"API Provider: {api_provider}")
        print(f"Number of Reference References: {len(references)}")

        # Show reference algorithm summary
        print("\nReference Algorithm Summary:")
        for i, reference in enumerate(references, 1):
            print(f"  Reference Algorithm {i}: {reference.algorithm_name}")
        
        print("\n" + "-" * 100)
        print("SYSTEM MESSAGE:")
        print("-" * 100)
        print(system_msg)
        print("\n" + "-" * 100)
        print("USER MESSAGE:")
        print("-" * 100)
        print(user_msg)
        print("=" * 100 + "\n")

    prompt = ChatPromptTemplate.from_messages([("system", system_msg), ("user", user_msg)])
    formatted_prompt = prompt.format_messages()
    
    # Build full prompt text for logging (same messages sent to LLM)
    full_prompt_text = "=== SYSTEM MESSAGE ===\n" + system_msg + "\n\n=== USER MESSAGE ===\n" + user_msg
    
    try:
        result = invoke_structured_llm(
            llm,
            formatted_prompt,
            AlgorithmResponse,
            api_provider=api_provider,
            model=llm_model,
            model_family=model_family,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            log_reasoning_summary=log_reasoning_summary,
            operator="diverge",
            reference_ids=[reference.get_id() for reference in references],
            full_prompt_text=full_prompt_text,
            diagnostic_sink=diagnostic_sink,
        )
        
        # Display generated algorithm if requested
        if show_generated_algorithms:
            print_generated_algorithm(result, "DIVERGE")
        
        return (result, full_prompt_text)
    except Exception as e:
        import traceback
        print(f"\n[ERROR] Failed to invoke LLM for diverge:")
        print(f"  Exception type: {type(e).__name__}")
        print(f"  Exception message: {str(e)}")
        print(f"  Full traceback:\n{traceback.format_exc()}")
        raise  # Re-raise to be caught by outer exception handler

def improve_algorithm(candidate: CandidateAlgorithm, temperature: float = LLM_TEMPERATURE, problem_type: str = "FSS", llm_model: str = DEFAULT_MODEL_NAME,
                               show_prompt: bool = False, show_generated_algorithms: bool = False,
                               use_openai_priority: bool = False, api_provider: str = "openai",
                               system_message: Optional[str] = None,
                               reasoning_effort: Optional[str] = None,
                               log_reasoning_summary: bool = False,
                               model_family: Optional[str] = None,
                               max_output_tokens: Optional[int] = None,
                               diagnostic_sink: Optional[Callable[[Dict[str, Any]], None]] = None) -> tuple:
    """Improve a candidate algorithm while keeping its core approach
    
    Returns:
        tuple: (AlgorithmResponse, full_prompt_text) - The result and the exact prompt sent to LLM
    
    Args:
        candidate: The candidate to improve
        temperature: LLM temperature parameter
        problem_type: Problem type identifier
        llm_model: LLM model name
        show_prompt: If True, print the full prompt being sent to LLM
        use_openai_priority: Enable priority processing (OpenAI only, ignored for Azure)
        api_provider: API provider - "openai", "azure", "together", or "anthropic"
    """
    # Get problem configuration
    problem_config = PROBLEM_REGISTRY.get(problem_type)
    if not problem_config:
        raise ValueError(f"Unknown problem type: {problem_type}. Available: {list(PROBLEM_REGISTRY.keys())}")

    # Create LLM client using factory
    llm = create_llm_client(
        model=llm_model,
        temperature=temperature,
        api_provider=api_provider,
        use_priority=use_openai_priority,
        reasoning_effort=reasoning_effort,
        log_reasoning_summary=log_reasoning_summary,
        model_family=model_family,
        max_output_tokens=max_output_tokens,
    )

    system_msg = PromptBuilder.build_system_message(persona=system_message)
    user_msg = PromptBuilder.build_improve_prompt(problem_config, candidate)
    
    # Display prompt if requested
    if show_prompt:
        print("\n" + "=" * 100)
        print(f"IMPROVE PROMPT")
        print("=" * 100)
        print(f"Temperature: {temperature:.2f}")
        print(f"Model: {llm_model}")
        print(f"API Provider: {api_provider}")

        # Show candidate summary (similar to combine/diverge reference display)
        print("\nREFERENCE ALGORITHM:")
        print(f"Name: {candidate.algorithm_name}")

        print("\n" + "-" * 100)
        print("SYSTEM MESSAGE:")
        print("-" * 100)
        print(system_msg)
        print("\n" + "-" * 100)
        print("USER MESSAGE:")
        print("-" * 100)
        print(user_msg)
        print("=" * 100 + "\n")

    prompt = ChatPromptTemplate.from_messages([("system", system_msg), ("user", user_msg)])
    formatted_prompt = prompt.format_messages()
    
    # Build full prompt text for logging (same messages sent to LLM)
    full_prompt_text = "=== SYSTEM MESSAGE ===\n" + system_msg + "\n\n=== USER MESSAGE ===\n" + user_msg
    
    try:
        result = invoke_structured_llm(
            llm,
            formatted_prompt,
            AlgorithmResponse,
            api_provider=api_provider,
            model=llm_model,
            model_family=model_family,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            log_reasoning_summary=log_reasoning_summary,
            operator="improve",
            reference_ids=[candidate.get_id()],
            full_prompt_text=full_prompt_text,
            diagnostic_sink=diagnostic_sink,
        )
        
        # Display generated algorithm if requested
        if show_generated_algorithms:
            print_generated_algorithm(result, "IMPROVE")
        
        return (result, full_prompt_text)
    except Exception as e:
        import traceback
        print(f"\n[ERROR] Failed to invoke LLM for improve:")
        print(f"  Exception type: {type(e).__name__}")
        print(f"  Exception message: {str(e)}")
        print(f"  Full traceback:\n{traceback.format_exc()}")
        raise

def tune_algorithm(candidate: CandidateAlgorithm, temperature: float = LLM_TEMPERATURE, problem_type: str = "FSS", llm_model: str = DEFAULT_MODEL_NAME,
                            show_prompt: bool = False, show_generated_algorithms: bool = False,
                            use_openai_priority: bool = False, api_provider: str = "openai",
                            system_message: Optional[str] = None,
                            reasoning_effort: Optional[str] = None,
                            log_reasoning_summary: bool = False,
                            model_family: Optional[str] = None,
                            max_output_tokens: Optional[int] = None,
                            diagnostic_sink: Optional[Callable[[Dict[str, Any]], None]] = None) -> tuple:
    """Tune parameter settings of a candidate algorithm without changing its structure
    
    Args:
        candidate: The candidate to tune
        temperature: LLM temperature parameter
        problem_type: Problem type identifier
        llm_model: LLM model name
        show_prompt: If True, print the full prompt being sent to LLM
        use_openai_priority: Enable priority processing (OpenAI only, ignored for Azure)
        api_provider: API provider - "openai", "azure", "together", or "anthropic"
    
    Returns:
        tuple: (AlgorithmResponse, full_prompt_text) - The result and the exact prompt sent to LLM
    """
    # Get problem configuration
    problem_config = PROBLEM_REGISTRY.get(problem_type)
    if not problem_config:
        raise ValueError(f"Unknown problem type: {problem_type}. Available: {list(PROBLEM_REGISTRY.keys())}")

    # Create LLM client using factory
    llm = create_llm_client(
        model=llm_model,
        temperature=temperature,
        api_provider=api_provider,
        use_priority=use_openai_priority,
        reasoning_effort=reasoning_effort,
        log_reasoning_summary=log_reasoning_summary,
        model_family=model_family,
        max_output_tokens=max_output_tokens,
    )

    system_msg = PromptBuilder.build_system_message(persona=system_message)
    user_msg = PromptBuilder.build_tune_prompt(problem_config, candidate)
    
    # Display prompt if requested
    if show_prompt:
        print("\n" + "=" * 100)
        print(f"TUNE PROMPT")
        print("=" * 100)
        print(f"Temperature: {temperature:.2f}")
        print(f"Model: {llm_model}")
        print(f"API Provider: {api_provider}")

        # Show candidate summary (similar to combine/diverge reference display)
        print("\nREFERENCE ALGORITHM:")
        print(f"Name: {candidate.algorithm_name}")

        print("\n" + "-" * 100)
        print("SYSTEM MESSAGE:")
        print("-" * 100)
        print(system_msg)
        print("\n" + "-" * 100)
        print("USER MESSAGE:")
        print("-" * 100)
        print(user_msg)
        print("=" * 100 + "\n")

    prompt = ChatPromptTemplate.from_messages([("system", system_msg), ("user", user_msg)])
    formatted_prompt = prompt.format_messages()
    
    # Build full prompt text for logging (same messages sent to LLM)
    full_prompt_text = "=== SYSTEM MESSAGE ===\n" + system_msg + "\n\n=== USER MESSAGE ===\n" + user_msg
    
    try:
        result = invoke_structured_llm(
            llm,
            formatted_prompt,
            AlgorithmResponse,
            api_provider=api_provider,
            model=llm_model,
            model_family=model_family,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            log_reasoning_summary=log_reasoning_summary,
            operator="tune",
            reference_ids=[candidate.get_id()],
            full_prompt_text=full_prompt_text,
            diagnostic_sink=diagnostic_sink,
        )
        
        # Display generated algorithm if requested
        if show_generated_algorithms:
            print_generated_algorithm(result, "TUNE")
        
        return (result, full_prompt_text)
    except Exception as e:
        import traceback
        print(f"\n[ERROR] Failed to invoke LLM for tune:")
        print(f"  Exception type: {type(e).__name__}")
        print(f"  Exception message: {str(e)}")
        print(f"  Full traceback:\n{traceback.format_exc()}")
        raise

def simplify_algorithm(candidate: CandidateAlgorithm, temperature: float = LLM_TEMPERATURE, problem_type: str = "FSS", llm_model: str = DEFAULT_MODEL_NAME,
                                show_prompt: bool = False, show_generated_algorithms: bool = False,
                                use_openai_priority: bool = False, api_provider: str = "openai",
                                system_message: Optional[str] = None,
                                reasoning_effort: Optional[str] = None,
                                log_reasoning_summary: bool = False,
                                model_family: Optional[str] = None,
                                max_output_tokens: Optional[int] = None,
                                diagnostic_sink: Optional[Callable[[Dict[str, Any]], None]] = None) -> tuple:
    """Simplify a candidate algorithm by removing redundancies without sacrificing performance
    
    Args:
        candidate: The candidate to simplify
        temperature: LLM temperature parameter
        problem_type: Problem type identifier
        llm_model: LLM model name
        show_prompt: If True, print the full prompt being sent to LLM
        use_openai_priority: Enable priority processing (OpenAI only, ignored for Azure)
        api_provider: API provider - "openai", "azure", "together", or "anthropic"
    
    Returns:
        tuple: (AlgorithmResponse, full_prompt_text) - The result and the exact prompt sent to LLM
    """
    # Get problem configuration
    problem_config = PROBLEM_REGISTRY.get(problem_type)
    if not problem_config:
        raise ValueError(f"Unknown problem type: {problem_type}. Available: {list(PROBLEM_REGISTRY.keys())}")

    # Create LLM client using factory
    llm = create_llm_client(
        model=llm_model,
        temperature=temperature,
        api_provider=api_provider,
        use_priority=use_openai_priority,
        reasoning_effort=reasoning_effort,
        log_reasoning_summary=log_reasoning_summary,
        model_family=model_family,
        max_output_tokens=max_output_tokens,
    )

    system_msg = PromptBuilder.build_system_message(persona=system_message)
    user_msg = PromptBuilder.build_simplify_prompt(problem_config, candidate)
    
    # Display prompt if requested
    if show_prompt:
        print("\n" + "=" * 100)
        print(f"SIMPLIFY PROMPT")
        print("=" * 100)
        print(f"Temperature: {temperature:.2f}")
        print(f"Model: {llm_model}")
        print(f"API Provider: {api_provider}")

        # Show candidate summary (similar to combine/diverge reference display)
        print("\nREFERENCE ALGORITHM:")
        print(f"Name: {candidate.algorithm_name}")

        print("\n" + "-" * 100)
        print("SYSTEM MESSAGE:")
        print("-" * 100)
        print(system_msg)
        print("\n" + "-" * 100)
        print("USER MESSAGE:")
        print("-" * 100)
        print(user_msg)
        print("=" * 100 + "\n")

    prompt = ChatPromptTemplate.from_messages([("system", system_msg), ("user", user_msg)])
    formatted_prompt = prompt.format_messages()
    
    # Build full prompt text for logging (same messages sent to LLM)
    full_prompt_text = "=== SYSTEM MESSAGE ===\n" + system_msg + "\n\n=== USER MESSAGE ===\n" + user_msg
    
    try:
        result = invoke_structured_llm(
            llm,
            formatted_prompt,
            AlgorithmResponse,
            api_provider=api_provider,
            model=llm_model,
            model_family=model_family,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            log_reasoning_summary=log_reasoning_summary,
            operator="simplify",
            reference_ids=[candidate.get_id()],
            full_prompt_text=full_prompt_text,
            diagnostic_sink=diagnostic_sink,
        )
        
        # Display generated algorithm if requested
        if show_generated_algorithms:
            print_generated_algorithm(result, "SIMPLIFY")
        
        return (result, full_prompt_text)
    except Exception as e:
        import traceback
        print(f"\n[ERROR] Failed to invoke LLM for simplify:")
        print(f"  Exception type: {type(e).__name__}")
        print(f"  Exception message: {str(e)}")
        print(f"  Full traceback:\n{traceback.format_exc()}")
        raise

def repair_algorithm(candidate: CandidateAlgorithm, error_info: Dict[str, Any], temperature: float = LLM_TEMPERATURE, problem_type: str = "FSS", llm_model: str = DEFAULT_MODEL_NAME,
                               show_prompt: bool = False, show_generated_algorithms: bool = False,
                               use_openai_priority: bool = False, api_provider: str = "openai",
                               system_message: Optional[str] = None,
                               reasoning_effort: Optional[str] = None,
                               log_reasoning_summary: bool = False,
                               model_family: Optional[str] = None,
                               max_output_tokens: Optional[int] = None,
                               diagnostic_sink: Optional[Callable[[Dict[str, Any]], None]] = None) -> tuple:
    """Repair a failed algorithm by addressing the specific failure reason
    
    This operator is specifically designed to fix failed algorithms by providing
    targeted guidance based on the failure type (timeout, runtime error, or template violation).
    
    Args:
        candidate: The failed candidate to repair
        error_info: Dictionary containing error details:
            - 'error': Error message string
            - 'traceback': Full traceback (if available)
            - 'is_timeout': Boolean indicating timeout failure
            - 'is_memory_limit': Boolean indicating memory limit exceeded
            - 'memory_limit_mb': Memory limit in MB (0 = unlimited)
        temperature: LLM temperature parameter (default 0.5 for balanced creativity)
        problem_type: Problem type identifier
        llm_model: LLM model name
        show_prompt: If True, print the full prompt being sent to LLM
        use_openai_priority: Enable priority processing (OpenAI only, ignored for Azure)
        api_provider: API provider - "openai", "azure", "together", or "anthropic"
    
    Returns:
        tuple: (AlgorithmResponse, full_prompt_text) - The result and the exact prompt sent to LLM
    """
    # Get problem configuration
    problem_config = PROBLEM_REGISTRY.get(problem_type)
    if not problem_config:
        raise ValueError(f"Unknown problem type: {problem_type}. Available: {list(PROBLEM_REGISTRY.keys())}")

    # Create LLM client using factory
    llm = create_llm_client(
        model=llm_model,
        temperature=temperature,
        api_provider=api_provider,
        use_priority=use_openai_priority,
        reasoning_effort=reasoning_effort,
        log_reasoning_summary=log_reasoning_summary,
        model_family=model_family,
        max_output_tokens=max_output_tokens,
    )

    system_msg = PromptBuilder.build_system_message(persona=system_message)
    user_msg = PromptBuilder.build_repair_prompt(problem_config, candidate, error_info)
    
    # Display prompt if requested
    if show_prompt:
        print("\n" + "=" * 100)
        print(f"REPAIR PROMPT")
        print("=" * 100)
        print(f"Temperature: {temperature:.2f}")
        print(f"Model: {llm_model}")
        print(f"API Provider: {api_provider}")

        # Show candidate summary with error information
        print("\nFAILED ALGORITHM TO REPAIR:")
        print(f"Name: {candidate.algorithm_name}")
        error_msg = error_info.get('error', 'Unknown error')
        print(f"Error: {error_msg[:200]}..." if len(error_msg) > 200 else f"Error: {error_msg}")
        if error_info.get('is_memory_limit'):
            mem_mb = error_info.get('memory_limit_mb', 0)
            print(f"Failure Type: MEMORY LIMIT EXCEEDED ({mem_mb} MB)" if mem_mb else "Failure Type: MEMORY LIMIT EXCEEDED")
        elif error_info.get('is_timeout'):
            print(f"Failure Type: TIMEOUT / EXCESSIVE COMPLEXITY")
        elif "Error:" in error_msg or "Exception:" in error_msg:
            print(f"Failure Type: RUNTIME ERROR")
        else:
            print(f"Failure Type: TEMPLATE/FRAMEWORK VIOLATION")
        
        print("\n" + "-" * 100)
        print("SYSTEM MESSAGE:")
        print("-" * 100)
        print(system_msg)
        print("\n" + "-" * 100)
        print("USER MESSAGE:")
        print("-" * 100)
        print(user_msg)
        print("=" * 100 + "\n")

    prompt = ChatPromptTemplate.from_messages([("system", system_msg), ("user", user_msg)])
    formatted_prompt = prompt.format_messages()
    
    # Build full prompt text for logging (same messages sent to LLM)
    full_prompt_text = "=== SYSTEM MESSAGE ===\n" + system_msg + "\n\n=== USER MESSAGE ===\n" + user_msg
    
    try:
        result = invoke_structured_llm(
            llm,
            formatted_prompt,
            AlgorithmResponse,
            api_provider=api_provider,
            model=llm_model,
            model_family=model_family,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            log_reasoning_summary=log_reasoning_summary,
            operator="repair",
            reference_ids=[candidate.get_id()],
            full_prompt_text=full_prompt_text,
            diagnostic_sink=diagnostic_sink,
        )
        
        # Display generated algorithm if requested
        if show_generated_algorithms:
            print_generated_algorithm(result, "REPAIR")
        
        return (result, full_prompt_text)
    except Exception as e:
        import traceback
        print(f"\n[ERROR] Failed to invoke LLM for repair:")
        print(f"  Exception type: {type(e).__name__}")
        print(f"  Exception message: {str(e)}")
        print(f"  Full traceback:\n{traceback.format_exc()}")
        raise
