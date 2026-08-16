# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

"""
Algorithm Embedding System for ATLAS
=====================================

Generates a single concatenated text embedding per algorithm
(name + description + preprocessed code) using one text embedding model.

Components:
- OpenAIEmbedder:           OpenAI API wrapper with SentenceTransformer-compatible interface
- preprocess_code:          Strips comments/docstrings/empty lines/whitespace from Python source
- EmbeddingConfig:          Dataclass holding model and preprocessing settings
- AlgorithmEmbeddingSystem: Loads the model and generates embeddings
"""

import os
import re
import numpy as np
from typing import Dict
from dataclasses import dataclass
import warnings
from tqdm import tqdm

import torch
from sentence_transformers import SentenceTransformer

# OpenAI (optional - for text-embedding-3-large)
try:
    from openai import OpenAI
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv())
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

warnings.filterwarnings('ignore')


# =============================================================================
# OPENAI EMBEDDING WRAPPER
# =============================================================================

class OpenAIEmbedder:
    """OpenAI embedding model wrapper with SentenceTransformer-compatible interface.

    Supports the OpenAI text-embedding-3 family:
        - text-embedding-3-small  (1536 dims)
        - text-embedding-3-large  (3072 dims)
    """

    # Output dimension per supported OpenAI embedding model.
    _MODEL_DIMS = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
    }

    def __init__(self, model_name: str = "text-embedding-3-large"):
        if not OPENAI_AVAILABLE:
            raise ImportError(
                "OpenAI package not installed. Install with: pip install openai python-dotenv\n"
                "Or use a free model: Alibaba-NLP/gte-large-en-v1.5"
            )
        self.model_name = model_name
        self.client = OpenAI(timeout=240.0, max_retries=3)
        if model_name not in self._MODEL_DIMS:
            raise ValueError(
                f"Unsupported OpenAI embedding model: {model_name!r}. "
                f"Supported: {sorted(self._MODEL_DIMS)}"
            )
        self.dim = self._MODEL_DIMS[model_name]

    def encode(self, texts, normalize_embeddings: bool = True, show_progress_bar: bool = False) -> np.ndarray:
        single_input = isinstance(texts, str)
        if single_input:
            texts = [texts]

        embeddings = []
        iterator = tqdm(texts, desc="      OpenAI") if show_progress_bar else texts
        for text in iterator:
            if len(text) > 30000:
                text = text[:30000]
            response = self.client.embeddings.create(input=text, model=self.model_name)
            emb = np.array(response.data[0].embedding)
            if normalize_embeddings:
                emb = emb / np.linalg.norm(emb)
            embeddings.append(emb)

        if single_input:
            return embeddings[0]
        return np.array(embeddings)

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def cleanup(self):
        pass


# =============================================================================
# CODE PREPROCESSING UTILITIES
# =============================================================================

def preprocess_code(code: str,
                    remove_comments: bool = True,
                    remove_docstrings: bool = True,
                    remove_empty_lines: bool = True,
                    normalize_whitespace: bool = True,
                    remove_type_hints: bool = False) -> str:
    """Preprocess Python code for embedding by stripping non-semantic noise."""
    if not code:
        return code

    processed = code

    if remove_docstrings:
        processed = re.sub(r'"""[\s\S]*?"""', '', processed)
        processed = re.sub(r"'''[\s\S]*?'''", '', processed)

    if remove_comments:
        lines = processed.split('\n')
        cleaned_lines = []
        for line in lines:
            in_string = False
            string_char = None
            result = []
            i = 0
            while i < len(line):
                char = line[i]
                if char in '"\'':
                    if not in_string:
                        in_string = True
                        string_char = char
                    elif char == string_char:
                        if i > 0 and line[i - 1] != '\\':
                            in_string = False
                            string_char = None
                if char == '#' and not in_string:
                    break
                result.append(char)
                i += 1
            cleaned_lines.append(''.join(result))
        processed = '\n'.join(cleaned_lines)

    if remove_empty_lines:
        lines = processed.split('\n')
        lines = [line for line in lines if line.strip()]
        processed = '\n'.join(lines)

    if normalize_whitespace:
        lines = processed.split('\n')
        normalized_lines = []
        for line in lines:
            stripped = line.lstrip()
            leading_ws = line[:len(line) - len(stripped)]
            normalized = re.sub(r'  +', ' ', stripped)
            normalized_lines.append(leading_ws + normalized)
        processed = '\n'.join(normalized_lines)

    if remove_type_hints:
        processed = re.sub(r'\s*->\s*[A-Za-z_][\w\[\],\s\.]*(?=:)', '', processed)
        processed = re.sub(r':\s*[A-Za-z_][\w\[\],\s\.]*(?=[,\)=])', '', processed)

    return processed.strip()


# =============================================================================
# EMBEDDING CONFIG
# =============================================================================

@dataclass
class EmbeddingConfig:
    """Configuration for the embedding system (concatenation mode only).

    Each algorithm is embedded as a single text:
        name + concatenation_separator + description + concatenation_separator + preprocessed_code
    """

    text_model: str = "Alibaba-NLP/gte-large-en-v1.5"
    text_device: str = "cuda"

    # Separator placed between name, description, and code in the concatenated input.
    concatenation_separator: str = "\n\n---\n\n"

    def __post_init__(self):
        if not torch.cuda.is_available() and self.text_device == "cuda":
            print("WARNING: CUDA not available, falling back to CPU")
            self.text_device = "cpu"


# =============================================================================
# EMBEDDING SYSTEM
# =============================================================================

class AlgorithmEmbeddingSystem:
    """Generates one embedding per algorithm via concatenation of name + description + code."""

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.text_model = None
        self.text_dim = 0

        print("=" * 80)
        print("Initializing Algorithm Embedding System (concatenation mode)")
        print("=" * 80)
        self._initialize_model()
        print(f"\nSystem initialized successfully!")
        print(f"   Text model: {self.config.text_model}")
        print(f"   Embedding dim: {self.text_dim}")
        print("=" * 80)

    def _initialize_model(self):
        """Load the text embedding model (OpenAI API or HuggingFace/SentenceTransformer)."""
        print("\nLoading Embedding Model...")

        def is_openai_model(model_name: str) -> bool:
            return model_name.startswith("text-embedding-")

        print(f"   Loading text model: {self.config.text_model}")
        if is_openai_model(self.config.text_model):
            print(f"   Using OpenAI API")
            self.text_model = OpenAIEmbedder(self.config.text_model)
        else:
            print(f"   Device: {self.config.text_device}")
            try:
                self.text_model = SentenceTransformer(
                    self.config.text_model,
                    device=self.config.text_device,
                    trust_remote_code=True,
                )
            except Exception as e:
                if self._is_cuda_error(e) and self.config.text_device != "cpu":
                    print(f"   WARNING: CUDA error loading text model — falling back to CPU: {e}")
                    self.config.text_device = "cpu"
                    self._signal_cuda_failed()
                    self.text_model = SentenceTransformer(
                        self.config.text_model,
                        device="cpu",
                        trust_remote_code=True,
                    )
                else:
                    raise

        self.text_dim = self.text_model.get_sentence_embedding_dimension()
        print(f"   Text model loaded: {self.text_dim} dimensions")

    def cleanup(self):
        """Release memory by deleting the model and clearing caches."""
        import gc
        if self.text_model is not None:
            del self.text_model
            self.text_model = None
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # -------------------------------------------------------------------------
    # CUDA fallback helpers
    # -------------------------------------------------------------------------

    def _is_cuda_error(self, error: Exception) -> bool:
        error_str = str(error).lower()
        error_type = type(error).__name__.lower()
        cuda_keywords = ["cuda", "gpu", "accelerator", "nccl", "cublas", "cudnn", "device-side assert"]
        return any(kw in error_str or kw in error_type for kw in cuda_keywords)

    @staticmethod
    def _signal_cuda_failed():
        """Notify similarity_metrics module that CUDA is broken."""
        try:
            import framework.similarity_metrics as sm
            if not sm._cuda_failed:
                sm._cuda_failed = True
                print("  [Sync] Notified similarity_metrics to use CPU")
        except Exception:
            pass

    def _check_cuda_still_ok(self):
        """Preemptively migrate the text model to CPU if similarity_metrics already hit a CUDA error."""
        try:
            import framework.similarity_metrics as sm
            if not sm._cuda_failed:
                return
        except Exception:
            return

        if self.config.text_device != "cpu" and self.text_model is not None:
            print("WARNING: CUDA previously failed — preemptively migrating text embedding model to CPU")
            self.text_model = self._migrate_model_to_cpu(
                self.text_model, "text", self.config.text_model
            )
            self.config.text_device = "cpu"

    def _migrate_model_to_cpu(self, model, model_name: str, model_config_name: str):
        """Move a SentenceTransformer model to CPU (with reload fallback)."""
        import gc
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        try:
            model.to("cpu")
            print(f"  Moved {model_name} embedding model to CPU")
            return model
        except Exception as move_err:
            print(f"  model.to('cpu') failed ({move_err}), reloading {model_name} model from scratch on CPU...")

        del model
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        new_model = SentenceTransformer(
            model_config_name,
            device="cpu",
            trust_remote_code=True,
        )
        print(f"  Reloaded {model_name} model on CPU ({new_model.get_sentence_embedding_dimension()} dims)")
        return new_model

    def _fallback_model_to_cpu(self, model, model_name: str, model_config_name: str):
        """Handle a CUDA error by migrating the model to CPU and notifying other systems."""
        print(f"WARNING: CUDA error detected in {model_name} embedding — migrating to CPU")
        self._signal_cuda_failed()
        return self._migrate_model_to_cpu(model, model_name, model_config_name)

    # -------------------------------------------------------------------------
    # Embedding generation
    # -------------------------------------------------------------------------

    def generate_embedding(self, algorithm_data: Dict) -> np.ndarray:
        """Generate a single embedding from concatenated name + description + preprocessed code."""
        if self.text_model is None:
            raise ValueError("Text model not initialized")

        self._check_cuda_still_ok()

        name = algorithm_data.get('name', '')
        description = algorithm_data.get('description', '')
        code = algorithm_data.get('code', '')

        # Paper-aligned preprocessing: always remove comments/docstrings/empty lines
        # and normalize whitespace; type hints are retained (see paper appendix
        # "Code Preprocessing": type annotations encode structural interface info).
        code = preprocess_code(
            code,
            remove_comments=True,
            remove_docstrings=True,
            remove_empty_lines=True,
            normalize_whitespace=True,
            remove_type_hints=False,
        )

        sep = self.config.concatenation_separator
        text = f"{name}{sep}{description}{sep}{code}"

        try:
            embedding = self.text_model.encode(
                text,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as e:
            if self._is_cuda_error(e):
                self.text_model = self._fallback_model_to_cpu(
                    self.text_model, "text", self.config.text_model
                )
                self.config.text_device = "cpu"
                embedding = self.text_model.encode(
                    text,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            else:
                raise

        return embedding
