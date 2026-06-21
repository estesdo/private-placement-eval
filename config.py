"""Central configuration: env loading, model selection, cost table, guardrails.

Secrets are shared across ai-lab sub-projects via the parent .env. Load that
first, then let a local .env override it if one exists. On a standalone public
clone (outside ai-lab) the parent .env simply won't exist, and a local .env or a
real OPENAI_API_KEY environment variable supplies the credentials.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent
AI_LAB_ROOT = PROJECT_ROOT.parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"
RUNS_DIR = PROJECT_ROOT / "runs"

# --- Env loading (Pattern B: parent first, local override) ---
load_dotenv(AI_LAB_ROOT / ".env")
load_dotenv(PROJECT_ROOT / ".env", override=True)


def require_openai_key() -> str:
    """Return the OpenAI key or raise a clear error for the UI to surface."""
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to the ai-lab parent .env "
            "or a local private_placement_eval/.env (see README)."
        )
    return key


# --- Models ---
# Reader nodes must ingest raw PDFs, so they need a full (non-mini) vision model.
# mini variants are image-only / unreliable for PDF input and are intentionally
# not used here. Confirm the exact current model id against your account.
ANALYST_MODEL = os.getenv("PPM_ANALYST_MODEL", "gpt-5.5")
REFEREE_MODEL = os.getenv("PPM_REFEREE_MODEL", "gpt-5.5")

# Reasoning effort per role. Adjudication is the hard part -> high.
ANALYST_EFFORT = os.getenv("PPM_ANALYST_EFFORT", "medium")
REFEREE_EFFORT = os.getenv("PPM_REFEREE_EFFORT", "high")

# --- Upload guardrails ---
# Can be lifited in production environment limited here to maintain pricing constraints
MAX_FILES = 2
MAX_MB = 50
MAX_BYTES = MAX_MB * 1024 * 1024

# --- Resilience ---
# Parallel analysts can briefly exceed the per-minute token cap (TPM); 429s are
# transient, so retry with SDK backoff (honors retry-after) across the reset window.
MAX_RETRIES = int(os.getenv("PPM_MAX_RETRIES", "6"))
REQUEST_TIMEOUT_S = int(os.getenv("PPM_REQUEST_TIMEOUT_S", "300"))

# --- Cost table ($ per 1M tokens), used by telemetry to estimate run cost.
# Keep in sync with current OpenAI pricing; cached input is ~10% of input.
# Keyed by model id; falls back to DEFAULT_PRICING for unknown ids.
PRICING: dict[str, dict[str, float]] = {
    "gpt-5.5": {"input": 5.00, "cached_input": 0.50, "output": 30.00},
    "gpt-5.4": {"input": 2.50, "cached_input": 0.25, "output": 15.00},
}
DEFAULT_PRICING = {"input": 5.00, "cached_input": 0.50, "output": 30.00}


def pricing_for(model: str) -> dict[str, float]:
    return PRICING.get(model, DEFAULT_PRICING)


# --- Observability ---
# LangSmith tracing is opt-in: set LANGCHAIN_TRACING_V2=true (+ LANGCHAIN_API_KEY)
# in your .env and traces stream automatically with no code changes.
LANGSMITH_ENABLED = os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"
