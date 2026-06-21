"""Observability — Layer 2 (persistent run logs) + cost/token accounting.

Every analysis writes one JSON record to runs/<run_id>.json capturing enough to
audit *and* evaluate the run later: token usage, cached-token %, cost, latency,
the full agent outputs, the parsed score, and provenance (git SHA, prompt-file
hashes, input-file hashes). Raw PDF bytes are never stored — only their sha256
and filename — because these are sensitive offering documents.

Layer 3 (LangSmith) is opt-in via env (LANGCHAIN_TRACING_V2) and needs no code.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config


# --------------------------------------------------------------------------- #
# Token usage + cost
# --------------------------------------------------------------------------- #
def extract_usage(response: Any, model: str) -> dict[str, Any]:
    """Pull token counts from a LangChain AIMessage and compute estimated cost.

    Handles the standardized `usage_metadata` shape, including cached input
    tokens (input_token_details.cache_read) and reasoning tokens
    (output_token_details.reasoning).
    """
    usage = getattr(response, "usage_metadata", None) or {}
    input_tokens = int(usage.get("input_tokens", 0) or 0)
    output_tokens = int(usage.get("output_tokens", 0) or 0)
    in_details = usage.get("input_token_details") or {}
    out_details = usage.get("output_token_details") or {}
    cached = int(in_details.get("cache_read", 0) or 0)
    reasoning = int(out_details.get("reasoning", 0) or 0)

    rates = config.pricing_for(model)
    uncached_in = max(input_tokens - cached, 0)
    cost = (
        uncached_in * rates["input"]
        + cached * rates["cached_input"]
        + output_tokens * rates["output"]
    ) / 1_000_000

    cached_pct = round(100 * cached / input_tokens, 1) if input_tokens else 0.0
    return {
        "model": model,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached,
        "cached_pct": cached_pct,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning,
        "cost_usd": round(cost, 4),
    }


# --------------------------------------------------------------------------- #
# Provenance helpers
# --------------------------------------------------------------------------- #
def git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=config.PROJECT_ROOT,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "uncommitted"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def prompt_hashes() -> dict[str, str]:
    """Hash whichever skill file is actually in effect (.local override or base)."""
    hashes: dict[str, str] = {}
    for name in ("bull_analyst_skills", "bear_analyst_skills", "referee_scorer_skills"):
        local = config.PROMPTS_DIR / f"{name}.local.md"
        base = config.PROMPTS_DIR / f"{name}.md"
        path = local if local.exists() else base
        if path.exists():
            tag = "local" if local.exists() else "base"
            hashes[name] = f"{tag}:{sha256_bytes(path.read_bytes())}"
    return hashes


# --------------------------------------------------------------------------- #
# Run record
# --------------------------------------------------------------------------- #
@dataclass
class RunRecord:
    run_id: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    git_sha: str = field(default_factory=git_sha)
    prompt_hashes: dict[str, str] = field(default_factory=prompt_hashes)
    inputs: list[dict[str, Any]] = field(default_factory=list)  # [{name, sha256, size}]
    status: str = "completed"  # "completed" | "failed"
    error: str = ""
    deal_score: float | None = None
    final_report: str = ""
    analyst_outputs: dict[str, str] = field(default_factory=dict)  # {Bull_Analyst: text}
    web_search_queries: list[str] = field(default_factory=list)
    usage: dict[str, dict[str, Any]] = field(default_factory=dict)  # per-node usage
    total_cost_usd: float = 0.0
    total_latency_s: float = 0.0
    audit_log: list[str] = field(default_factory=list)
    eval: dict[str, Any] = field(default_factory=dict)  # filled by eval_runs.py

    def path(self) -> Path:
        return config.RUNS_DIR / f"{self.run_id}.json"


def save_run(record: RunRecord) -> Path:
    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = record.path()
    path.write_text(json.dumps(asdict(record), indent=2))
    return path


def load_runs() -> list[dict[str, Any]]:
    """Load all persisted runs, newest first."""
    if not config.RUNS_DIR.exists():
        return []
    runs = []
    for p in config.RUNS_DIR.glob("*.json"):
        try:
            runs.append(json.loads(p.read_text()))
        except (json.JSONDecodeError, OSError):
            continue
    return sorted(runs, key=lambda r: r.get("timestamp", ""), reverse=True)


def find_cached_run(input_hashes: set[str]) -> dict[str, Any] | None:
    """Return the most recent *completed* run on the exact same input files.

    Runs are keyed by the set of input file sha256 hashes, so re-uploading the
    identical offering returns the prior result instead of re-calling the API.
    """
    target = {h for h in input_hashes if h}
    if not target:
        return None
    for r in load_runs():  # newest first
        if r.get("status") != "completed":
            continue
        hashes = {i.get("sha256") for i in r.get("inputs", [])}
        if hashes and hashes == target:
            return r
    return None


def update_run(run_id: str, **fields: Any) -> None:
    """Merge fields into a persisted run (used to write back eval results)."""
    path = config.RUNS_DIR / f"{run_id}.json"
    data = json.loads(path.read_text())
    data.update(fields)
    path.write_text(json.dumps(data, indent=2))
