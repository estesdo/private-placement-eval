"""Offline eval harness — runs over persisted runs, never in the request path.

Three metrics:
  1. groundedness   — LLM-as-judge: are the Referee's quantitative claims cited
                      and consistent with the analyst briefs? (0-1)
                      NOTE: this is a citation/consistency proxy. The raw PDFs are
                      not persisted (sensitive + ephemeral file_ids), so true
                      claim-vs-source verification would require re-uploading the
                      offering. Documented limitation.
  2. coverage       — deterministic: did each analyst hit its required framework
                      sections? (0-1)
  3. score_consistency — variance of deal_score across runs sharing an input
                      file-hash (LLM scores are unstable; measure it).

Usage:
    uv run python eval/eval_runs.py --all
    uv run python eval/eval_runs.py <run_id>
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

# Make project-root modules importable whether run as CLI or imported by Streamlit.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import telemetry  # noqa: E402

# Required framework markers per analyst (for deterministic coverage scoring).
COVERAGE_MARKERS = {
    "Bull_Analyst": ["irr", "sponsor", "alignment", "market", "thesis"],
    "Bear_Analyst": ["fee", "underwriting", "leverage", "liquidity", "thesis"],
}


def coverage_score(run: dict[str, Any]) -> dict[str, Any]:
    outputs = run.get("analyst_outputs", {})
    per_agent: dict[str, float] = {}
    for agent, markers in COVERAGE_MARKERS.items():
        text = (outputs.get(agent, "") or "").lower()
        hits = sum(1 for m in markers if m in text)
        per_agent[agent] = round(hits / len(markers), 2)
    overall = round(statistics.mean(per_agent.values()), 2) if per_agent else 0.0
    return {"overall": overall, "per_agent": per_agent}


def groundedness_score(run: dict[str, Any]) -> dict[str, Any]:
    """LLM-as-judge over the memo + briefs. Returns {score: 0-1, rationale}."""
    from langchain_openai import ChatOpenAI

    memo = run.get("final_report", "")
    briefs = "\n\n".join(f"### {k}\n{v}" for k, v in run.get("analyst_outputs", {}).items())
    judge = ChatOpenAI(
        model=config.REFEREE_MODEL, use_responses_api=True, reasoning_effort="low"
    )
    prompt = (
        "You are auditing an investment memo for GROUNDEDNESS. Given the analyst "
        "briefs and the Referee's final memo, judge whether the memo's quantitative "
        "and factual claims are (a) accompanied by page/source citations and (b) "
        "consistent with the briefs. Penalize uncited numbers and claims that "
        "contradict the briefs.\n\n"
        "Return ONLY compact JSON: {\"score\": <0.0-1.0>, \"rationale\": \"<one sentence>\"}.\n\n"
        f"=== ANALYST BRIEFS ===\n{briefs}\n\n=== REFEREE MEMO ===\n{memo}"
    )
    resp = judge.invoke(prompt)
    text = resp.content if isinstance(resp.content, str) else str(resp.content)
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        data = json.loads(text[start:end])
        return {"score": float(data.get("score", 0)), "rationale": data.get("rationale", "")}
    except (ValueError, json.JSONDecodeError):
        return {"score": None, "rationale": f"unparseable judge output: {text[:120]}"}


def _input_key(run: dict[str, Any]) -> str:
    return ",".join(sorted(i.get("sha256", "") for i in run.get("inputs", [])))


def score_consistency(run: dict[str, Any], all_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Stdev of deal_score across runs on the same input documents."""
    key = _input_key(run)
    scores = [
        r["deal_score"]
        for r in all_runs
        if _input_key(r) == key and r.get("deal_score") is not None
    ]
    if len(scores) < 2:
        return {"n": len(scores), "stdev": None, "note": "need >=2 runs on same docs"}
    return {"n": len(scores), "stdev": round(statistics.pstdev(scores), 2),
            "mean": round(statistics.mean(scores), 2)}


def evaluate_run(run: dict[str, Any], all_runs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    all_runs = all_runs if all_runs is not None else telemetry.load_runs()
    result = {
        "groundedness": groundedness_score(run),
        "coverage": coverage_score(run),
        "score_consistency": score_consistency(run, all_runs),
    }
    telemetry.update_run(run["run_id"], eval=result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate persisted PPM analysis runs.")
    parser.add_argument("run_id", nargs="?", help="Run id to evaluate (default: --all)")
    parser.add_argument("--all", action="store_true", help="Evaluate every run")
    args = parser.parse_args()

    all_runs = telemetry.load_runs()
    if not all_runs:
        print("No runs found in", config.RUNS_DIR)
        return

    targets = all_runs if (args.all or not args.run_id) else [
        r for r in all_runs if r["run_id"] == args.run_id
    ]
    if not targets:
        print(f"Run {args.run_id} not found.")
        return

    for run in targets:
        result = evaluate_run(run, all_runs)
        print(f"\n=== {run['run_id']} (score={run.get('deal_score')}) ===")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
