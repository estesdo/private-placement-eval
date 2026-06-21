"""Streamlit page — browse persisted runs and evaluate them.

Lists every run from runs/, lets you inspect the full Bull/Bear/Referee outputs
and telemetry, and runs the offline eval harness on demand (groundedness,
coverage, score-consistency), persisting results back to the run file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

import backend
import config
import telemetry


def _md(value) -> str:
    """Clean markdown extraction + escape '$' so Streamlit doesn't render LaTeX."""
    return backend.to_markdown(value).replace("$", "\\$")

# eval/ is a plain directory; add it to path so we can import the harness.
sys.path.insert(0, str(config.PROJECT_ROOT / "eval"))
import eval_runs  # noqa: E402

st.set_page_config(page_title="Run Explorer", page_icon="🔎", layout="wide")
st.title("🔎 Run Explorer & Eval")

runs = telemetry.load_runs()
if not runs:
    st.info("No runs yet. Analyze a deal on the main page first.")
    st.stop()

# --- Summary table --------------------------------------------------------- #
rows = []
for r in runs:
    ev = r.get("eval") or {}
    rows.append(
        {
            "run_id": r["run_id"],
            "timestamp": r.get("timestamp", "")[:19],
            "status": r.get("status", "completed"),
            "deal(s)": ", ".join(i.get("name", "?") for i in r.get("inputs", [])),
            "score": r.get("deal_score"),
            "cost_$": r.get("total_cost_usd"),
            "latency_s": r.get("total_latency_s"),
            "groundedness": (ev.get("groundedness") or {}).get("score"),
            "coverage": (ev.get("coverage") or {}).get("overall"),
        }
    )
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# --- Detail view ----------------------------------------------------------- #
ids = [r["run_id"] for r in runs]
selected = st.selectbox("Inspect a run", ids)
run = next(r for r in runs if r["run_id"] == selected)

col_a, col_b = st.columns([3, 2])
with col_a:
    if run.get("status") == "failed":
        st.error(f"This run failed: {run.get('error', 'unknown error')}")
    score = run.get("deal_score")
    st.metric("Deal score", f"{score:.1f} / 10" if score is not None else "N/A")
    st.markdown("### Referee memo")
    st.markdown(_md(run.get("final_report")) if run.get("final_report") else "_none_")
    for name, text in (run.get("analyst_outputs") or {}).items():
        with st.expander(f"{name} brief"):
            st.markdown(_md(text) if text else "_none_")

with col_b:
    st.markdown("### Telemetry")
    st.json(
        {
            "git_sha": run.get("git_sha"),
            "prompt_hashes": run.get("prompt_hashes"),
            "inputs": run.get("inputs"),
            "total_cost_usd": run.get("total_cost_usd"),
            "total_latency_s": run.get("total_latency_s"),
        }
    )
    if run.get("usage"):
        st.markdown("**Per-node usage**")
        st.dataframe(pd.DataFrame(run["usage"].values()), use_container_width=True, hide_index=True)

    st.markdown("### Evaluate")
    if st.button("▶️ Run eval on this run", type="primary"):
        with st.spinner("Judging groundedness / coverage / consistency..."):
            result = eval_runs.evaluate_run(run, runs)
        st.success("Eval complete (saved to run file).")
        st.json(result)
    elif run.get("eval"):
        st.markdown("**Last eval**")
        st.json(run["eval"])
