"""Streamlit UI — Analyze page.

Upload up to two offering PDFs, run the adversarial workflow, and view the
Referee's scored memo and the Bull / Bear briefs in tabs, plus the audit trail and
per-node cost/token telemetry. Results are cached by input-file hash: re-uploading
the same offering returns the prior result for free unless you force a re-run. Every
run is persisted (see telemetry.py) and browsable on the Run Explorer page.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import asdict

import streamlit as st
from openai import OpenAI

import backend
import config
import telemetry

st.set_page_config(page_title="PPM Deal Analyst", page_icon="📑", layout="wide")
st.title("📑 Multi-Agent Private Placement Memorandum (PPM) Analyst")
st.caption(
    "Adversarial workflow: a 🐂 Bull and 🐻 Bear analyst read the raw offering in "
    "parallel; an ⚖️ Referee adjudicates against the source into a scored memo."
)


def _md(value) -> str:
    """Extract clean markdown and escape '$' so Streamlit doesn't render it as LaTeX."""
    return backend.to_markdown(value).replace("$", "\\$")


def render_record(rec: dict, *, note: str = "") -> None:
    """Render a run (fresh or cached) into tabbed, formatted output."""
    if note:
        st.info(note)

    if rec.get("status") == "failed":
        st.error(f"This run failed: {rec.get('error', 'unknown error')}")
        st.subheader("Audit trail")
        st.code("\n".join(rec.get("audit_log", [])) or "(none)", language="text")
        return

    score = rec.get("deal_score")
    c1, c2, c3 = st.columns(3)
    c1.metric("⚖️ Risk-Adjusted Score", f"{score:.1f} / 10" if score is not None else "N/A")
    c2.metric("Total cost", f"${rec.get('total_cost_usd', 0):.3f}")
    c3.metric("Latency", f"{rec.get('total_latency_s', 0)}s")

    outputs = rec.get("analyst_outputs", {})
    tabs = st.tabs(["⚖️ Referee Memo", "🐂 Bull", "🐻 Bear", "🪵 Audit", "💸 Cost / Tokens"])

    with tabs[0]:
        st.markdown(_md(rec.get("final_report")) if rec.get("final_report") else "_No report produced._")
    with tabs[1]:
        st.markdown(_md(outputs.get("Bull_Analyst")) if outputs.get("Bull_Analyst") else "_No bull brief._")
    with tabs[2]:
        st.markdown(_md(outputs.get("Bear_Analyst")) if outputs.get("Bear_Analyst") else "_No bear brief._")
    with tabs[3]:
        st.subheader("System execution log")
        st.code("\n".join(rec.get("audit_log", [])) or "(none)", language="text")
        web = rec.get("web_search_queries", [])
        st.subheader(f"Web search activity ({len(web)} item(s))")
        if web:
            for q in web:
                st.markdown(f"- {q}")
        else:
            st.caption("No web search queries or cited sources were recorded for this run.")
    with tabs[4]:
        st.table(
            [
                {
                    "node": n,
                    "model": u.get("model"),
                    "in_tok": u.get("input_tokens"),
                    "cached_%": u.get("cached_pct"),
                    "out_tok": u.get("output_tokens"),
                    "reasoning_tok": u.get("reasoning_tokens"),
                    "latency_s": u.get("latency_s"),
                    "cost_$": u.get("cost_usd"),
                }
                for n, u in rec.get("usage", {}).items()
            ]
            or [{"info": "no per-node usage (cached or failed run)"}]
        )


uploaded_files = st.file_uploader(
    f"Upload offering PDFs (max {config.MAX_FILES} files, {config.MAX_MB}MB total)",
    type=["pdf"],
    accept_multiple_files=True,
)
force = st.checkbox(
    "Force re-analysis (ignore cached result for these files)", value=False
)

if st.button("🚀 Analyze Deal Structure", type="primary"):
    # --- Guardrails -------------------------------------------------------- #
    if not uploaded_files:
        st.error("Please upload at least one offering PDF first.")
        st.stop()
    if len(uploaded_files) > config.MAX_FILES:
        st.error(f"Too many files: max {config.MAX_FILES}.")
        st.stop()
    total_bytes = sum(len(f.getvalue()) for f in uploaded_files)
    if total_bytes > config.MAX_BYTES:
        st.error(f"Files exceed {config.MAX_MB}MB total.")
        st.stop()

    # Hash inputs up front so we can check the cache before any upload/API call.
    inputs_meta = [
        {"name": f.name, "sha256": telemetry.sha256_bytes(f.getvalue()), "size": len(f.getvalue())}
        for f in uploaded_files
    ]
    input_hashes = {i["sha256"] for i in inputs_meta}

    # --- Cache check ------------------------------------------------------- #
    if not force:
        cached = telemetry.find_cached_run(input_hashes)
        if cached:
            render_record(
                cached,
                note=(
                    f"♻️ Cached result for these exact files — returned from run "
                    f"`{cached['run_id']}` ({cached.get('timestamp', '')[:19]}). "
                    f"No API call made ($0.00). Tick **Force re-analysis** above to re-run."
                ),
            )
            st.stop()

    try:
        config.require_openai_key()
    except RuntimeError as e:
        st.error(str(e))
        st.stop()

    # --- Upload raw PDFs once; reuse file_ids across all three nodes -------- #
    client = OpenAI()
    file_ids: list[str] = []
    with st.spinner("Uploading offering documents to OpenAI..."):
        try:
            for f in uploaded_files:
                obj = client.files.create(
                    file=(f.name, f.getvalue(), "application/pdf"), purpose="user_data"
                )
                file_ids.append(obj.id)
        except Exception as e:  # noqa: BLE001 - surface any upload error to the UI
            st.error(f"Upload failed: {e}")
            st.stop()

    # --- Run the workflow (analysts execute concurrently) ------------------ #
    run_id = uuid.uuid4().hex[:12]
    with st.spinner("Running Bull + Bear analysts in parallel, then the Referee..."):
        t0 = time.time()
        try:
            state = asyncio.run(backend.arun(file_ids))
        except Exception as e:  # noqa: BLE001
            # Persist the failure too, so it shows up in the Run Explorer for audit.
            wall_s = round(time.time() - t0, 1)
            telemetry.save_run(
                telemetry.RunRecord(
                    run_id=run_id,
                    inputs=inputs_meta,
                    status="failed",
                    error=f"{type(e).__name__}: {e}",
                    total_latency_s=wall_s,
                    audit_log=[f"❌ Analysis failed after {wall_s}s: {e}"],
                )
            )
            st.error(f"Analysis failed (saved as run `{run_id}`): {e}")
            st.stop()
        wall_s = round(time.time() - t0, 1)

    # --- Persist the run --------------------------------------------------- #
    usage_by_node = {u["node"]: u for u in state.get("node_usage", [])}
    record = telemetry.RunRecord(
        run_id=run_id,
        inputs=inputs_meta,
        deal_score=state.get("deal_score"),
        final_report=state.get("final_report", ""),
        analyst_outputs={
            m.name: backend.message_text(m) for m in state.get("analyst_outputs", [])
        },
        web_search_queries=state.get("web_search_queries", []),
        usage=usage_by_node,
        total_cost_usd=round(sum(u.get("cost_usd", 0) for u in usage_by_node.values()), 4),
        total_latency_s=wall_s,
        audit_log=state.get("audit_log", []),
    )
    saved_path = telemetry.save_run(record)

    # --- Present ----------------------------------------------------------- #
    st.markdown("---")
    st.header("📊 Institutional Evaluation Output")
    render_record(asdict(record), note=f"Saved as run `{record.run_id}` (`{saved_path.name}`).")

st.markdown("---")
st.caption(
    "⚠️ For educational purposes only. AI analysis is a supplement, never a "
    "substitute for professional due diligence by qualified attorneys, "
    "accountants, and advisors."
)
