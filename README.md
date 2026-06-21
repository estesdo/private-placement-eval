# Multi-Agent PPM Analyst

An adversarial, multi-agent system for evaluating **Private Placement Memorandums
(PPMs)**. Two opposed analysts read the raw offering PDFs in parallel and a
referee adjudicates their cases into a grounded, scored executive memo — served
through Streamlit, orchestrated with LangGraph, powered by OpenAI.

The goal is to counter **compliance bias** — the tendency of a single-prompt LLM
to neutrally agree with an offering's own narrative. Polarized agents with an
arbiter force the assumptions to be stress-tested.

## Architecture

```
        ┌──────────────── Streamlit UI ────────────────┐
        │  upload PDFs → OpenAI Files API (file_ids)    │
        └───────────────────────┬───────────────────────┘
                                 │  (START — parallel fan-out)
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
        🐂 Bull Analyst                  🐻 Bear Analyst     (concurrent;
        (web_search tool)               (web_search tool)     each a tool-using
                 └───────────────┬───────────────┘            agent)
                                 ▼  (fan-in)
                        ⚖️ Referee  (sees docs + both briefs; no web search)
                                 ▼
                  Scored memo  +  persisted run record  →  Run Explorer / Eval
```

### Agentic pattern
This is an **agentic workflow** (predefined control flow), not an autonomous
agent. Precisely:
- **Parallelization / sectioning** — Bull and Bear are isolated, concurrent
  subtasks. The isolation is the debiasing mechanism.
- **Evaluator / synthesizer** — the Referee is a fixed-join aggregator-judge
  (conflict resolution + scoring), *not* a dynamic orchestrator.
- **Tool-augmented agent nodes** — each analyst runs an LLM-directed `web_search`
  loop (executed server-side by the OpenAI Responses API).

### Key design choices
- **Native multimodal PDF ingestion.** Raw PDFs are mounted to the model via the
  Responses API (`use_responses_api=True`, `input_file` blocks) so fee tables,
  waterfalls, and org charts are read visually — not lossily text-extracted.
  Full (non-mini) models are required: mini variants are image-only and don't
  read PDFs reliably.
- **Reasoning models** (`reasoning_effort`, no `temperature`); the Referee runs
  at high effort because adjudication is the hard part.
- **Citations required** — every figure must reference its page, keeping output
  grounded and hallucinations visible.
- **Prompt-cache friendly** — the shared document blocks are placed before
  role-specific text so the ~130K doc-token prefix is cache-eligible across nodes
  (best-effort; the Referee, running after the analysts, benefits most).

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

### Environment
The app needs `OPENAI_API_KEY`. It loads, in order:
1. a parent `../.env` (when run inside the `ai-lab` workspace), then
2. a local `.env` here (overrides), or a real `OPENAI_API_KEY` env var.

Optional observability:
- `LANGCHAIN_TRACING_V2=true` + `LANGCHAIN_API_KEY=...` streams full per-node
  traces to LangSmith (no code changes).

Model overrides (optional): `PPM_ANALYST_MODEL`, `PPM_REFEREE_MODEL`,
`PPM_ANALYST_EFFORT`, `PPM_REFEREE_EFFORT`.

## Run

```bash
uv run streamlit run app.py
```

- **Analyze** (main page): upload up to 2 PDFs (≤50MB total), run the workflow,
  read the scored memo, audit trail, and per-node cost/token telemetry.
- **Run Explorer** (sidebar page): browse every persisted run, inspect the full
  Bull/Bear/Referee outputs and telemetry, and run the eval harness on demand.

## Observability & Eval

Every analysis writes one JSON record to `runs/<id>.json` (gitignored): tokens,
cached-token %, cost, latency, the full agent outputs, the parsed score, and
provenance (git SHA, prompt-file hashes, input-file hashes — never raw PDF bytes).

The offline eval harness scores persisted runs:

```bash
uv run python eval/eval_runs.py --all       # or a single <run_id>
```

- **groundedness** — LLM-as-judge: are the memo's claims cited and consistent
  with the briefs? (citation/consistency proxy — see the note in `eval_runs.py`)
- **coverage** — did each analyst hit its required framework sections?
- **score_consistency** — variance of the score across runs on the same documents.

## Proprietary prompts

Analyst evaluation criteria can be proprietary. The mechanism:

- Committed `prompts/*.md` are **generic, public-safe** baselines with a
  placeholder note — the project builds and runs on these out of the box.
- Drop your proprietary content into `prompts/<name>.local.md`
  (e.g. `prompts/bull_analyst_skills.local.md`). These are **gitignored** and
  override the committed file at runtime. Provenance hashing records which version
  (`base` vs `local`) produced each run.

Nothing in `prompts/*.local.md`, `runs/`, or `.env` is ever committed.

## Disclaimer

For educational purposes only. AI analysis is a supplement, never a substitute
for professional due diligence by qualified attorneys, accountants, and advisors.
