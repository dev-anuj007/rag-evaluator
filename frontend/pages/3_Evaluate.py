import time

import streamlit as st

from frontend.api_client import (
    create_evaluation,
    create_run,
    get_evaluation,
    get_run,
    list_documents,
    list_pipelines,
)
from frontend.components.charts import metrics_radar

st.title("Evaluate")
st.markdown("Run a query against a document/pipeline pair, then score the result with RAGAS.")

# ── Select document & pipeline ────────────────────────────────────────────────
st.subheader("1. Select Document & Pipeline")
col_d, col_p = st.columns(2)

try:
    docs = list_documents()
    doc_options = {f"{d['filename']}  ({d['id'][:8]}…)": d["id"] for d in docs}
    if not doc_options:
        col_d.warning("No documents found. Go to **Upload** first.")
        st.stop()
    doc_label = col_d.selectbox("Document", list(doc_options.keys()))
    selected_doc_id = doc_options[doc_label]
except Exception as e:
    col_d.error(f"Could not load documents: {e}")
    st.stop()

try:
    pipelines = list_pipelines()
    pipe_options = {f"{p['name']}  ({p['id'][:8]}…)": p["id"] for p in pipelines}
    if not pipe_options:
        col_p.warning("No pipelines found. Go to **Pipeline** first.")
        st.stop()
    pipe_label = col_p.selectbox("Pipeline config", list(pipe_options.keys()))
    selected_pipe_id = pipe_options[pipe_label]
except Exception as e:
    col_p.error(f"Could not load pipelines: {e}")
    st.stop()

# ── Query input ───────────────────────────────────────────────────────────────
st.subheader("2. Ask a Question")
query = st.text_area("Query", placeholder="What is the main conclusion of the document?", height=80)
ground_truth = st.text_area(
    "Ground truth answer (optional — required for context_recall / answer_correctness)",
    height=60,
)

# ── RAGAS metrics selection ───────────────────────────────────────────────────
st.subheader("3. Select RAGAS Metrics")
all_metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]
selected_metrics = st.multiselect(
    "Metrics to compute",
    options=all_metrics,
    default=["faithfulness", "answer_relevancy", "context_precision"],
    help="context_recall and answer_correctness require a ground truth answer.",
)

st.markdown("---")

# ── Run & Evaluate ────────────────────────────────────────────────────────────
if st.button("Run Query & Evaluate", type="primary", disabled=not query):
    # Step 1: create run
    with st.status("Running RAG pipeline…", expanded=True) as status:
        try:
            run_payload = {
                "document_id": selected_doc_id,
                "pipeline_config_id": selected_pipe_id,
                "query": query,
                "ground_truth": ground_truth or None,
            }
            run = create_run(run_payload)
            run_id = run["id"]
            st.write(f"Run submitted (`{run_id[:8]}…`). Waiting for completion…")

            # Poll until done
            for _ in range(120):
                time.sleep(2)
                run = get_run(run_id)
                if run["status"] in ("completed", "failed"):
                    break

            if run["status"] == "failed":
                status.update(label="Run failed", state="error")
                st.error(f"Error: {run.get('error')}")
                st.stop()

            status.update(label="Run completed!", state="complete")

        except Exception as e:
            st.error(f"Run failed: {e}")
            st.stop()

    # Step 2: show response
    st.subheader("Response")
    st.markdown(f"> {run['response']}")

    chunks = run.get("retrieved_chunks", [])
    with st.expander(f"Retrieved chunks ({len(chunks)})"):
        for i, chunk in enumerate(chunks, 1):
            st.markdown(f"**Chunk {i}** (score: `{chunk['score']:.4f}`)")
            st.text(chunk["text"][:600] + ("…" if len(chunk["text"]) > 600 else ""))
            st.markdown("---")

    # Step 3: evaluate
    if selected_metrics:
        with st.status("Running RAGAS evaluation…", expanded=True) as eval_status:
            try:
                eval_result = create_evaluation(run_id, selected_metrics)
                eval_id = eval_result["id"]
                st.write(f"Evaluation submitted (`{eval_id[:8]}…`). Waiting…")

                for _ in range(120):
                    time.sleep(2)
                    eval_result = get_evaluation(eval_id)
                    if eval_result["status"] in ("completed", "failed"):
                        break

                if eval_result["status"] == "failed":
                    eval_status.update(label="Evaluation failed", state="error")
                    st.error(f"Error: {eval_result.get('error')}")
                else:
                    eval_status.update(label="Evaluation complete!", state="complete")
            except Exception as e:
                st.error(f"Evaluation error: {e}")
                st.stop()

        # Step 4: show scores
        st.subheader("RAGAS Scores")
        metrics_dict = eval_result["metrics"]
        scored = {k: v for k, v in metrics_dict.items() if v is not None}

        if not scored:
            error_detail = eval_result.get("error") or "Unknown error — check the backend logs."
            st.error(f"Evaluation completed but returned no scores.\n\n**Reason:** {error_detail}")
        else:
            metric_cols = st.columns(len(scored))
            for col, (metric, score) in zip(metric_cols, scored.items()):
                col.metric(metric.replace("_", " ").title(), f"{score:.3f}")

        if len(scored) >= 3:
            st.plotly_chart(metrics_radar(scored), use_container_width=True)

        st.session_state["last_eval_id"] = eval_id
        st.info("Evaluation saved. Head to **Results** to compare across pipeline configurations.")
