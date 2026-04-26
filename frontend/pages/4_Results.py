import pandas as pd
import streamlit as st

from frontend.api_client import compare_evaluations, get_summary, list_evaluations, list_runs
from frontend.components.charts import comparison_bar, latency_chart, metrics_heatmap

st.title("Results & Comparison")

# ── Summary KPIs ──────────────────────────────────────────────────────────────
try:
    summary = get_summary()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Runs", summary["total_runs"])
    c2.metric("Completed Runs", summary["completed_runs"])
    c3.metric("Total Evaluations", summary["total_evaluations"])
    avg = summary.get("average_score_across_all")
    c4.metric("Avg RAGAS Score", f"{avg:.3f}" if avg else "—")
except Exception as e:
    st.error(f"Could not load summary: {e}")

st.markdown("---")

# ── All Runs ──────────────────────────────────────────────────────────────────
st.subheader("All Runs")
try:
    runs = list_runs()
    if runs:
        run_df = pd.DataFrame(
            [
                {
                    "ID": r["id"][:8],
                    "Full ID": r["id"],
                    "Status": r["status"],
                    "Query": r["query"][:60],
                    "Latency (ms)": round(r["latency_ms"], 1),
                    "Chunks": len(r.get("retrieved_chunks", [])),
                    "Created": r["created_at"][:19],
                }
                for r in runs
            ]
        )
        st.dataframe(run_df.drop(columns=["Full ID"]), use_container_width=True)

        completed_runs = [r for r in runs if r["status"] == "completed" and r["latency_ms"] > 0]
        if completed_runs:
            st.plotly_chart(latency_chart(completed_runs), use_container_width=True)
    else:
        st.info("No runs yet. Use the **Evaluate** page to run a query.")
except Exception as e:
    st.error(f"Could not load runs: {e}")

st.markdown("---")

# ── All Evaluations ───────────────────────────────────────────────────────────
st.subheader("All Evaluations")
try:
    evals = list_evaluations()
    completed_evals = [e for e in evals if e["status"] == "completed"]

    if completed_evals:
        eval_df = pd.DataFrame(
            [
                {
                    "ID": e["id"][:8],
                    "Full ID": e["id"],
                    "Run ID": e["run_id"][:8],
                    "Faithfulness": e["metrics"].get("faithfulness"),
                    "Ans. Relevancy": e["metrics"].get("answer_relevancy"),
                    "Ctx Precision": e["metrics"].get("context_precision"),
                    "Ctx Recall": e["metrics"].get("context_recall"),
                    "Ans. Correctness": e["metrics"].get("answer_correctness"),
                    "Created": e["created_at"][:19],
                }
                for e in completed_evals
            ]
        )
        st.dataframe(eval_df.drop(columns=["Full ID"]), use_container_width=True)

        csv = eval_df.to_csv(index=False).encode()
        st.download_button("Download as CSV", csv, "evaluations.csv", "text/csv")
    else:
        st.info("No completed evaluations yet.")
except Exception as e:
    st.error(f"Could not load evaluations: {e}")

st.markdown("---")

# ── Side-by-side comparison ───────────────────────────────────────────────────
st.subheader("Pipeline Comparison")
try:
    all_evals = list_evaluations()
    completed = [e for e in all_evals if e["status"] == "completed"]

    if len(completed) < 2:
        st.info("Complete at least 2 evaluations to enable comparison.")
    else:
        eval_options = {
            f"{e['id'][:8]}… (run {e['run_id'][:8]}…)": e["id"] for e in completed
        }
        selected_labels = st.multiselect(
            "Select evaluations to compare",
            options=list(eval_options.keys()),
            default=list(eval_options.keys())[:min(4, len(eval_options))],
        )

        if len(selected_labels) >= 2:
            selected_ids = [eval_options[lbl] for lbl in selected_labels]

            with st.spinner("Loading comparison…"):
                rows = compare_evaluations(selected_ids)

            tab_bar, tab_heat = st.tabs(["Bar Chart", "Heatmap"])

            with tab_bar:
                st.plotly_chart(comparison_bar(rows, "average_score"), use_container_width=True)

            with tab_heat:
                st.plotly_chart(metrics_heatmap(rows), use_container_width=True)

            st.subheader("Comparison Table")
            comp_df = pd.DataFrame(
                [
                    {
                        "Pipeline": r["pipeline_name"],
                        "Embedding": r["embedding_model"],
                        "Chunking": r["chunking_strategy"],
                        "Reranker": r["reranker"],
                        "Avg Score": round(r["average_score"], 3),
                        "Latency (ms)": round(r["latency_ms"], 1),
                    }
                    for r in rows
                ]
            )
            st.dataframe(comp_df, use_container_width=True)
except Exception as e:
    st.error(f"Comparison error: {e}")
