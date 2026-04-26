import streamlit as st

st.title("RAG Evaluator")
st.markdown(
    """
A tool for benchmarking and comparing **RAG pipeline configurations** — different chunking styles,
embedding models, and rerankers — scored with [RAGAS](https://docs.ragas.io) metrics.

---

### Workflow

| Step | Page | What you do |
|------|------|-------------|
| 1 | **Upload** | Upload a document and choose an embedding model |
| 2 | **Pipeline** | Create a named pipeline config (chunking + reranker) |
| 3 | **Evaluate** | Send a query, get a response, run RAGAS evaluation |
| 4 | **Results** | Compare evaluations across pipeline configurations |

---
"""
)

try:
    from frontend.api_client import get_summary

    summary = get_summary()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Runs", summary["total_runs"])
    col2.metric("Completed Runs", summary["completed_runs"])
    col3.metric("Total Evaluations", summary["total_evaluations"])
    avg = summary.get("average_score_across_all")
    col4.metric("Avg RAGAS Score", f"{avg:.3f}" if avg else "—")
except Exception as e:
    st.info("Start the FastAPI backend to see live stats.")
    st.caption(f"Error: {e}")
