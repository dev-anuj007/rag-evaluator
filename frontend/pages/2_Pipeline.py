import streamlit as st

from frontend.api_client import (
    create_pipeline,
    delete_pipeline,
    get_chunking_strategies,
    get_embedding_models,
    get_rerankers,
    list_pipelines,
)

st.title("Pipeline Configuration")
st.markdown("Create named pipeline configs combining chunking strategies, embedding models, and rerankers.")

# ── Create pipeline form ──────────────────────────────────────────────────────
with st.expander("Create New Pipeline Config", expanded=True):
    try:
        emb_models = get_embedding_models()
        rerankers = get_rerankers()
        chunking_strats = get_chunking_strategies()

        emb_options = {m["name"]: m["id"] for m in emb_models}
        rerank_options = {r["name"]: r["id"] for r in rerankers}
        chunk_options = {s["name"]: s["id"] for s in chunking_strats}

        with st.form("create_pipeline_form"):
            st.subheader("Basic Info")
            col1, col2 = st.columns(2)
            name = col1.text_input("Pipeline name", placeholder="e.g. BGE-Small + Sentence + Cohere Rerank")
            description = col2.text_input("Description (optional)")

            st.subheader("Embedding Model")
            emb_name = st.selectbox("Embedding model", list(emb_options.keys()))

            st.subheader("Chunking")
            col_c1, col_c2, col_c3 = st.columns(3)
            chunk_name = col_c1.selectbox("Strategy", list(chunk_options.keys()))
            chunk_size = col_c2.slider("Chunk size (tokens)", 64, 2048, 512, step=64)
            chunk_overlap = col_c3.slider("Chunk overlap", 0, 256, 50, step=16)

            st.subheader("Retrieval")
            col_r1, col_r2, col_r3 = st.columns(3)
            retrieval_mode = col_r1.selectbox("Retrieval mode", ["similarity", "mmr"])
            top_k = col_r2.slider("Top-K retrieved chunks", 1, 20, 5)
            similarity_cutoff = col_r3.slider("Similarity cutoff", 0.0, 1.0, 0.0, step=0.05)

            st.subheader("Reranker")
            col_rr1, col_rr2 = st.columns(2)
            rerank_name = col_rr1.selectbox("Reranker", list(rerank_options.keys()))
            top_n = col_rr2.slider("Top-N after reranking", 1, 20, 3)

            st.subheader("LLM")
            llm_model = st.selectbox("LLM model", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"])

            submitted = st.form_submit_button("Create Pipeline", type="primary")

        if submitted:
            if not name:
                st.warning("Pipeline name is required.")
            else:
                payload = {
                    "name": name,
                    "description": description or None,
                    "embedding_model": emb_options[emb_name],
                    "chunking": {
                        "strategy": chunk_options[chunk_name],
                        "chunk_size": chunk_size,
                        "chunk_overlap": chunk_overlap,
                    },
                    "retrieval": {
                        "mode": retrieval_mode,
                        "top_k": top_k,
                        "similarity_cutoff": similarity_cutoff,
                    },
                    "reranker": {
                        "strategy": rerank_options[rerank_name],
                        "top_n": top_n,
                    },
                    "llm_model": llm_model,
                }
                try:
                    pipeline = create_pipeline(payload)
                    st.success(f"Created pipeline **{pipeline['name']}** (`{pipeline['id']}`)")
                except Exception as e:
                    st.error(f"Failed to create pipeline: {e}")

    except Exception as e:
        st.error(f"Could not load configuration options: {e}")

st.markdown("---")

# ── Existing pipelines ────────────────────────────────────────────────────────
st.subheader("Existing Pipelines")
try:
    pipelines = list_pipelines()
    if not pipelines:
        st.info("No pipeline configs yet. Create one above.")
    else:
        for p in pipelines:
            with st.expander(f"⚙️ {p['name']}  —  `{p['id'][:8]}…`"):
                col_info, col_del = st.columns([5, 1])
                with col_info:
                    st.json(p, expanded=False)
                if col_del.button("Delete", key=f"delpipe_{p['id']}"):
                    delete_pipeline(p["id"])
                    st.rerun()
except Exception as e:
    st.error(f"Could not load pipelines: {e}")
