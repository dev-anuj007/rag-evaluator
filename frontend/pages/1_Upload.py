import streamlit as st

from frontend.api_client import (
    delete_document,
    get_embedding_models,
    list_documents,
    upload_document,
)

st.title("Upload Document")
st.markdown("Upload a file and select the embedding model that will be used to index it.")

# ── Embedding model selection ─────────────────────────────────────────────────
st.subheader("Embedding Model")
try:
    models = get_embedding_models()
    model_options = {m["name"]: m["id"] for m in models}
    selected_model_name = st.selectbox(
        "Select embedding model",
        options=list(model_options.keys()),
        help="Local (HuggingFace) models run without an API key. OpenAI/Cohere require keys in .env",
    )
    selected_model_id = model_options[selected_model_name]
    chosen = next(m for m in models if m["id"] == selected_model_id)
    st.caption(
        f"Dimensions: **{chosen['dimensions']}** | "
        f"Provider: **{chosen['provider']}** | "
        f"API key required: **{'Yes' if chosen['requires_api_key'] else 'No'}**"
    )
except Exception as e:
    st.error(f"Could not fetch embedding models: {e}")
    selected_model_id = "huggingface/BAAI/bge-small-en-v1.5"

st.markdown("---")

# ── File upload ───────────────────────────────────────────────────────────────
st.subheader("File Upload")
uploaded = st.file_uploader(
    "Choose a file",
    type=["pdf", "txt", "md", "docx"],
    help="Supported formats: PDF, TXT, Markdown, DOCX",
)

if uploaded:
    col_meta, col_btn = st.columns([3, 1])
    with col_meta:
        st.write(f"**{uploaded.name}** ({uploaded.size:,} bytes, `{uploaded.type}`)")
    with col_btn:
        if st.button("Upload & Register", type="primary"):
            with st.spinner("Uploading…"):
                try:
                    doc = upload_document(uploaded.read(), uploaded.name, uploaded.type)
                    st.success(f"Uploaded: **{doc['filename']}** (ID: `{doc['id']}`)")
                    st.session_state["last_uploaded_doc"] = doc
                    st.session_state["selected_embedding_model"] = selected_model_id
                except Exception as e:
                    st.error(f"Upload failed: {e}")

st.markdown("---")

# ── Existing documents ────────────────────────────────────────────────────────
st.subheader("Uploaded Documents")
try:
    docs = list_documents()
    if not docs:
        st.info("No documents uploaded yet.")
    else:
        for doc in docs:
            with st.expander(f"📄 {doc['filename']}  —  `{doc['id'][:8]}…`"):
                c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
                c1.write(f"**ID:** `{doc['id']}`")
                c2.write(f"**Size:** {doc['size_bytes']:,} bytes")
                c3.write(f"**Uploaded:** {doc['created_at'][:19]}")
                if c4.button("Delete", key=f"del_{doc['id']}"):
                    delete_document(doc["id"])
                    st.rerun()
except Exception as e:
    st.error(f"Could not load documents: {e}")
