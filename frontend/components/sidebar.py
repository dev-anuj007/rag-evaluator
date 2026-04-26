import streamlit as st


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("---")
        _render_backend_status()


def _render_backend_status() -> None:
    import os

    import httpx

    backend_url = os.getenv("BACKEND_URL", "http://localhost:8000")
    try:
        r = httpx.get(f"{backend_url}/health", timeout=3)
        if r.status_code == 200:
            st.success("Backend: connected", icon="✅")
        else:
            st.warning(f"Backend: HTTP {r.status_code}", icon="⚠️")
    except Exception:
        st.error("Backend: unreachable", icon="❌")
        st.caption(f"Expected at {backend_url}")
