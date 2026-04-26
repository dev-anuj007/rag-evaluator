import streamlit as st

st.set_page_config(
    page_title="RAG Evaluator",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

from frontend.components.sidebar import render_sidebar  # noqa: E402

pg = st.navigation(
    [
        st.Page("pages/0_Home.py", title="Home", icon="🏠"),
        st.Page("pages/1_Upload.py", title="Upload", icon="📄"),
        st.Page("pages/2_Pipeline.py", title="Pipeline", icon="⚙️"),
        st.Page("pages/3_Evaluate.py", title="Evaluate", icon="🔍"),
        st.Page("pages/4_Results.py", title="Results", icon="📊"),
    ]
)

render_sidebar()
pg.run()
