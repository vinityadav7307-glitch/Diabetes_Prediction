"""Streamlit entry point.

Run from the project root:
    streamlit run app/streamlit_app.py
"""
import streamlit as st

import ui

st.set_page_config(page_title=ui.APP_NAME, page_icon=":material/monitor_heart:",
                   layout="wide", initial_sidebar_state="auto")

pages = [
    st.Page("views/home.py", title="Home", icon=":material/home:", url_path="home", default=True),
    st.Page("views/project.py", title="Project", icon=":material/account_tree:", url_path="project"),
    st.Page("views/predict.py", title="Check risk", icon=":material/stethoscope:", url_path="predict"),
    st.Page("views/performance.py", title="Model performance", icon=":material/monitoring:",
            url_path="performance"),
    st.Page("views/explorer.py", title="Data explorer", icon=":material/analytics:",
            url_path="explorer"),
    st.Page("views/about.py", title="About", icon=":material/info:", url_path="about"),
]

navigation = st.navigation(pages)
ui.inject_css()
with st.sidebar:
    ui.sidebar_note()
navigation.run()
ui.footer()
