"""Streamlit chat interface (100% local): streamlit run app.py"""
import os

import streamlit as st

import rag
import pipeline
from chatbot_core import DB_PATH, MODEL, check_ollama

st.set_page_config(page_title="Boussole", page_icon="📊")
st.title("📊 Boussole")
docs_state = "document RAG enabled" if rag.index_exists() else "RAG disabled (run ingest_docs.py)"
st.caption(f"100% local · Ollama model: {MODEL} · {docs_state}")

if not os.path.exists(DB_PATH):
    st.error(f"Database '{DB_PATH}' not found. First run: python load_data.py <file.csv>")
    st.stop()

ok, msg = check_ollama()
if not ok:
    st.error(msg)
    st.stop()

EXAMPLES = [
    "Which products were sold today?",
    "Top 10 best-selling products",
    "Revenue by region this month",
    "What is the maximum discount I can give a returning customer?",
    "What should I say to a customer who thinks the price is too high?",
    "Selling points for the Furniture category, and how much revenue has it made?",
]

if "history" not in st.session_state:
    st.session_state.history = []  # [{"role", "content", "queries", "sources"}]
    st.session_state.session_id = None

with st.sidebar:
    st.subheader("Examples")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex
    if st.button("New conversation", use_container_width=True):
        st.session_state.history = []
        st.session_state.session_id = None
        st.rerun()


def show_details(queries, sources):
    for sql, df in queries:
        with st.expander("SQL query and result"):
            st.code(sql, language="sql")
            st.dataframe(df, use_container_width=True)
    if sources:
        with st.expander("Document sources"):
            for s in sources:
                st.markdown(f"**{s['source']}** — {s['heading']} (similarity {s['score']:.2f})")
                st.caption(s["text"])


for m in st.session_state.history:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_details(m.get("queries", []), m.get("sources", []))

prompt = st.chat_input("Ask a question about sales or sales rules…") \
    or st.session_state.pop("pending", None)

if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Analyzing…"):
            try:
                r = pipeline.respond(prompt, st.session_state.session_id)
                st.session_state.session_id = r["session_id"]
                text, queries, sources = (r["text"] or f"Error: {r['error']}"), r["queries"], r["sources"]
                if r["standalone"] != prompt:
                    st.caption(f"Understood as: {r['standalone']}")
                if queries:
                    st.caption("Numbers verified ✅" if r["verified"] else f"⚠️ Unsupported numbers: {', '.join(r['unsupported'])}")
            except Exception as e:
                text, queries, sources = f"Error: {e}", [], []
        st.markdown(text)
        show_details(queries, sources)
    st.session_state.history.append(
        {"role": "assistant", "content": text, "queries": queries, "sources": sources}
    )
