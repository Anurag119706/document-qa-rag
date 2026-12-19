import os
import tempfile

import streamlit as st

from loader import load_and_split
from rag import ask
from vectorstore import build_index

st.set_page_config(page_title="Document Q&A")
st.title("Document Q&A Assistant")

if "db" not in st.session_state:
    st.session_state.db = None
    st.session_state.history = []
    st.session_state.file_name = None

uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded and uploaded.name != st.session_state.file_name:
    with st.spinner("Indexing document..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.read())
            path = tmp.name
        chunks = load_and_split(path)
        st.session_state.db = build_index(chunks)
        os.remove(path)
        st.session_state.file_name = uploaded.name
        st.session_state.history = []
    st.success(f"Indexed {len(chunks)} chunks from {uploaded.name}")

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        for s in msg.get("sources", []):
            with st.expander(f"Page {s['page']} (score {s['score']})"):
                st.write(s["text"])

question = st.chat_input("Ask a question about the document")

if question:
    if st.session_state.db is None:
        st.warning("Upload a PDF first.")
    else:
        st.session_state.history.append({"role": "user", "content": question})
        with st.spinner("Thinking..."):
            answer, sources = ask(st.session_state.db, question)
        st.session_state.history.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
        st.rerun()