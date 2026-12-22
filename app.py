import tempfile
from pathlib import Path

import streamlit as st

from core_logic import build_graph
from ingestion import parse_file
from rag_engine import RagEngine

st.set_page_config(page_title="Agentic multimodal RAG", layout="wide")

@st.cache_resource
def load():   # one Qdrant client per process
    engine = RagEngine()
    return engine, build_graph(engine)

engine, graph = load()
st.title("Ask your documents")
st.session_state.setdefault("messages", [])

with st.sidebar:
    files = st.file_uploader("Add documents or diagrams", accept_multiple_files=True,
                             type=["pdf", "docx", "png", "jpg", "jpeg", "txt", "md"])
    if st.button("Index files", disabled=not files):
        for f in files:
            with st.spinner(f"Reading {f.name}"), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / Path(f.name).name
                path.write_bytes(f.getvalue())
                try:
                    n = engine.index(parse_file(str(path), f.name))
                    st.success(f"{f.name}: {n} chunks indexed")
                except Exception as e:
                    st.error(f"{f.name} failed: {e}. Check that Ollama is running.")
    if st.button("Clear chat"):
        st.session_state.messages = []

for m in st.session_state.messages:
    st.chat_message(m["role"]).markdown(m["content"])

if question := st.chat_input("Ask about your documents"):
    history = "\n".join(f"{m['role']}: {m['content'][:500]}"
                        for m in st.session_state.messages[-4:])
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching and checking"):
                out = graph.invoke({"question": question, "history": history})
        except Exception as e:
            st.error(f"Could not answer: {e}. Check that Ollama is running.")
            st.stop()
        st.markdown(out["answer"])
        if not out["grounded"]:
            st.warning("This answer may not be fully supported by the sources.")
        with st.expander("Agent steps"):
            st.write(out["trace"])
        with st.expander("Sources"):
            for i, d in enumerate(out["relevant"], 1):
                st.caption(f"[{i}] {d['source']}, page {d['page']} ({d['type']})")
                st.text(d["text"])
    st.session_state.messages += [{"role": "user", "content": question},
                                  {"role": "assistant", "content": out["answer"]}]
