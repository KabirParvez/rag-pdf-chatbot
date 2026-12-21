from pathlib import Path
import streamlit as st
from rag import ask, db, extract_facts
from smalltalk import handle
from groq import RateLimitError
from uploads import build_store

@st.cache_resource
def get_docs():
    return sorted({Path(m["source"]).name for m in db.get()["metadatas"]})

st.set_page_config(page_title="RAG PDF Chatbot")
st.title("Chat with your PDFs")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "history" not in st.session_state:
    st.session_state.history = []
if "profile" not in st.session_state:
    st.session_state.profile = {}

with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Upload a PDF to chat with", type="pdf")
    if uploaded is None:
        st.session_state.pop("upload_store", None)
        st.session_state.pop("upload_name", None)
    elif st.session_state.get("upload_name") != uploaded.name:
        try:
            with st.spinner("Reading and indexing your PDF..."):
                st.session_state.upload_store = build_store(uploaded.getvalue(), uploaded.name)
            st.session_state.upload_name = uploaded.name
            st.session_state.history = []
        except ValueError as e:
            st.error(str(e))
        except Exception:
            st.error("Couldn't index that PDF. It may be too large, or the embedding limit was hit. Try again in a minute.")

active_store = st.session_state.get("upload_store")
active_name = st.session_state.get("upload_name")
st.caption(f"Chatting with: {active_name}" if active_store else "Chatting with: the sample papers")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            st.caption("Sources: " + ", ".join(m["sources"]))

if question := st.chat_input("Ask about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
        reply = handle(question, st.session_state.profile, [active_name] if active_store else get_docs(), extract=extract_facts)
    if reply:
        with st.chat_message("assistant"):
            st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.stop()
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching..."):
                result = ask(question, st.session_state.history, store=active_store)
        except RateLimitError:
            st.session_state.messages.pop()
            st.error("The language model's rate limit was reached. Please wait a minute and try again.")
            st.stop()
        except Exception:
            st.session_state.messages.pop()
            st.error("Something went wrong while answering. Please try again.")
            st.stop()
        st.markdown(result["answer"])
        sources = [f"{Path(s).name} p.{p}" for s, p in result["sources"]]
        if sources:
            st.caption("Sources: " + ", ".join(sources))

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "sources": sources}
    )
    if sources:
        st.session_state.history.append((question, result["answer"]))