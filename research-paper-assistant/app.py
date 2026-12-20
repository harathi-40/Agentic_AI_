"""Streamlit interface for local search and optional Groq Q&A."""
import hashlib
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from paper import read_pages, search

load_dotenv()
st.set_page_config(page_title="Research Paper Assistant", layout="centered")
st.title("Research Paper Assistant")
mode = st.radio("Mode", ["Local search", "AI chat"], index=int(os.getenv("PAPER_START_AI") == "1"), horizontal=True)
ai = mode == "AI chat"
if ai:
    st.caption("Groq receives your question, retrieved passages and recent conversation. "
               "Use public papers only. The first run downloads a local embedding model.")
else:
    st.caption("Find passages by keyword. Local search does not generate answers.")
sample = st.checkbox("Try the included sample paper", value=True)
if sample:
    data = Path(__file__).with_name("sample.pdf").read_bytes()
    st.caption("Synthetic example · Try asking “How many labels did the team review?”")
else:
    upload = st.file_uploader("Choose a text-based research paper", type="pdf")
    data = upload.getvalue() if upload else b""

state = st.session_state
identity = (mode, hashlib.sha256(data).hexdigest())
if state.get("identity") != identity:
    old = state.pop("store", None)
    if old is not None:
        old.delete_collection()
    state.pop("pages", None)
    state.turns = []
    state.identity = identity
if not data:
    st.stop()
if len(data) > 10 * 1024 * 1024:
    st.error("Choose a PDF under 10 MB.")
    st.stop()

if not ai:
    if "pages" not in state:
        try:
            state.pages = read_pages(data)
        except ValueError as error:
            st.error(str(error))
            st.stop()
        except Exception:
            st.error("Cannot read this PDF. Try an unlocked text-based paper.")
            st.stop()
    query = st.text_input("Search the paper", key="search-" + identity[1])
    if query.strip():
        hits = search(state.pages, query)
        if not hits:
            st.info("No matching passages. Try a different keyword.")
        for _, page, passage in hits:
            st.subheader(f"Page {page}")
            st.text(passage)
    st.stop()

key = os.getenv("GROQ_API_KEY")
if not key:
    try:
        key = st.secrets["GROQ_API_KEY"]
    except (KeyError, FileNotFoundError):
        pass
if not key:
    st.info("Set GROQ_API_KEY in .env and restart, or select Local search.")
    st.stop()

try:
    from rag import answer, build_retriever
    if "store" not in state:
        with st.spinner("Indexing the paper..."):
            state.store, state.total, state.chunks = build_retriever(data)
except ImportError:
    st.error("Install the full dependencies from requirements.txt and restart.")
    st.stop()
except ValueError as error:
    st.error(str(error))
    st.stop()
except Exception:
    st.error("Indexing failed. Check PDF readability and embedding model availability.")
    st.stop()

st.caption(f"{state.total} pages · {state.chunks} chunks · Verify answers against the excerpts.")
if st.button("Clear conversation"):
    state.turns = []


def show_reply(reply, excerpts):
    with st.chat_message("assistant"):
        st.text(reply)
        with st.expander("Retrieved passages"):
            for page, passage in excerpts:
                st.write(f"Page {page}")
                st.text(passage)


history = []
for previous, response, sources in state.turns:
    st.chat_message("user").text(previous)
    show_reply(response, sources)
    history.extend([("human", previous), ("ai", response)])
question = st.chat_input("Ask about the paper", max_chars=1200)
if question and question.strip():
    st.chat_message("user").text(question)
    try:
        with st.spinner("Checking the paper..."):
            response, sources = answer(state.store, question, history, key)
    except Exception:
        st.error("Could not answer. Check your Groq key, model, network and quota.")
        st.stop()
    state.turns.append((question, response, sources))
    show_reply(response, sources)
