import os
import tempfile
from datetime import datetime

import streamlit as st

from loader import load_pdf, chunk_text
from embedder import get_chroma_collection, store_chunks
from generator import ask_question, ask_general_question

st.set_page_config(page_title="Bemo", page_icon="\U0001F4AC", layout="centered")

USER_NAME = "User"

def greeting():
    hour = datetime.now().hour
    if hour < 12:
        return "Good morning"
    elif hour < 18:
        return "Good afternoon"
    else:
        return "Good evening"

# --- Sidebar: logo + new conversation (centered) ---
with st.sidebar:
    st.markdown(
        """
        <style>
        section[data-testid="stSidebar"] * {
            text-align: center !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stImage"] {
            display: flex !important;
            justify-content: center !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {
            align-items: center !important;
        }
        section[data-testid="stSidebar"] button {
            margin-left: auto !important;
            margin-right: auto !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.image("assets/11.png", width=90)
    st.markdown("### Bemo")
    st.divider()

    if st.button("New conversation", use_container_width=True):
        st.session_state.doc_messages = []
        st.session_state.general_messages = []
        st.session_state.collection = None
        st.session_state.processed_file = None
        st.rerun()

# --- Session state setup ---
if "doc_messages" not in st.session_state:
    st.session_state.doc_messages = []
if "general_messages" not in st.session_state:
    st.session_state.general_messages = []
if "collection" not in st.session_state:
    st.session_state.collection = None
if "processed_file" not in st.session_state:
    st.session_state.processed_file = None
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

_, mid, _ = st.columns([1, 2, 1])
with mid:
    mode = st.radio(
        "Mode",
        ["Chat with document", "General chat"],
        horizontal=True,
        label_visibility="collapsed",
    )

st.write("")

# ======================================================
# MODE 1: Chat with document (RAG)
# ======================================================
if mode == "Chat with document":

    if st.session_state.collection is None:
        st.markdown(
            f"<h1 style='text-align:center;font-size:44px;'>\U0001F4C4 Bring a document</h1>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<p style='text-align:center;color:gray;'>Upload a PDF and ask questions about it \u2014 answers are grounded in your document.</p>",
            unsafe_allow_html=True,
        )
        _, mid2, _ = st.columns([1, 2, 1])
        with mid2:
            uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"], label_visibility="collapsed")

        if uploaded_file is not None and uploaded_file.name != st.session_state.processed_file:
            with st.spinner("Reading and indexing your document..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name

                raw_text = load_pdf(tmp_path)
                chunks = chunk_text(raw_text)

                collection = get_chroma_collection(collection_name="streamlit_docs")

                existing_ids = collection.get()["ids"]
                if existing_ids:
                    collection.delete(ids=existing_ids)

                store_chunks(chunks, source_name=uploaded_file.name, collection=collection)

                st.session_state.collection = collection
                st.session_state.processed_file = uploaded_file.name
                st.session_state.doc_messages = []

                os.remove(tmp_path)
            st.rerun()

    else:
        st.caption(f"Currently loaded: **{st.session_state.processed_file}**")

        for message in st.session_state.doc_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        user_question = st.chat_input("Ask a question about your document...")

        if user_question:
            st.session_state.doc_messages.append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.markdown(user_question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    answer = ask_question(user_question, st.session_state.collection)
                    st.markdown(answer)

            st.session_state.doc_messages.append({"role": "assistant", "content": answer})

# ======================================================
# MODE 2: General chat (no document) — Claude-style home screen
# ======================================================
else:
    if not st.session_state.general_messages:
        st.markdown(
            f"<h1 style='text-align:center;font-size:44px;'>\u2728 {greeting()}, {USER_NAME}</h1>",
            unsafe_allow_html=True,
        )
        st.write("")

        suggestions = [
            "Explain a concept simply",
            "Help me write something",
            "Brainstorm ideas",
            "Debug some code",
        ]

        cols = st.columns(len(suggestions))
        clicked = None
        for col, label in zip(cols, suggestions):
            with col:
                if st.button(label, use_container_width=True):
                    clicked = label

        if clicked:
            st.session_state.pending_prompt = clicked

    for message in st.session_state.general_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_question = st.chat_input("How can I help you?")

    if st.session_state.pending_prompt and not user_question:
        user_question = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if user_question:
        st.session_state.general_messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                history = st.session_state.general_messages[:-1]
                answer = ask_general_question(user_question, history=history)
                st.markdown(answer)

        st.session_state.general_messages.append({"role": "assistant", "content": answer})
        st.rerun()