import os
import tempfile

import streamlit as st

from loader import load_pdf, chunk_text
from embedder import get_chroma_collection, store_chunks
from generator import ask_question, ask_general_question

st.set_page_config(page_title="RAG Document Chatbot", page_icon="💬")
st.title("💬 Chatbot")

# --- Mode toggle ---
mode = st.radio(
    "Mode",
    ["📄 Chat with document", "🌐 General chat"],
    horizontal=True,
)

if mode == "📄 Chat with document":
    st.caption("Upload a PDF and ask questions about it — answers are grounded in your document.")
else:
    st.caption("Chat freely — answers come from the model's general knowledge, no document needed.")

# --- Session state setup ---
if "doc_messages" not in st.session_state:
    st.session_state.doc_messages = []
if "general_messages" not in st.session_state:
    st.session_state.general_messages = []
if "collection" not in st.session_state:
    st.session_state.collection = None
if "processed_file" not in st.session_state:
    st.session_state.processed_file = None

# ======================================================
# MODE 1: Chat with document (RAG)
# ======================================================
if mode == "📄 Chat with document":

    with st.sidebar:
        st.header("📄 Document")
        uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

        if uploaded_file is not None and uploaded_file.name != st.session_state.processed_file:
            with st.spinner("Reading and indexing your document... this may take a moment."):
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

            st.success(f"Indexed **{uploaded_file.name}** ({len(chunks)} chunks). Ask away!")

        elif st.session_state.processed_file:
            st.info(f"Currently loaded: **{st.session_state.processed_file}**")

    for message in st.session_state.doc_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if st.session_state.collection is None:
        st.info("👈 Upload a PDF in the sidebar to get started.")
    else:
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
# MODE 2: General chat (no document)
# ======================================================
else:
    for message in st.session_state.general_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_question = st.chat_input("Ask me anything...")

    if user_question:
        st.session_state.general_messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Pass prior turns (excluding the message we just added) as history
                history = st.session_state.general_messages[:-1]
                answer = ask_general_question(user_question, history=history)
                st.markdown(answer)

        st.session_state.general_messages.append({"role": "assistant", "content": answer})