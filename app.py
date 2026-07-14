import os
import streamlit as st

st.set_page_config(page_title="Fish Farming Chatbot", page_icon="🐟", layout="centered")

st.title("🐟 Fish Farming Chatbot")
st.caption("Ask questions about fish farming and fish diseases")

# Keep full chat in session until the browser page is refreshed
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! I'm your fish farming assistant. Ask me anything about farming practices or fish diseases.",
            "images": [],
        }
    ]


def build_chat_history(messages, max_turns=8):
    """Format prior messages for the model (excludes the latest user message)."""
    prior = messages[:-1] if messages else []
    lines = []
    for msg in prior:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        # Skip the initial greeting to save tokens
        if role == "assistant" and "fish farming assistant" in content.lower():
            continue
        label = "User" if role == "user" else "Assistant"
        lines.append(f"{label}: {content}")
    # Keep only the most recent turns
    if len(lines) > max_turns * 2:
        lines = lines[-(max_turns * 2) :]
    return "\n".join(lines) if lines else "None"


@st.cache_resource(show_spinner="Preparing documents and images (first run may take a while)...")
def get_qa_chain():
    """Load vector store, extract PDF images, and build Q&A chain. (v4: chat memory)"""
    from main import (
        load_vector_store,
        create_qa_chain,
        load_documents,
        split_documents,
        create_vector_store,
        extract_pdf_images,
    )
    from config import DOCUMENTS_DIR

    extract_pdf_images(DOCUMENTS_DIR)

    vectorstore = load_vector_store()
    if vectorstore is None:
        documents = load_documents(DOCUMENTS_DIR)
        if not documents:
            raise FileNotFoundError(
                f"No PDF files found in '{DOCUMENTS_DIR}'. Add PDFs there, then refresh."
            )
        chunks = split_documents(documents)
        vectorstore = create_vector_store(chunks)

    return create_qa_chain(vectorstore)


def _show_message(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for img_path in message.get("images", []):
            if img_path and os.path.exists(img_path):
                st.image(img_path, use_container_width=True)


with st.sidebar:
    st.markdown("**Chat**")
    st.caption("Conversation is kept until you refresh the page.")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hi! I'm your fish farming assistant. Ask me anything about farming practices or fish diseases.",
                "images": [],
            }
        ]
        st.rerun()


# Show full chat history from session
for message in st.session_state.messages:
    _show_message(message)

# Chat input at the bottom
if prompt := st.chat_input("Ask about fish farming..."):
    st.session_state.messages.append(
        {"role": "user", "content": prompt, "images": []}
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    chat_history = build_chat_history(st.session_state.messages)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                from main import ask_question

                qa_chain = get_qa_chain()
                result = ask_question(
                    qa_chain,
                    prompt.strip(),
                    chat_history=chat_history,
                )
                answer = result["answer"]
                images = result.get("images", [])
            except Exception as e:
                answer = f"Sorry, something went wrong: {e}"
                images = []

        st.markdown(answer)
        for img_path in images:
            if img_path and os.path.exists(img_path):
                st.image(img_path, use_container_width=True)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "images": images}
    )
