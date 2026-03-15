import streamlit as st

from app.ingestion import ingest_file_to_chunks, SUPPORTED_EXTENSIONS
from app.rag_pipeline import generate_answer, index_chunks


st.set_page_config(page_title="RAG System", layout="wide")


def init_session_state():
    if "chat_history" not in st.session_state:
        # List of (user_message, assistant_message) tuples
        st.session_state["chat_history"] = []
    if "ingested_files" not in st.session_state:
        st.session_state["ingested_files"] = set()


def sidebar():
    st.sidebar.title("Document Ingestion")
    st.sidebar.write(
        "Upload PDF or TXT documents. They will be chunked, embedded, "
        "and stored in the vector database."
    )

    uploaded_files = st.sidebar.file_uploader(
        "Upload documents",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
    )

    if uploaded_files:
        for uploaded in uploaded_files:
            filename = uploaded.name
            if filename in st.session_state["ingested_files"]:
                st.sidebar.success(f"{filename} already ingested.")
                continue

            with st.spinner(f"Ingesting {filename}..."):
                file_bytes = uploaded.read()
                chunks, metadatas = ingest_file_to_chunks(
                    file_bytes=file_bytes,
                    filename=filename,
                    chunk_size=800,
                    chunk_overlap=120,
                )
                index_chunks(chunks, metadatas)

            st.session_state["ingested_files"].add(filename)
            st.sidebar.success(f"Ingested {filename} with {len(chunks)} chunks.")


def render_chat():
    st.title("Retrieval-Augmented Generation (RAG) Demo")
    st.write(
        "Ask questions about your uploaded documents. "
        "Answers are grounded in retrieved context and include citations."
    )

    if st.session_state["chat_history"]:
        st.subheader("Conversation")
        for user_msg, assistant_msg in st.session_state["chat_history"]:
            st.markdown(f"**You:** {user_msg}")
            st.markdown(f"**Assistant:** {assistant_msg}")
            st.markdown("---")

    st.subheader("Ask a question")
    question = st.text_input("Your question", value="", key="question_input")

    col1, col2 = st.columns([1, 3])
    with col1:
        use_hybrid = st.checkbox("Hybrid retrieval", value=True)

    if st.button("Submit", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
            return

        # Use only the last 3 turns for conversation memory
        chat_history = st.session_state["chat_history"][-3:]

        with st.spinner("Generating answer..."):
            result = generate_answer(
                question=question,
                chat_history=chat_history,
                top_k=3,
                use_hybrid=use_hybrid,
            )

        answer = result["answer"]
        sources = result["sources"]

        st.markdown("### Answer")
        st.write(answer)

        st.markdown("### Sources")
        if not sources:
            st.write("No sources found.")
        else:
            for s in sources:
                st.write(
                    f"- **File:** {s.get('filename', 'unknown')}, "
                    f"**Page:** {s.get('page_number', '?')}, "
                    f"**Chunk:** {s.get('chunk_id', '?')}"
                )

        st.session_state["chat_history"].append((question, answer))


def main():
    init_session_state()
    sidebar()
    render_chat()


if __name__ == "__main__":
    main()

