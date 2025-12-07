"""Standalone Streamlit app for Hugging Face Spaces (no API required)."""
import streamlit as st
import tempfile
from pathlib import Path
from typing import List
import os

# Import RAG components directly
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings
from src.ingestion import DocumentLoader, AdvancedChunker
from src.retrieval import VectorStoreManager, HybridRetriever
from src.generation import RAGChain
from src.storage import get_storage

# Configure page
st.set_page_config(
    page_title="SourceTrace - RAG System",
    page_icon="🔍",
    layout="wide",
)

# Initialize session state
if "vector_store_manager" not in st.session_state:
    st.session_state.vector_store_manager = None
if "hybrid_retriever" not in st.session_state:
    st.session_state.hybrid_retriever = None
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "all_chunks" not in st.session_state:
    st.session_state.all_chunks = []


def process_files(uploaded_files, chunk_size: int, chunk_overlap: int):
    """Process uploaded files and create vector store."""
    try:
        # Get Supabase storage
        storage = get_storage()

        # Save files temporarily
        temp_dir = Path(tempfile.mkdtemp())
        saved_files = []

        for uploaded_file in uploaded_files:
            # Read file content
            content = uploaded_file.read()

            # Upload to Supabase
            try:
                public_url = storage.upload_file(content, uploaded_file.name)
                st.success(f"✅ Uploaded {uploaded_file.name} to Supabase")
            except Exception as e:
                st.warning(f"⚠️ Supabase upload failed: {e}")

            # Save temporarily for processing
            file_path = temp_dir / uploaded_file.name
            with open(file_path, "wb") as f:
                f.write(content)
            saved_files.append(file_path)

        # Load documents
        loader = DocumentLoader()
        documents = []
        for file_path in saved_files:
            docs = loader.load_file(file_path)
            documents.extend(docs)

        # Chunk documents
        chunker = AdvancedChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        chunks = chunker.chunk_documents(documents)

        # Create vector store
        vector_store_manager = VectorStoreManager(collection_name="rag_documents")
        vectorstore = vector_store_manager.create_vectorstore(chunks, persist=True)

        # Initialize hybrid retriever
        hybrid_retriever = HybridRetriever(
            vectorstore=vectorstore,
            documents=chunks,
            alpha=settings.hybrid_search_weight,
        )

        # Initialize RAG chain
        rag_chain = RAGChain()

        # Store in session state
        st.session_state.vector_store_manager = vector_store_manager
        st.session_state.hybrid_retriever = hybrid_retriever
        st.session_state.rag_chain = rag_chain
        st.session_state.all_chunks = chunks

        return len(documents), len(chunks)

    except Exception as e:
        raise e


def query_documents(question: str, top_k: int, search_method: str, alpha: float):
    """Query the RAG system."""
    if st.session_state.hybrid_retriever is None or st.session_state.rag_chain is None:
        raise ValueError("Please upload documents first")

    # Retrieve documents
    if search_method == "hybrid":
        retrieved_docs = st.session_state.hybrid_retriever.hybrid_search(
            query=question, k=top_k, alpha=alpha
        )
    else:
        retrieved_docs = st.session_state.hybrid_retriever.search(
            query=question, k=top_k, method=search_method
        )

    # Generate answer
    result = st.session_state.rag_chain.generate_answer(
        question=question, documents=retrieved_docs
    )

    return result


# Main UI
st.title("🔍 SourceTrace")
st.markdown("Turn documents into answers. Every claim traced back to its source.")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")

    # Document upload
    st.subheader("📁 Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )

    chunk_size = st.slider("Chunk Size", 100, 2000, 512)
    chunk_overlap = st.slider("Chunk Overlap", 0, 200, 50)

    if st.button("Process Documents", type="primary"):
        if uploaded_files:
            with st.spinner("Processing documents..."):
                try:
                    num_docs, num_chunks = process_files(uploaded_files, chunk_size, chunk_overlap)
                    st.success(f"✅ Processed {num_docs} documents ({num_chunks} chunks)")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        else:
            st.warning("Please upload files first")

    st.divider()

    # Search settings
    st.subheader("🔍 Search Settings")

    search_method = st.selectbox(
        "Search Method",
        ["hybrid", "vector", "bm25"],
        format_func=lambda x: {
            "hybrid": "🔀 Hybrid (Recommended)",
            "vector": "🧠 Vector (Semantic)",
            "bm25": "📝 BM25 (Keywords)"
        }[x]
    )

    top_k = st.slider("Number of Results", 1, 10, 5)

    alpha = 0.5
    if search_method == "hybrid":
        alpha = st.slider("Search Balance", 0.0, 1.0, 0.5)
        st.caption("← Keywords | Meaning →")

    # Status
    st.divider()
    num_chunks = len(st.session_state.all_chunks)
    st.metric("Documents Loaded", num_chunks)

# Main content
if st.session_state.vector_store_manager is None:
    st.info("👈 Upload documents in the sidebar to get started")
else:
    st.subheader("💬 Ask Questions")

    question = st.text_input("Enter your question:", placeholder="What is machine learning?")

    if st.button("Get Answer", type="primary") and question:
        with st.spinner("Generating answer..."):
            try:
                result = query_documents(question, top_k, search_method, alpha)

                # Display answer
                st.markdown("### Answer")
                st.markdown(result["answer"])

                # Display sources
                st.markdown("### Sources")
                for i, source in enumerate(result["sources"], 1):
                    with st.expander(f"Source {i} - {source.get('source_file', 'Unknown')}"):
                        st.markdown(source["content"])

                # Display metrics
                col1, col2 = st.columns(2)
                col1.metric("Sources Retrieved", result["num_sources_retrieved"])
                col2.metric("Sources Used", result["num_sources_used"])

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")


# Footer
st.divider()
st.caption("🤖 Powered by OpenAI GPT-4 | Built with LangChain & Streamlit")
