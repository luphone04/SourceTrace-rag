import streamlit as st
import requests
import json
from pathlib import Path
from typing import List, Dict, Any

# Configure page
st.set_page_config(
    page_title="Advanced RAG System",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# API URL
API_URL = "http://localhost:8000"


def check_api_health() -> bool:
    """Check if the API is running."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


def ingest_files(files: List, chunk_size: int, chunk_overlap: int) -> Dict[str, Any]:
    """Upload and ingest files through the API."""
    files_data = [("files", (file.name, file.getvalue(), file.type)) for file in files]

    response = requests.post(
        f"{API_URL}/ingest/upload",
        files=files_data,
        params={
            "collection_name": "rag_documents",
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        },
        timeout=120,
    )

    response.raise_for_status()
    return response.json()


def query_rag(
    question: str,
    top_k: int = 5,
    search_method: str = "hybrid",
    alpha: float = 0.5,
) -> Dict[str, Any]:
    """Query the RAG system."""
    payload = {
        "question": question,
        "top_k": top_k,
        "search_method": search_method,
        "alpha": alpha if search_method == "hybrid" else None,
    }

    response = requests.post(f"{API_URL}/query", json=payload)
    return response.json()


def main():
    """Main Streamlit application."""

    # Title and description
    st.title("SourceTrace")
    st.markdown("Turn documents into answers. Every claim traced back to its source.")

    # Sidebar
    with st.sidebar:
        st.header(" Configuration")

        # Check API status
        api_status = check_api_health()
        if api_status:
            st.success(" API Connected")
        else:
            st.error(" API Not Running")
            st.info("Start the API with: `uvicorn src.api:app --reload`")
            return

        # Get API health info
        health_response = requests.get(f"{API_URL}/health").json()

        st.metric("Documents Loaded", health_response.get("num_documents", 0))

        st.divider()

        # Search configuration in expandable section
        with st.expander("Search Settings", expanded=True):
            # Search Method with detailed help
            search_help = """
        **How Search Works:**

        🔀 **Hybrid** (Recommended)
        • Combines meaning-based and exact word matching
        • Best for most questions
        • Like using both Google and Ctrl+F together

        🧠 **Vector** (Meaning-based)
        • Finds similar concepts, not just exact words
        • Good for "What does this mean?" questions
        • Example: Finds "ML" when you search "machine learning"

        📝 **BM25** (Keyword matching)
        • Looks for exact words and phrases
        • Good for finding specific terms or names
        • Example: Finds "TensorFlow" but not "ML framework"
        """

            search_method = st.selectbox(
                "Search Method",
                ["hybrid", "vector", "bm25"],
                help=search_help,
                format_func=lambda x: {
                    "hybrid": "Hybrid (Best + Exact)",
                    "vector": "Vector (Meaning)",
                    "bm25": "BM25 (Keywords)"
                }[x]
            )

            # Top K with clear explanation
            top_k_help = """
            **Number of document chunks to retrieve**

            • More results = More context for the answer
            • Fewer results = Faster, more focused answers

            Tip: Start with 5, increase if answers lack detail
            """

            top_k = st.slider(
                "Number of Results",
                1, 10, 5,
                help=top_k_help
            )

            # Alpha slider for hybrid mode
            alpha = 0.5
            if search_method == "hybrid":
                alpha_help = """
                **Balance between search methods:**

                ← 0.0 = 100% Keyword matching (exact words only)
                → 1.0 = 100% Meaning-based (concepts & synonyms)
                 0.5 = Balanced (50/50 mix)

                **When to adjust:**
                • Looking for specific terms → Move left (0.3)
                • Asking conceptual questions → Move right (0.7)
                • General use → Keep at 0.5

                Try different values and compare results!
                """

                alpha = st.slider(
                    " Search Balance",
                    0.0,
                    1.0,
                    0.5,
                    0.1,
                    help=alpha_help
                )

                # Visual indicator showing what the value means
                if alpha == 0.0:
                    st.caption("**100% Keywords** - Exact word matching only")
                elif alpha < 0.3:
                    st.caption("**Mostly Keywords** - Focusing on exact word matches")
                elif alpha < 0.5:
                    st.caption("**Keywords Preferred** - Leaning towards exact matches")
                elif alpha == 0.5:
                    st.caption(" **Balanced** - Equal mix of keywords and meaning")
                elif alpha < 0.7:
                    st.caption("**Meaning Preferred** - Leaning towards concepts")
                elif alpha < 1.0:
                    st.caption("**Mostly Meaning** - Focusing on meaning and concepts")
                else:
                    st.caption("**100% Meaning** - Concept matching only")

        st.divider()

        # Document ingestion in expandable section
        with st.expander("Document Upload", expanded=False):
            upload_help = """
            **Supported file types:**
            • PDF documents
            • Text files (.txt)
            • Markdown (.md)
            • Word documents (.docx)

             You can upload multiple files at once!
            """

            uploaded_files = st.file_uploader(
                "Select your documents",
                type=["pdf", "txt", "md", "docx"],
                accept_multiple_files=True,
                help=upload_help
            )

            # Chunk size explanation
            chunk_size_help = """
            **What is chunk size?**

            Your documents are split into smaller pieces (chunks) for better searching.

             **Size Guide:**
            • Small (256): Very precise, might miss context
            • Medium (512):  Recommended - Good balance
            • Large (1024): More context, less precise

            Think of it like:
             Small chunks = Finding a sentence
             Large chunks = Finding a paragraph

             Default (512) works great for most cases!
            """

            chunk_size = st.number_input(
                " Chunk Size (characters)",
                100, 2000, 512, 50,
                help=chunk_size_help
            )

            # Chunk overlap explanation
            overlap_help = """
            **What is chunk overlap?**

            How many characters are shared between consecutive chunks.

             **Why overlap?**
            • Prevents splitting important sentences
            • Maintains context between chunks
            • Improves search quality

            **Typical values:**
            • Small overlap (10-20): Minimal redundancy
            • Medium overlap (50):  Recommended
            • Large overlap (100+): Maximum context preservation

             10% of chunk size is usually good (50 for size 512)
            """

            chunk_overlap = st.number_input(
                " Chunk Overlap (characters)",
                0, 500, 50, 10,
                help=overlap_help
            )

            if st.button("Ingest Documents", type="primary"):
                if uploaded_files:
                    with st.spinner("Ingesting documents..."):
                        try:
                            result = ingest_files(uploaded_files, chunk_size, chunk_overlap)
                            st.success(
                                f" Ingested {result['num_documents']} documents "
                                f"({result['num_chunks']} chunks)"
                            )
                            st.rerun()
                        except Exception as e:
                            st.error(f"Ingestion failed: {str(e)}")
                else:
                    st.warning("Please upload files first")

        # Document management in expandable section
        st.divider()
        with st.expander(" Document Management", expanded=False):
            # List ingested documents
            try:
                doc_response = requests.get(f"{API_URL}/documents/list", timeout=5)
                if doc_response.status_code == 200:
                    doc_data = doc_response.json()
                    documents = doc_data.get("documents", [])

                    if documents:
                        st.write(f"**Total Files:** {doc_data['total_files']}")
                        st.write(f"**Total Chunks:** {doc_data['total_chunks']}")
                        st.write("")

                        # Show each document with delete button
                        for doc in documents:
                            col1, col2 = st.columns([3, 1])
                            with col1:
                                file_name = Path(doc['source_file']).name
                                st.text(f" {file_name}")
                                st.caption(f"{doc['file_type']} • {doc['chunk_count']} chunks")
                            with col2:
                                if st.button("🗑️", key=f"del_{doc['source_file']}", help="Delete this document"):
                                    with st.spinner(f"Deleting {file_name}..."):
                                        try:
                                            del_response = requests.delete(
                                                f"{API_URL}/documents/delete",
                                                params={"source_file": doc['source_file']}
                                            )
                                            if del_response.status_code == 200:
                                                st.success(f" Deleted {file_name}")
                                                st.rerun()
                                            else:
                                                st.error(f"Failed to delete: {del_response.text}")
                                        except Exception as e:
                                            st.error(f"Error: {str(e)}")
                    else:
                        st.info("No documents ingested")
            except Exception as e:
                st.warning(f"Could not fetch documents: {str(e)}")

            # Clear all button
            st.divider()
            if st.button("🗑️ Clear All Documents", help="Delete all ingested documents", type="secondary"):
                with st.spinner("Clearing all documents..."):
                    try:
                        clear_response = requests.delete(f"{API_URL}/documents/clear")
                        if clear_response.status_code == 200:
                            st.success(" All documents cleared!")
                            st.rerun()
                        else:
                            st.error(f"Failed to clear: {clear_response.text}")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")

    # Main content - Query interface (always visible)
    st.header(" Ask Questions")

    # Question input
    question = st.text_area(
        " Enter your question:",
        placeholder="What would you like to know about your documents?",
        help="Ask anything about the content of your uploaded documents. The system will search and provide an answer with citations.",
        height=100
    )

    col1, col2 = st.columns([1, 5])
    with col1:
        ask_button = st.button("Ask", type="primary", use_container_width=True)

    # Query and display results
    if ask_button and question:
        # Check if data is loaded
        if not health_response.get("vector_store_loaded"):
            st.error(" Please ingest documents first using the sidebar before asking questions.")
        else:
            with st.spinner("Searching and generating answer..."):
                try:
                    result = query_rag(question, top_k, search_method, alpha)

                    # Display answer
                    st.subheader("Answer")
                    st.markdown(result["answer"])

                    # Metrics with explanations
                    st.subheader(" Answer Quality Metrics")

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric(
                            "Sources Retrieved",
                            result["num_sources_retrieved"],
                            help="How many document chunks were found relevant to your question"
                        )
                    with col2:
                        st.metric(
                            "Sources Cited",
                            result["num_sources_used"],
                            help="How many sources the AI actually used in the answer. Higher = answer is well-supported"
                        )
                    with col3:
                        citation_rate = (
                            result["num_sources_used"] / result["num_sources_retrieved"] * 100
                            if result["num_sources_retrieved"] > 0
                            else 0
                        )
                        st.metric(
                            "Citation Rate",
                            f"{citation_rate:.1f}%",
                            help="Percentage of retrieved sources that were actually used. High rate (>60%) means good retrieval precision"
                        )

                    # Explain what citation rate means
                    if citation_rate >= 60:
                        st.success(" High citation rate - Retrieved sources are very relevant!")
                    elif citation_rate >= 30:
                        st.info(" Moderate citation rate - Some retrieved sources weren't needed")
                    else:
                        st.warning(" Low citation rate - Try adjusting search settings for better results")

                    # Display sources
                    st.subheader(" Sources")

                    for source in result["sources"]:
                        cited = " CITED" if source["cited"] else " Not cited"

                        with st.expander(
                            f"[Source {source['source_number']}] {cited} - "
                            f"{Path(source['file']).name}"
                        ):
                            st.markdown(f"**File:** `{source['file']}`")
                            st.markdown(f"**Chunk ID:** {source['chunk_id']}")

                            # Show scores if available
                            if "hybrid_score" in source:
                                st.caption("**Relevance Scores** (higher = more relevant)")
                                score_col1, score_col2, score_col3 = st.columns(3)
                                with score_col1:
                                    st.metric(
                                        " Hybrid",
                                        f"{source['hybrid_score']:.3f}",
                                        help="Combined score from both meaning and keyword matching. This is the final relevance score."
                                    )
                                with score_col2:
                                    st.metric(
                                        " Meaning",
                                        f"{source['vector_score']:.3f}",
                                        help="How conceptually similar this chunk is to your question (semantic similarity)"
                                    )
                                with score_col3:
                                    st.metric(
                                        " Keywords",
                                        f"{source['bm25_score']:.3f}",
                                        help="How well exact words from your question appear in this chunk"
                                    )

                            st.markdown("**Content Preview:**")
                            # Display content in a text area for better readability
                            st.text_area(
                                "Content",
                                value=source['content_preview'],
                                height=150,
                                disabled=True,
                                label_visibility="collapsed"
                            )

                except Exception as e:
                    st.error(f"Query failed: {str(e)}")

    # Comparison Section - Collapsible
    st.divider()

    with st.expander("Compare Configurations", expanded=False):
        st.markdown("""
        Compare different search configurations side-by-side to find the best settings for your use case.
        """)

        # Question input for comparison
        compare_question = st.text_input(
            "Question to compare:",
            placeholder="Enter a question to test with different configurations",
            key="compare_question"
        )

        # Two columns for different configurations
        config_col1, config_col2 = st.columns(2)

        with config_col1:
            st.subheader("Configuration A")
            compare_method_a = st.selectbox(
                "Search Method",
                ["hybrid", "vector", "bm25"],
                key="compare_method_a"
            )
            compare_topk_a = st.slider(
                "Number of Results",
                1, 10, 5,
                key="compare_topk_a"
            )
            compare_alpha_a = 0.5
            if compare_method_a == "hybrid":
                compare_alpha_a = st.slider(
                    "Search Balance",
                    0.0, 1.0, 0.5, 0.1,
                    key="compare_alpha_a"
                )

        with config_col2:
            st.subheader("Configuration B")
            compare_method_b = st.selectbox(
                "Search Method",
                ["hybrid", "vector", "bm25"],
                index=1,
                key="compare_method_b"
            )
            compare_topk_b = st.slider(
                "Number of Results",
                1, 10, 5,
                key="compare_topk_b"
            )
            compare_alpha_b = 0.5
            if compare_method_b == "hybrid":
                compare_alpha_b = st.slider(
                    "Search Balance",
                    0.0, 1.0, 0.5, 0.1,
                    key="compare_alpha_b"
                )

        # Run comparison button
        if st.button("Run Comparison", type="primary", key="run_comparison"):
            if not compare_question:
                st.warning("Please enter a question to compare")
            elif not health_response.get("vector_store_loaded"):
                st.error("Please ingest documents first")
            else:
                with st.spinner("Running comparison..."):
                    try:
                        # Query with Config A
                        result_a = query_rag(compare_question, compare_topk_a, compare_method_a, compare_alpha_a)

                        # Query with Config B
                        result_b = query_rag(compare_question, compare_topk_b, compare_method_b, compare_alpha_b)

                        # Display results side by side
                        st.divider()
                        st.subheader("Comparison Results")

                        result_col1, result_col2 = st.columns(2)

                        with result_col1:
                            st.markdown("### Configuration A")
                            st.caption(f"{compare_method_a.upper()} | Top-{compare_topk_a}" +
                                     (f" | α={compare_alpha_a}" if compare_method_a == "hybrid" else ""))

                            st.markdown("**Answer:**")
                            st.markdown(result_a["answer"])

                            st.markdown("**Metrics:**")
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("Retrieved", result_a["num_sources_retrieved"])
                            with col2:
                                st.metric("Cited", result_a["num_sources_used"])

                            citation_rate_a = (result_a["num_sources_used"] / result_a["num_sources_retrieved"] * 100
                                             if result_a["num_sources_retrieved"] > 0 else 0)
                            st.metric("Citation Rate", f"{citation_rate_a:.1f}%")

                            # Show sources in a container instead of nested expander
                            st.markdown(f"**Sources ({len(result_a['sources'])}):**")
                            with st.container(height=300):
                                for source in result_a["sources"]:
                                    cited = "CITED" if source["cited"] else "Not cited"
                                    st.markdown(f"**[{source['source_number']}] {cited}** - {Path(source['file']).name}")
                                    st.caption(source['content_preview'][:200] + "...")
                                    st.divider()

                        with result_col2:
                            st.markdown("### Configuration B")
                            st.caption(f"{compare_method_b.upper()} | Top-{compare_topk_b}" +
                                     (f" | α={compare_alpha_b}" if compare_method_b == "hybrid" else ""))

                            st.markdown("**Answer:**")
                            st.markdown(result_b["answer"])

                            st.markdown("**Metrics:**")
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("Retrieved", result_b["num_sources_retrieved"])
                            with col2:
                                st.metric("Cited", result_b["num_sources_used"])

                            citation_rate_b = (result_b["num_sources_used"] / result_b["num_sources_retrieved"] * 100
                                             if result_b["num_sources_retrieved"] > 0 else 0)
                            st.metric("Citation Rate", f"{citation_rate_b:.1f}%")

                            # Show sources in a container instead of nested expander
                            st.markdown(f"**Sources ({len(result_b['sources'])}):**")
                            with st.container(height=300):
                                for source in result_b["sources"]:
                                    cited = "CITED" if source["cited"] else "Not cited"
                                    st.markdown(f"**[{source['source_number']}] {cited}** - {Path(source['file']).name}")
                                    st.caption(source['content_preview'][:200] + "...")
                                    st.divider()

                        # Winner determination
                        st.divider()
                        st.subheader("Analysis")

                        if citation_rate_a > citation_rate_b:
                            st.success(f"Configuration A has better citation rate ({citation_rate_a:.1f}% vs {citation_rate_b:.1f}%)")
                        elif citation_rate_b > citation_rate_a:
                            st.success(f"Configuration B has better citation rate ({citation_rate_b:.1f}% vs {citation_rate_a:.1f}%)")
                        else:
                            st.info("Both configurations have equal citation rates")

                    except Exception as e:
                        st.error(f"Comparison failed: {str(e)}")

    # Evaluation Section - Collapsible
    st.divider()

    with st.expander("System Evaluation", expanded=False):
        st.markdown("""
        Evaluate your RAG system quality using RAGAS metrics. Upload a test dataset with questions and ground truth answers.
        """)

        # Create two columns for evaluation
        eval_col1, eval_col2 = st.columns([1, 1])

        with eval_col1:
            st.subheader("Upload Test Dataset")

            eval_file = st.file_uploader(
                "Upload Test Questions CSV",
                type=["csv"],
                help="CSV file with 'question' and 'ground_truth' columns"
            )

            if eval_file is not None:
                import io
                import csv

                # Preview the file
                content = eval_file.getvalue().decode('utf-8')
                csv_reader = csv.DictReader(io.StringIO(content))
                rows = list(csv_reader)

                st.success(f"Loaded {len(rows)} test questions")

                st.markdown("**Preview Test Questions:**")
                with st.container(height=200):
                    for i, row in enumerate(rows[:3], 1):
                        st.markdown(f"**Q{i}:** {row.get('question', 'N/A')}")
                        st.caption(f"Ground Truth: {row.get('ground_truth', 'N/A')}")
                    if len(rows) > 3:
                        st.caption(f"...and {len(rows) - 3} more questions")

        with eval_col2:
            st.subheader("Run Evaluation")

            if eval_file is not None:
                eval_search_method = st.selectbox(
                    "Search Method to Evaluate",
                    ["hybrid", "vector", "bm25"],
                    key="eval_search_method"
                )

                eval_top_k = st.slider(
                    "Number of Results",
                    1, 10, 5,
                    key="eval_top_k"
                )

                if st.button("Run RAGAS Evaluation", type="primary"):
                    with st.spinner("Running evaluation... This may take a few minutes"):
                        try:
                            # Send file to API
                            eval_file.seek(0)
                            files = {"file": ("test_questions.csv", eval_file, "text/csv")}

                            response = requests.post(
                                f"{API_URL}/evaluate",
                                files=files,
                                params={
                                    "search_method": eval_search_method,
                                    "top_k": eval_top_k
                                }
                            )

                            if response.status_code == 200:
                                eval_results = response.json()

                                st.success("Evaluation Complete!")

                                # Display metrics
                                st.subheader("RAGAS Scores")

                                scores = eval_results.get("scores", {})

                                metric_cols = st.columns(4)

                                metrics_info = [
                                    ("faithfulness", "Faithfulness", "Answer is grounded in context"),
                                    ("answer_relevancy", "Answer Relevancy", "Answer addresses the question"),
                                    ("context_precision", "Context Precision", "Relevant docs ranked higher"),
                                    ("context_recall", "Context Recall", "All relevant info retrieved")
                                ]

                                for idx, (key, label, help_text) in enumerate(metrics_info):
                                    if key in scores:
                                        with metric_cols[idx]:
                                            score = scores[key]
                                            st.metric(
                                                label,
                                                f"{score:.3f}",
                                                help=help_text
                                            )

                                            # Color indicator
                                            if score >= 0.8:
                                                st.success("Excellent")
                                            elif score >= 0.6:
                                                st.info("Good")
                                            elif score >= 0.4:
                                                st.warning("Fair")
                                            else:
                                                st.error("Needs Work")

                                # Overall assessment
                                st.divider()
                                avg_score = sum(scores.values()) / len(scores) if scores else 0

                                st.subheader("Overall Assessment")
                                st.metric("Average Score", f"{avg_score:.3f}")

                                if avg_score >= 0.75:
                                    st.success("Your RAG system is performing excellently!")
                                elif avg_score >= 0.6:
                                    st.info("Good performance. Consider tuning for improvement.")
                                elif avg_score >= 0.4:
                                    st.warning("Fair performance. Review retrieval and chunking settings.")
                                else:
                                    st.error("Performance needs improvement. Check your data and settings.")

                                # Number of questions evaluated
                                st.caption(f"Evaluated on {eval_results.get('num_questions', 0)} questions")

                            else:
                                st.error(f"Evaluation failed: {response.text}")

                        except Exception as e:
                            st.error(f"Evaluation error: {str(e)}")
            else:
                st.info("Upload a test dataset CSV to begin evaluation")



if __name__ == "__main__":
    main()
