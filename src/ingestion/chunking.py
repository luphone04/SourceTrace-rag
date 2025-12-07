from typing import List, Optional
import logging
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    SentenceTransformersTokenTextSplitter,
)
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class AdvancedChunker:


    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: Optional[List[str]] = None,
    ):

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Default separators prioritize semantic boundaries
        if separators is None:
            separators = [
                "\n\n\n",  # Multiple blank lines (major section breaks)
                "\n\n",    # Paragraph breaks
                "\n",      # Line breaks
                ". ",      # Sentences
                ", ",      # Clauses
                " ",       # Words
                "",        # Characters
            ]

        self.recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=len,
            is_separator_regex=False,
        )

    def chunk_documents(
        self,
        documents: List[Document],
        add_metadata: bool = True,
    ) -> List[Document]:

        chunked_docs = self.recursive_splitter.split_documents(documents)

        if add_metadata:
            for idx, chunk in enumerate(chunked_docs):
                chunk.metadata["chunk_id"] = idx
                chunk.metadata["chunk_size"] = len(chunk.page_content)

                # Add context about position in source document
                source = chunk.metadata.get("source_file", "unknown")
                chunk.metadata["chunk_index"] = idx

        logger.info(
            f"Chunked {len(documents)} documents into {len(chunked_docs)} chunks. "
            f"Avg chunk size: {sum(len(c.page_content) for c in chunked_docs) / len(chunked_docs):.0f} chars"
        )

        return chunked_docs

    def chunk_with_token_splitting(
        self,
        documents: List[Document],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        tokens_per_chunk: int = 256,
    ) -> List[Document]:

        token_splitter = SentenceTransformersTokenTextSplitter(
            model_name=model_name,
            tokens_per_chunk=tokens_per_chunk,
            chunk_overlap=self.chunk_overlap // 4,  # Adjust overlap for tokens
        )

        chunked_docs = token_splitter.split_documents(documents)

        for idx, chunk in enumerate(chunked_docs):
            chunk.metadata["chunk_id"] = idx
            chunk.metadata["chunking_method"] = "token_based"

        logger.info(f"Token-based chunking: {len(documents)} -> {len(chunked_docs)} chunks")
        return chunked_docs

    def chunk_with_sliding_window(
        self,
        documents: List[Document],
        window_size: int = 3,
    ) -> List[Document]:

        # First, create base chunks
        base_chunks = self.chunk_documents(documents, add_metadata=False)

        windowed_chunks = []
        for i in range(len(base_chunks)):
            # Create window
            window_end = min(i + window_size, len(base_chunks))
            window_content = "\n\n".join(
                [base_chunks[j].page_content for j in range(i, window_end)]
            )

            # Create new document with windowed content
            windowed_doc = Document(
                page_content=window_content,
                metadata={
                    **base_chunks[i].metadata,
                    "chunk_id": i,
                    "window_size": window_end - i,
                    "chunking_method": "sliding_window",
                },
            )
            windowed_chunks.append(windowed_doc)

        logger.info(
            f"Sliding window chunking: {len(base_chunks)} base chunks -> "
            f"{len(windowed_chunks)} windowed chunks"
        )
        return windowed_chunks

    def get_chunk_stats(self, chunks: List[Document]) -> dict:
        if not chunks:
            return {}

        chunk_sizes = [len(chunk.page_content) for chunk in chunks]
        return {
            "total_chunks": len(chunks),
            "min_chunk_size": min(chunk_sizes),
            "max_chunk_size": max(chunk_sizes),
            "avg_chunk_size": sum(chunk_sizes) / len(chunk_sizes),
            "total_characters": sum(chunk_sizes),
        }
