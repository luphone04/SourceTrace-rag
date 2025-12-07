from typing import List, Optional, Dict, Any
import logging
from pathlib import Path
import chromadb
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from config import settings

logger = logging.getLogger(__name__)


class VectorStoreManager:


    def __init__(
        self,
        collection_name: str = "rag_documents",
        persist_directory: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ):

        self.collection_name = collection_name
        self.persist_directory = persist_directory or settings.chroma_persist_directory
        self.embedding_model_name = embedding_model or settings.embedding_model

        self.embeddings = self._initialize_embeddings()

        self.vectorstore: Optional[Chroma] = None

    def _initialize_embeddings(self) -> Any:
        if self.embedding_model_name.startswith("openai"):
            if not settings.openai_api_key:
                raise ValueError("OpenAI API key is required for OpenAI embeddings")
            logger.info("Using OpenAI embeddings")
            return OpenAIEmbeddings(
                model=self.embedding_model_name.replace("openai/", ""),
                openai_api_key=settings.openai_api_key,
            )
        else:
            logger.info(f"Using HuggingFace embeddings: {self.embedding_model_name}")
            return HuggingFaceEmbeddings(
                model_name=self.embedding_model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )

    def create_vectorstore(
        self,
        documents: List[Document],
        persist: bool = True,
    ) -> Chroma:

        logger.info(f"Creating vector store with {len(documents)} documents...")

        # Create persist directory if needed
        if persist:
            Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=self.collection_name,
            persist_directory=self.persist_directory if persist else None,
        )

        logger.info(
            f"Vector store created successfully. "
            f"Collection: {self.collection_name}, "
            f"Persist: {persist}"
        )

        return self.vectorstore

    def load_vectorstore(self) -> Chroma:

        if not Path(self.persist_directory).exists():
            raise ValueError(f"Persist directory does not exist: {self.persist_directory}")

        logger.info(f"Loading vector store from {self.persist_directory}...")

        self.vectorstore = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )

        logger.info("Vector store loaded successfully")
        return self.vectorstore

    def add_documents(self, documents: List[Document]) -> List[str]:

        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore() first.")

        logger.info(f"Adding {len(documents)} documents to vector store...")
        ids = self.vectorstore.add_documents(documents)
        logger.info(f"Added {len(ids)} documents successfully")

        return ids

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:

        if self.vectorstore is None:
            raise ValueError("Vector store not initialized")

        results = self.vectorstore.similarity_search(
            query=query,
            k=k,
            filter=filter_metadata,
        )

        return results

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[tuple[Document, float]]:

        if self.vectorstore is None:
            raise ValueError("Vector store not initialized")

        results = self.vectorstore.similarity_search_with_score(
            query=query,
            k=k,
            filter=filter_metadata,
        )

        return results

    def delete_collection(self) -> None:
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized")

        self.vectorstore.delete_collection()
        logger.info(f"Deleted collection: {self.collection_name}")

    def get_collection_stats(self) -> Dict[str, Any]:
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized")

        collection = self.vectorstore._collection
        count = collection.count()

        return {
            "collection_name": self.collection_name,
            "document_count": count,
            "embedding_model": self.embedding_model_name,
            "persist_directory": self.persist_directory,
        }
