from pathlib import Path
from typing import List, Dict, Any
import logging
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class DocumentLoader:

    SUPPORTED_EXTENSIONS = {
        ".pdf": PyPDFLoader,
        ".docx": Docx2txtLoader,
        ".txt": TextLoader,
        ".md": UnstructuredMarkdownLoader,
    }

    def load_file(self, file_path: Path) -> List[Document]:

        extension = file_path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {extension}. "
                f"Supported types: {list(self.SUPPORTED_EXTENSIONS.keys())}"
            )

        loader_class = self.SUPPORTED_EXTENSIONS[extension]
        loader = loader_class(str(file_path))

        try:
            documents = loader.load()
            for doc in documents:
                doc.metadata["source_file"] = str(file_path)
                doc.metadata["file_type"] = extension
            logger.info(f"Loaded {len(documents)} documents from {file_path}")
            return documents
        except Exception as e:
            logger.error(f"Error loading file {file_path}: {e}")
            raise

    def load_directory(self, directory_path: Path) -> List[Document]:

        all_documents = []
        directory_path = Path(directory_path)

        if not directory_path.exists():
            raise ValueError(f"Directory does not exist: {directory_path}")

        for file_path in directory_path.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    documents = self.load_file(file_path)
                    all_documents.extend(documents)
                except Exception as e:
                    logger.warning(f"Skipping file {file_path}: {e}")
                    continue

        logger.info(f"Loaded total of {len(all_documents)} documents from {directory_path}")
        return all_documents

    def get_document_stats(self, documents: List[Document]) -> Dict[str, Any]:

        stats = {
            "total_documents": len(documents),
            "total_characters": sum(len(doc.page_content) for doc in documents),
            "file_types": {},
            "sources": set(),
        }

        for doc in documents:
            file_type = doc.metadata.get("file_type", "unknown")
            stats["file_types"][file_type] = stats["file_types"].get(file_type, 0) + 1
            stats["sources"].add(doc.metadata.get("source_file", "unknown"))

        stats["total_sources"] = len(stats["sources"])
        stats["sources"] = list(stats["sources"])

        return stats
