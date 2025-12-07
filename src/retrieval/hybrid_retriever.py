from typing import List, Dict, Any, Optional
import logging
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
import numpy as np
from config import settings

logger = logging.getLogger(__name__)


class HybridRetriever:

    def __init__(
        self,
        vectorstore,
        documents: List[Document],
        alpha: float = 0.5,
    ):

        self.vectorstore = vectorstore
        self.documents = documents
        self.alpha = alpha

        self._initialize_bm25()

    def _initialize_bm25(self) -> None:
        logger.info("Initializing BM25 index...")

        tokenized_docs = [doc.page_content.lower().split() for doc in self.documents]

        self.bm25 = BM25Okapi(tokenized_docs)

        logger.info(f"BM25 index created with {len(self.documents)} documents")

    def _normalize_scores(self, scores: List[float]) -> np.ndarray:
        scores_array = np.array(scores)

        if len(scores_array) == 0:
            return scores_array

        min_score = scores_array.min()
        max_score = scores_array.max()

        if max_score - min_score == 0:
            return np.ones_like(scores_array)

        return (scores_array - min_score) / (max_score - min_score)

    def _bm25_search(self, query: str, k: int = 10) -> List[tuple[Document, float]]:

        tokenized_query = query.lower().split()

        bm25_scores = self.bm25.get_scores(tokenized_query)

        top_indices = np.argsort(bm25_scores)[::-1][:k]

        # Return top k results even if scores are 0 (no exact keyword matches)
        # This ensures BM25-only search still returns documents
        results = [
            (self.documents[i], float(bm25_scores[i]))
            for i in top_indices
        ]

        return results

    def _vector_search(
        self,
        query: str,
        k: int = 10,
    ) -> List[tuple[Document, float]]:

        results = self.vectorstore.similarity_search_with_score(query=query, k=k)
        return results

    def hybrid_search(
        self,
        query: str,
        k: int = 5,
        alpha: Optional[float] = None,
    ) -> List[Document]:

        alpha = alpha if alpha is not None else self.alpha

        candidate_k = k * 3

        bm25_results = self._bm25_search(query, k=candidate_k)
        vector_results = self._vector_search(query, k=candidate_k)

        bm25_scores = {doc.page_content: score for doc, score in bm25_results}
        vector_scores = {doc.page_content: score for doc, score in vector_results}

        if bm25_scores:
            bm25_scores_normalized = dict(
                zip(
                    bm25_scores.keys(),
                    self._normalize_scores(list(bm25_scores.values())),
                )
            )
        else:
            bm25_scores_normalized = {}

        if vector_scores:
            inverted_vector_scores = {k: 1 / (1 + v) for k, v in vector_scores.items()}
            vector_scores_normalized = dict(
                zip(
                    inverted_vector_scores.keys(),
                    self._normalize_scores(list(inverted_vector_scores.values())),
                )
            )
        else:
            vector_scores_normalized = {}

        all_docs = {}
        hybrid_scores = {}

        for doc, _ in bm25_results:
            content = doc.page_content
            all_docs[content] = doc
            hybrid_scores[content] = (1 - alpha) * bm25_scores_normalized.get(content, 0)

        for doc, _ in vector_results:
            content = doc.page_content
            if content not in all_docs:
                all_docs[content] = doc
                hybrid_scores[content] = 0

            hybrid_scores[content] += alpha * vector_scores_normalized.get(content, 0)

        sorted_docs = sorted(
            all_docs.items(),
            key=lambda x: hybrid_scores[x[0]],
            reverse=True,
        )[:k]

        results = []
        for content, doc in sorted_docs:
            doc_copy = Document(page_content=doc.page_content, metadata=doc.metadata.copy())
            doc_copy.metadata["hybrid_score"] = float(hybrid_scores[content])
            doc_copy.metadata["bm25_score"] = float(bm25_scores_normalized.get(content, 0))
            doc_copy.metadata["vector_score"] = float(vector_scores_normalized.get(content, 0))
            results.append(doc_copy)

        logger.info(
            f"Hybrid search: Retrieved {len(results)} documents "
            f"(alpha={alpha:.2f}, BM25 weight={1-alpha:.2f}, Vector weight={alpha:.2f})"
        )

        return results

    def search(
        self,
        query: str,
        k: int = 5,
        method: str = "hybrid",
    ) -> List[Document]:

        if method == "hybrid":
            return self.hybrid_search(query, k)
        elif method == "vector":
            results = self._vector_search(query, k)
            return [doc for doc, _ in results]
        elif method == "bm25":
            results = self._bm25_search(query, k)
            return [doc for doc, _ in results]
        else:
            raise ValueError(f"Unknown search method: {method}")
