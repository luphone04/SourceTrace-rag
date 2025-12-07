from typing import List, Dict, Any, Optional
import logging
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from config import settings

logger = logging.getLogger(__name__)


class RAGChain:


    def __init__(
        self,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        temperature: Optional[float] = None,
    ):

        self.llm_provider = llm_provider or settings.llm_provider
        self.llm_model = llm_model or settings.llm_model
        self.temperature = temperature or settings.llm_temperature

        self.llm = self._initialize_llm()

        self.prompt = self._create_prompt()

    def _initialize_llm(self) -> Any:
        if self.llm_provider == "openai":
            if not settings.openai_api_key:
                raise ValueError("OpenAI API key is required")

            logger.info(f"Using OpenAI model: {self.llm_model}")
            return ChatOpenAI(
                model=self.llm_model,
                temperature=self.temperature,
                openai_api_key=settings.openai_api_key,
            )

        elif self.llm_provider == "anthropic":
            if not settings.anthropic_api_key:
                raise ValueError("Anthropic API key is required")

            logger.info(f"Using Anthropic model: {self.llm_model}")
            return ChatAnthropic(
                model=self.llm_model,
                temperature=self.temperature,
                anthropic_api_key=settings.anthropic_api_key,
            )

        else:
            raise ValueError(f"Unsupported LLM provider: {self.llm_provider}")

    def _create_prompt(self) -> ChatPromptTemplate:
        template = """You are a helpful AI assistant that answers questions based on the provided context.

IMPORTANT INSTRUCTIONS:
1. Answer the question using ONLY the information from the context below
2. If the context doesn't contain enough information, say "I don't have enough information to answer this question based on the provided context"
3. Cite your sources by referencing [Source N] where N is the source number
4. Be specific and detailed in your answers
5. If there are multiple perspectives in the context, present them all
6. Never make up information not present in the context

CONTEXT:
{context}

QUESTION: {question}

ANSWER (with citations):"""

        return ChatPromptTemplate.from_template(template)

    def _format_documents(self, documents: List[Document]) -> str:

        formatted_parts = []

        for idx, doc in enumerate(documents, 1):
            source_file = doc.metadata.get("source_file", "Unknown")
            chunk_id = doc.metadata.get("chunk_id", "N/A")

            formatted_parts.append(
                f"[Source {idx}] (File: {source_file}, Chunk: {chunk_id})\n"
                f"{doc.page_content}\n"
            )

        return "\n---\n".join(formatted_parts)

    def _extract_citations(self, answer: str) -> List[int]:

        import re

        citations = re.findall(r"\[Source (\d+)\]", answer)
        return [int(c) for c in citations]

    def generate_answer(
        self,
        question: str,
        documents: List[Document],
    ) -> Dict[str, Any]:
        
        if not documents:
            return {
                "answer": "I don't have any relevant context to answer this question. The search didn't find any matching documents.",
                "question": question,
                "sources": [],
                "citations": [],
                "num_sources_used": 0,
                "num_sources_retrieved": 0,
            }

        context = self._format_documents(documents)

        chain = (
            {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

        logger.info(f"Generating answer for question: {question[:100]}...")
        answer = chain.invoke({"context": context, "question": question})

        cited_sources = self._extract_citations(answer)

        sources = []
        for idx, doc in enumerate(documents, 1):
            source_info = {
                "source_number": idx,
                "file": doc.metadata.get("source_file", "Unknown"),
                "chunk_id": doc.metadata.get("chunk_id", "N/A"),
                "content_preview": doc.page_content[:200] + "...",
                "cited": idx in cited_sources,
            }

            if "hybrid_score" in doc.metadata:
                source_info["hybrid_score"] = doc.metadata["hybrid_score"]
            if "bm25_score" in doc.metadata:
                source_info["bm25_score"] = doc.metadata["bm25_score"]
            if "vector_score" in doc.metadata:
                source_info["vector_score"] = doc.metadata["vector_score"]

            sources.append(source_info)

        result = {
            "answer": answer,
            "question": question,
            "sources": sources,
            "citations": cited_sources,
            "num_sources_used": len(cited_sources),
            "num_sources_retrieved": len(documents),
        }

        logger.info(
            f"Answer generated. Sources retrieved: {len(documents)}, "
            f"Sources cited: {len(cited_sources)}"
        )

        return result

    def generate_with_streaming(
        self,
        question: str,
        documents: List[Document],
    ):
        if not documents:
            yield "I don't have any relevant context to answer this question."
            return

        context = self._format_documents(documents)

        chain = (
            {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

        for chunk in chain.stream({"context": context, "question": question}):
            yield chunk
