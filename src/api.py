from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import logging
from pathlib import Path
import tempfile
import asyncio

from config import settings
from src.ingestion import DocumentLoader, AdvancedChunker
from src.retrieval import VectorStoreManager, HybridRetriever
from src.generation import RAGChain
from src.evaluation import RAGASEvaluator
from src.storage import get_storage

# Configure logging
logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Advanced RAG System API",
    description="Production-grade RAG system with hybrid search and evaluation",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
vector_store_manager: Optional[VectorStoreManager] = None
hybrid_retriever: Optional[HybridRetriever] = None
rag_chain: Optional[RAGChain] = None
all_chunks: List[Any] = []


# Startup event to load existing data
@app.on_event("startup")
async def startup_event():
    """Load existing vector store on startup if it exists."""
    global vector_store_manager, hybrid_retriever, rag_chain, all_chunks

    try:
        # Check if persist directory exists
        persist_dir = Path(settings.chroma_persist_directory)
        if not persist_dir.exists():
            logger.info("No existing vector store found (persist directory doesn't exist)")
            return

        # Try to load existing vector store
        temp_manager = VectorStoreManager(collection_name="rag_documents")
        temp_manager.load_vectorstore()

        # Check if collection has data
        stats = temp_manager.get_collection_stats()
        if stats.get("document_count", 0) > 0:
            logger.info(f"Loading existing vector store with {stats['document_count']} documents")

            # Set the global vector store manager
            vector_store_manager = temp_manager

            # Get all documents from the vector store to initialize retriever
            collection = vector_store_manager.vectorstore._collection
            all_data = collection.get(include=['documents', 'metadatas'])

            # Reconstruct Document objects
            from langchain_core.documents import Document
            chunks = []
            if all_data['documents']:
                for i, (doc, metadata) in enumerate(zip(all_data['documents'], all_data['metadatas'])):
                    chunks.append(Document(page_content=doc, metadata=metadata or {}))

            all_chunks = chunks

            # Initialize hybrid retriever if we have chunks
            if chunks:
                hybrid_retriever = HybridRetriever(
                    vectorstore=vector_store_manager.vectorstore,
                    documents=chunks,
                    alpha=settings.hybrid_search_weight,
                )

                # Initialize RAG chain
                rag_chain = RAGChain()

                logger.info(f"Successfully loaded {len(chunks)} chunks on startup")
            else:
                logger.info("No documents found in vector store")
        else:
            logger.info("Vector store exists but is empty")
    except Exception as e:
        logger.error(f"Error loading existing data on startup: {e}", exc_info=True)


# Pydantic models
class QueryRequest(BaseModel):
    question: str = Field(..., description="Question to ask")
    top_k: int = Field(5, description="Number of documents to retrieve", ge=1, le=20)
    search_method: str = Field("hybrid", description="Search method: hybrid, vector, or bm25")
    alpha: Optional[float] = Field(
        None, description="Hybrid search weight (0-1)", ge=0.0, le=1.0
    )


class QueryResponse(BaseModel):
    answer: str
    question: str
    sources: List[Dict[str, Any]]
    citations: List[int]
    num_sources_used: int
    num_sources_retrieved: int


class IngestRequest(BaseModel):
    collection_name: str = Field("rag_documents", description="Name for the collection")
    chunk_size: int = Field(512, description="Chunk size in characters")
    chunk_overlap: int = Field(50, description="Overlap between chunks")


class IngestResponse(BaseModel):
    message: str
    num_documents: int
    num_chunks: int
    collection_name: str


class EvaluationRequest(BaseModel):
    questions: List[str]
    ground_truths: Optional[List[str]] = None


class HealthResponse(BaseModel):
    status: str
    vector_store_loaded: bool
    rag_chain_initialized: bool
    num_documents: Optional[int] = None


# API Endpoints
@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Advanced RAG System API",
        "version": "1.0.0",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    num_docs = None
    if vector_store_manager and vector_store_manager.vectorstore:
        try:
            stats = vector_store_manager.get_collection_stats()
            num_docs = stats.get("document_count")
        except Exception:
            pass

    return HealthResponse(
        status="healthy",
        vector_store_loaded=vector_store_manager is not None,
        rag_chain_initialized=rag_chain is not None,
        num_documents=num_docs,
    )


@app.post("/ingest/upload", response_model=IngestResponse)
async def ingest_upload(
    files: List[UploadFile] = File(...),
    collection_name: str = "rag_documents",
    chunk_size: int = 512,
    chunk_overlap: int = 50,
):
    """
    Upload and ingest documents into the vector store.

    Args:
        files: List of files to upload
        collection_name: Name for the vector store collection
        chunk_size: Size of text chunks
        chunk_overlap: Overlap between chunks
    """
    global vector_store_manager, hybrid_retriever, rag_chain, all_chunks

    try:
        # Upload files to Supabase and save temporarily for processing
        storage = get_storage()
        temp_dir = Path(tempfile.mkdtemp())
        saved_files = []

        for file in files:
            content = await file.read()

            # Upload to Supabase storage
            try:
                public_url = storage.upload_file(content, file.filename)
                logger.info(f"Uploaded {file.filename} to Supabase: {public_url}")
            except Exception as e:
                logger.warning(f"Failed to upload to Supabase: {e}, continuing with local processing")

            # Save temporarily for processing
            file_path = temp_dir / file.filename
            with open(file_path, "wb") as f:
                f.write(content)
            saved_files.append(file_path)

        logger.info(f"Processed {len(saved_files)} files")

        # Load documents
        loader = DocumentLoader()
        documents = []
        for file_path in saved_files:
            docs = loader.load_file(file_path)
            documents.extend(docs)

        logger.info(f"Loaded {len(documents)} documents")

        # Chunk documents
        chunker = AdvancedChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        chunks = chunker.chunk_documents(documents)

        logger.info(f"Created {len(chunks)} chunks")

        # Create vector store
        vector_store_manager = VectorStoreManager(collection_name=collection_name)
        vectorstore = vector_store_manager.create_vectorstore(chunks, persist=True)

        # Initialize hybrid retriever
        all_chunks = chunks
        hybrid_retriever = HybridRetriever(
            vectorstore=vectorstore,
            documents=chunks,
            alpha=settings.hybrid_search_weight,
        )

        # Initialize RAG chain
        rag_chain = RAGChain()

        logger.info("Ingestion completed successfully")

        return IngestResponse(
            message="Documents ingested successfully",
            num_documents=len(documents),
            num_chunks=len(chunks),
            collection_name=collection_name,
        )

    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/directory", response_model=IngestResponse)
async def ingest_directory(request: IngestRequest):
    """
    Ingest documents from the data/raw directory.

    Args:
        request: Ingestion configuration
    """
    global vector_store_manager, hybrid_retriever, rag_chain, all_chunks

    try:
        # Load documents from directory
        loader = DocumentLoader()
        documents = loader.load_directory(settings.raw_data_dir)

        if not documents:
            raise HTTPException(
                status_code=400,
                detail=f"No documents found in {settings.raw_data_dir}",
            )

        logger.info(f"Loaded {len(documents)} documents from {settings.raw_data_dir}")

        # Chunk documents
        chunker = AdvancedChunker(
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
        )
        chunks = chunker.chunk_documents(documents)

        # Create vector store
        vector_store_manager = VectorStoreManager(collection_name=request.collection_name)
        vectorstore = vector_store_manager.create_vectorstore(chunks, persist=True)

        # Initialize hybrid retriever
        all_chunks = chunks
        hybrid_retriever = HybridRetriever(
            vectorstore=vectorstore,
            documents=chunks,
            alpha=settings.hybrid_search_weight,
        )

        # Initialize RAG chain
        rag_chain = RAGChain()

        return IngestResponse(
            message="Documents ingested successfully",
            num_documents=len(documents),
            num_chunks=len(chunks),
            collection_name=request.collection_name,
        )

    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Query the RAG system.

    Args:
        request: Query parameters
    """
    if not hybrid_retriever or not rag_chain:
        raise HTTPException(
            status_code=400,
            detail="System not initialized. Please ingest documents first using /ingest/upload or /ingest/directory",
        )

    try:
        # Retrieve relevant documents
        if request.search_method == "hybrid" and request.alpha is not None:
            retrieved_docs = hybrid_retriever.hybrid_search(
                query=request.question,
                k=request.top_k,
                alpha=request.alpha,
            )
        else:
            retrieved_docs = hybrid_retriever.search(
                query=request.question,
                k=request.top_k,
                method=request.search_method,
            )

        # Generate answer
        result = rag_chain.generate_answer(
            question=request.question,
            documents=retrieved_docs,
        )

        return QueryResponse(**result)

    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/stream")
async def query_stream(request: QueryRequest):
    """
    Query the RAG system with streaming response.

    Args:
        request: Query parameters
    """
    if not hybrid_retriever or not rag_chain:
        raise HTTPException(
            status_code=400,
            detail="System not initialized. Please ingest documents first.",
        )

    async def generate():
        try:
            # Retrieve documents
            retrieved_docs = hybrid_retriever.search(
                query=request.question,
                k=request.top_k,
                method=request.search_method,
            )

            # Stream answer
            for chunk in rag_chain.generate_with_streaming(
                question=request.question,
                documents=retrieved_docs,
            ):
                yield chunk
                await asyncio.sleep(0.01)  # Small delay for streaming effect

        except Exception as e:
            logger.error(f"Streaming query failed: {e}")
            yield f"Error: {str(e)}"

    return StreamingResponse(generate(), media_type="text/plain")


@app.post("/evaluate")
async def evaluate(
    file: UploadFile = File(...),
    search_method: str = "hybrid",
    top_k: int = 5,
    alpha: float = 0.5
):
    """
    Evaluate the RAG system using RAGAS metrics from uploaded CSV.

    Args:
        file: CSV file with 'question' and 'ground_truth' columns
        search_method: Search method to use (hybrid, vector, bm25)
        top_k: Number of documents to retrieve
        alpha: Hybrid search weight (only used if search_method is hybrid)
    """
    if not hybrid_retriever or not rag_chain:
        raise HTTPException(
            status_code=400,
            detail="System not initialized. Please ingest documents first.",
        )

    try:
        # Read CSV file
        import csv
        import io

        content = await file.read()
        csv_content = content.decode('utf-8')
        csv_reader = csv.DictReader(io.StringIO(csv_content))
        rows = list(csv_reader)

        if not rows:
            raise HTTPException(status_code=400, detail="CSV file is empty")

        # Extract questions and ground truths
        questions = []
        ground_truths = []

        for row in rows:
            if 'question' not in row:
                raise HTTPException(
                    status_code=400,
                    detail="CSV must have 'question' column"
                )
            questions.append(row['question'])

            # Ground truth is optional
            if 'ground_truth' in row:
                ground_truths.append(row['ground_truth'])

        logger.info(f"Evaluating {len(questions)} questions with {search_method} search")

        # Generate answers for questions
        answers = []
        contexts = []

        for question in questions:
            # Retrieve documents based on search method
            if search_method == "hybrid":
                docs = hybrid_retriever.hybrid_search(
                    query=question,
                    k=top_k,
                    alpha=alpha
                )
            else:
                docs = hybrid_retriever.search(
                    query=question,
                    k=top_k,
                    method=search_method
                )

            # Generate answer
            result = rag_chain.generate_answer(question, docs)

            answers.append(result["answer"])
            contexts.append([doc.page_content for doc in docs])

        # Evaluate
        evaluator = RAGASEvaluator()
        eval_results = evaluator.evaluate(
            questions=questions,
            answers=answers,
            contexts=contexts,
            ground_truths=ground_truths if ground_truths else None,
        )

        return {
            "scores": eval_results["overall_scores"],
            "num_questions": len(questions),
            "search_method": search_method,
            "top_k": top_k,
            "metrics_used": eval_results["metrics_used"]
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/evaluate/json")
async def evaluate_json(request: EvaluationRequest):
    """
    Evaluate the RAG system using RAGAS metrics (JSON request).

    Args:
        request: Evaluation parameters
    """
    if not hybrid_retriever or not rag_chain:
        raise HTTPException(
            status_code=400,
            detail="System not initialized. Please ingest documents first.",
        )

    try:
        # Generate answers for questions
        answers = []
        contexts = []

        for question in request.questions:
            # Retrieve and generate
            docs = hybrid_retriever.search(question, k=5)
            result = rag_chain.generate_answer(question, docs)

            answers.append(result["answer"])
            contexts.append([doc.page_content for doc in docs])

        # Evaluate
        evaluator = RAGASEvaluator()
        eval_results = evaluator.evaluate(
            questions=request.questions,
            answers=answers,
            contexts=contexts,
            ground_truths=request.ground_truths,
        )

        return eval_results

    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents/list")
async def list_documents():
    """
    List all ingested documents with their metadata.

    Returns:
        List of unique source files in the vector store
    """
    if not vector_store_manager or not vector_store_manager.vectorstore:
        return {"documents": [], "message": "No documents ingested"}

    try:
        # Get all documents from the collection
        collection = vector_store_manager.vectorstore._collection
        results = collection.get()

        # Extract unique source files
        source_files = {}
        if results and results['metadatas']:
            for metadata in results['metadatas']:
                source = metadata.get('source_file', 'unknown')
                if source not in source_files:
                    source_files[source] = {
                        'source_file': source,
                        'file_type': metadata.get('file_type', 'unknown'),
                        'chunk_count': 0
                    }
                source_files[source]['chunk_count'] += 1

        return {
            "documents": list(source_files.values()),
            "total_files": len(source_files),
            "total_chunks": len(results['metadatas']) if results and results['metadatas'] else 0
        }

    except Exception as e:
        logger.error(f"Failed to list documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/documents/delete")
async def delete_document(source_file: str):

    global vector_store_manager, hybrid_retriever, all_chunks

    if not vector_store_manager or not vector_store_manager.vectorstore:
        raise HTTPException(status_code=400, detail="No documents ingested")

    try:
        collection = vector_store_manager.vectorstore._collection

        results = collection.get()

        ids_to_delete = []
        if results and results['metadatas']:
            for i, metadata in enumerate(results['metadatas']):
                if metadata.get('source_file') == source_file:
                    ids_to_delete.append(results['ids'][i])

        if not ids_to_delete:
            raise HTTPException(status_code=404, detail=f"Document not found: {source_file}")

        collection.delete(ids=ids_to_delete)

        all_chunks = [chunk for chunk in all_chunks
                     if chunk.metadata.get('source_file') != source_file]

        if all_chunks:
            hybrid_retriever = HybridRetriever(
                vectorstore=vector_store_manager.vectorstore,
                documents=all_chunks,
                alpha=settings.hybrid_search_weight,
            )
        else:
            hybrid_retriever = None

        logger.info(f"Deleted {len(ids_to_delete)} chunks from {source_file}")

        return {
            "message": f"Successfully deleted document: {source_file}",
            "chunks_deleted": len(ids_to_delete),
            "remaining_chunks": len(all_chunks)
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/documents/clear")
async def clear_all_documents():

    global vector_store_manager, hybrid_retriever, rag_chain, all_chunks

    if not vector_store_manager or not vector_store_manager.vectorstore:
        return {"message": "No documents to clear"}

    try:
        vector_store_manager.delete_collection()

        vector_store_manager = None
        hybrid_retriever = None
        rag_chain = None
        all_chunks = []

        logger.info("Cleared all documents from vector store")

        return {
            "message": "All documents cleared successfully",
            "status": "success"
        }

    except Exception as e:
        logger.error(f"Failed to clear documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
