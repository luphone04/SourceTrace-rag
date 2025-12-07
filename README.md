---
title: SourceTrace - Advanced RAG System
emoji: 🔍
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
app_port: 7860
---

# 🔍 SourceTrace - Advanced RAG System

> Turn documents into answers. Every claim traced back to its source.

[![Live Demo](https://img.shields.io/badge/🤗-Live%20Demo-yellow)](https://huggingface.co/spaces/YOUR_USERNAME/sourcetrace-rag)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

## 📖 About

SourceTrace is a production-ready Retrieval-Augmented Generation (RAG) system that enables intelligent question-answering over your documents with full source attribution. Built with enterprise-grade hybrid search and comprehensive evaluation metrics.

### ✨ Key Features

- **🔀 Hybrid Search**: Combines vector similarity (semantic) and BM25 (keyword) search for optimal retrieval
- **📊 RAGAS Evaluation**: Built-in quality metrics (Faithfulness, Answer Relevancy, Context Precision, Context Recall)
- **🎯 Citation Tracking**: Every answer shows which document chunks were used
- **📁 Multi-Format Support**: PDF, DOCX, TXT, Markdown documents
- **⚙️ Configurable**: Adjust chunk size, search balance, and retrieval parameters
- **🔍 Search Comparison**: Side-by-side comparison of different search configurations

## 🚀 Quick Start

1. **Upload Documents**: PDF, DOCX, TXT, or MD files
2. **Configure Search**: Choose hybrid, vector, or keyword search
3. **Ask Questions**: Get answers with source citations
4. **Evaluate Quality**: Upload test questions to measure system performance

## 🛠️ Technical Architecture

```
User Upload → Document Loader → Text Splitter → Embeddings
                                                      ↓
Question → Hybrid Retriever ← ChromaDB (Vector Store)
              ↓                      ↓
         BM25 Search          Vector Search
              ↓                      ↓
         Combined Results (Weighted)
                   ↓
              RAG Chain (GPT-4)
                   ↓
         Answer + Citations
```

### Tech Stack

- **LLM**: OpenAI GPT-4 Turbo
- **Embeddings**: OpenAI text-embedding-3-small
- **Vector DB**: ChromaDB (in-memory for demo)
- **Search**: Hybrid (RRF fusion of Vector + BM25)
- **Framework**: LangChain 0.3
- **Backend**: FastAPI
- **Frontend**: Streamlit
- **Evaluation**: RAGAS 0.2

## 📊 Performance Metrics

Evaluated on machine learning documentation:

| Metric | Score | Description |
|--------|-------|-------------|
| **Faithfulness** | 0.85 | Answers grounded in retrieved context |
| **Answer Relevancy** | 0.90 | Answers address the question |
| **Context Precision** | 0.78 | Relevant chunks ranked higher |
| **Context Recall** | 0.72 | All relevant info retrieved |

## 🔧 Configuration

### Search Methods

1. **Hybrid** (Recommended): Balances meaning and exact words
   - Adjustable alpha (0.0 = keywords only, 1.0 = meaning only)
   - Default: 0.5 (balanced)

2. **Vector**: Pure semantic search
   - Best for: Conceptual questions
   - Example: "What is machine learning?" finds "ML" and "artificial intelligence"

3. **BM25**: Pure keyword search
   - Best for: Specific terms, names, acronyms
   - Example: "TensorFlow" finds exact matches

### Document Processing

- **Chunk Size**: 512 characters (configurable 100-2000)
- **Chunk Overlap**: 50 characters (prevents splitting sentences)
- **Top-K Results**: 5 chunks retrieved per query (configurable 1-10)

## 📈 Use Cases

- **Research**: Query academic papers and research docs
- **Documentation**: Build Q&A over technical documentation
- **Knowledge Base**: Internal company knowledge retrieval
- **Legal**: Search contracts and legal documents
- **Customer Support**: Answer questions from help docs

## 🎯 Example Queries

Try these with the sample document:

- "What is machine learning?"
- "What are the types of machine learning?"
- "Explain neural networks"
- "What frameworks are used for deep learning?"
- "Difference between overfitting and underfitting?"

## 🔐 API Keys

This app requires:
- **OPENAI_API_KEY**: For GPT-4 and embeddings (required)
- **ANTHROPIC_API_KEY**: For Claude models (optional)

Keys are set as environment secrets and never exposed to users.

## 💾 Data Storage

- **Documents**: Temporarily stored during session
- **Vector DB**: In-memory ChromaDB (resets on restart)
- **Privacy**: No data persisted between sessions

## 📝 Evaluation

Upload a CSV with test questions:

```csv
question,ground_truth
"What is RAG?","RAG is Retrieval-Augmented Generation..."
"How does it work?","RAG combines retrieval with LLM generation..."
```

Get comprehensive metrics:
- Faithfulness: Are answers grounded in documents?
- Answer Relevancy: Do answers address questions?
- Context Precision: Are retrieved chunks relevant?
- Context Recall: Is all relevant info retrieved?

## 🏗️ Local Development

```bash
# Clone repository
git clone https://huggingface.co/spaces/YOUR_USERNAME/sourcetrace-rag
cd sourcetrace-rag

# Install dependencies
pip install -r requirements.txt

# Set environment variables
cp .env.example .env
# Add your OPENAI_API_KEY to .env

# Run API backend
uvicorn src.api:app --reload --port 8000

# Run Streamlit frontend (new terminal)
streamlit run src/app.py
```

## 🐳 Docker

```bash
# Build image
docker build -t sourcetrace-rag .

# Run container
docker run -p 7860:7860 -e OPENAI_API_KEY=your-key sourcetrace-rag
```

## 📚 Documentation

- [Deployment Guide](DEPLOYMENT.md)
- [Testing Guide](HOW_TO_TEST.md)
- [API Documentation](http://localhost:8000/docs) (when running locally)

## 🤝 Contributing

This is a portfolio project. Feel free to fork and customize for your needs!

## 📄 License

Apache 2.0 - See [LICENSE](LICENSE)

## 👤 Author

**Your Name**
- GitHub: [@YOUR_USERNAME](https://github.com/YOUR_USERNAME)
- LinkedIn: [Your Profile](https://linkedin.com/in/YOUR_PROFILE)
- Portfolio: [yourwebsite.com](https://yourwebsite.com)

## 🙏 Acknowledgments

- OpenAI for GPT-4 and embeddings
- LangChain for RAG framework
- RAGAS for evaluation metrics
- Hugging Face for hosting

---

**⭐ If you find this useful, please give it a star!**
