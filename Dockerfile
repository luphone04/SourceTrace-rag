# Streamlit app for Hugging Face Spaces
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ ./src/
COPY config/ ./config/
COPY .streamlit/ ./.streamlit/
COPY .env.example .env

# Create data directories
RUN mkdir -p data/chroma_db data/uploads

# Streamlit runs on port 7860 by default on HF Spaces
EXPOSE 7860

# Health check
HEALTHCHECK CMD curl --fail http://localhost:7860/_stcore/health

# Run Streamlit (start API in background)
CMD uvicorn src.api:app --host 0.0.0.0 --port 8000 --loop asyncio & \
    streamlit run src/app.py --server.port=7860 --server.address=0.0.0.0 --server.headless=true
