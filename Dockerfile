# Hugging Face Spaces Deployment
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ ./src/
COPY config/ ./config/
COPY .env.example .env

# Create data directories for temporary storage
RUN mkdir -p data/chroma_db data/uploads

# Expose Streamlit port (Hugging Face uses 7860 by default)
EXPOSE 7860

# Start both API and Streamlit
CMD uvicorn src.api:app --host 0.0.0.0 --port 8000 --loop asyncio & streamlit run src/app.py --server.port=7860 --server.address=0.0.0.0
