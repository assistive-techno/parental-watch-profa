# Base image Python slim
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download model from Hugging Face during build (to save time during startup)
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='maumakanpagii/indobertweet_bilstm_profane', local_dir='./RIll_model', local_dir_use_symlinks=False)"

# Copy application code
COPY main.py .
COPY classifier.py .

# Expose port
EXPOSE 8000

# Run uvicorn server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
