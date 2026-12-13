FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# Install dependencies first to leverage Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application source and training scripts
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY pyproject.toml ./

# Train multi-horizon ML forecaster inside the container so scikit-learn versions always match
RUN python scripts/train_forecaster.py

EXPOSE 8000

# Respect platform-injected $PORT (Render / Railway / Cloud Run) with fallback to 8000
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]