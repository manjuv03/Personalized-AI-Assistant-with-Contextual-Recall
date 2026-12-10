FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements-deploy.txt .
RUN pip install -r requirements-deploy.txt

COPY app ./app

# Chats, memories and logs are written here.
RUN mkdir -p data
ENV LLM_PROVIDER=gemini LLM_MODEL=gemini-3.5-flash-lite EMBEDDING_PROVIDER=gemini EMBEDDING_MODEL=gemini-embedding-001

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
