FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY services/rag-agent/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY services/rag-agent/src /app/src
COPY data /app/data

CMD ["uvicorn", "diig_rag_agent.main:app", "--host", "0.0.0.0", "--port", "8000"]
