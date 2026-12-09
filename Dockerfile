# One image, two entry points:
#   API (default):  docker run -p 8000:8000 retail-agent
#   Streamlit app:  docker run -p 8501:8501 retail-agent \
#                     streamlit run app.py --server.port 8501 --server.address 0.0.0.0
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/app

RUN useradd --create-home --uid 1000 app
WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt requirements-api.txt ./
RUN pip install -r requirements-api.txt

COPY --chown=app:app . .
USER app

# Build the knowledge-base index and SQLite copy at image build time (this also
# downloads the ONNX embedding model), so containers start ready to serve.
RUN python -c "from retail_agent.knowledge_base import ensure_knowledge_base_built; \
from retail_agent.data import ensure_sqlite_db; \
ensure_knowledge_base_built(); ensure_sqlite_db()"

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
