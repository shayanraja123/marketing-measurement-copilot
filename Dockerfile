# Marketing Measurement API: a small image that serves the exported model.
#
# Only what serving needs goes in: the API code, the shared response math and the 936 KB model export.
# No PyMC, no data, no 3.4 GB model file, so the image stays small and starts in about a second.
#
# Build:  docker build -t marketing-measurement-api .
# Run:    docker run --rm -p 8080:8080 marketing-measurement-api
# Then:   http://127.0.0.1:8080/docs

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

# Install dependencies first: this layer is cached and only rebuilds when requirements change
COPY api/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Don't run as root inside the container. The app files are handed to this user as they're copied
# (--chown), so it can read them no matter what permissions they had on the build machine.
RUN useradd --create-home appuser

COPY --chown=appuser:appuser measurement/__init__.py measurement/response.py ./measurement/
COPY --chown=appuser:appuser api/ ./api/
COPY --chown=appuser:appuser artifacts/regional_mmm_serving.json ./artifacts/

USER appuser

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request, os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"

# Cloud Run tells the container which port to use through $PORT
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
