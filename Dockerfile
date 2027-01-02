# Python 3.13 matches local development and the GitHub Actions tests.
FROM python:3.13-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Install dependencies first so Docker can reuse this layer when only code changes.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy the app. Secrets are NOT copied (see .dockerignore): the API key is
# given to the container at run time, never baked into the image.
COPY . .

EXPOSE 8501

# Reports healthy once Streamlit answers. Uses Python, so no curl is needed.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:%s/_stcore/health' % os.getenv('PORT', '8501'), timeout=4)" || exit 1

# Render sets PORT; locally it falls back to 8501.
# The knowledge index is built in the background, so a slow or failing Gemini
# call can never stop the app from starting. If the build fails, the app
# builds the index on first use.
CMD ["sh", "-c", "(python build_knowledge.py || echo 'Knowledge index build failed; it will be retried on first use.') & exec streamlit run finance_app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]
