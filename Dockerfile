# Python 3.13 matches your computer and your GitHub Actions tests.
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

# Render sets PORT; locally it falls back to 8501.
CMD ["sh", "-c", "streamlit run finance_app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]
