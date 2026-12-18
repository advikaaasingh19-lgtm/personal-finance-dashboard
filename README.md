# 💰 FinPilot: AI-Powered Personal Finance Dashboard

A Streamlit app that turns a bank-statement CSV into an interactive dashboard, with an AI copilot that answers questions about your spending and explains budgeting and saving concepts with cited sources.

**🔗 Live demo:** [https://personal-finance-dashboard-latest.onrender.com](https://personal-finance-dashboard-latest.onrender.com)

> ⏳ The demo runs on Render's free tier, so it sleeps when idle. The first load after a quiet period can take up to a minute while the container wakes up.

![FinPilot dashboard overview](docs/dashboard.png)

## ✨ Features

### Dashboard
- 📂 Upload a bank statement CSV, or try the built-in demo data
- 🏷️ Keyword-based auto-categorization that **learns** when you re-categorize a transaction
- 📊 Charts: expenses by category, monthly income vs. expenses, category trends, top merchants, cumulative spend
- 🎯 Monthly budgets per category with progress bars and over-budget alerts
- 💡 Auto-generated insights (biggest category, month-over-month change, largest expense)
- 🔎 Filters by date range and category
- ⬇️ Export categorized expenses to CSV

### 🤖 FinPilot AI Copilot
- **Function calling:** Gemini calls Python analytics tools (category spending, month-to-month comparison, top categories) so figures are computed from your data, not guessed.
- **RAG (retrieval-augmented generation):** questions about budgeting and saving are answered from a curated knowledge base, retrieved with Gemini embeddings and stored in ChromaDB, with source titles and URLs for citations.
- **Model fallback:** tries several Gemini models in order if one fails.

## 🧠 How the Copilot Works

```
User question
     │
     ├──► Gemini + Python tools ──► exact numbers from your transactions
     │
     └──► Embed question ──► ChromaDB similarity search ──► relevant passages + sources
                                      │
                                      ▼
                        Gemini writes the final answer
```

1. `build_knowledge.py` reads `knowledge_base/*.txt`, splits them into chunks, embeds each chunk, and stores them in a ChromaDB collection.
2. `rag.py` embeds the user's question and retrieves the closest passages along with their `TITLE` and `SOURCE`.
3. `finance_ai.py` gives Gemini the analytics tools and the retrieved context, and instructs it to cite sources and never invent amounts.
4. If the index doesn't exist yet (for example, in a fresh container), it is built automatically on the first question.

## 🏗️ Deployment Architecture

```
GitHub (main) ──push──► Render ──builds──► Docker image ──runs──► Streamlit app
                                                │
                                                ├── GEMINI_API_KEY (Render env var)
                                                └── Gemini API  +  ChromaDB (in-container)
```

The app is packaged as a Docker image, so it runs the same way on your laptop and on Render.

## 🚀 Getting Started

### Option A: Run with Docker (recommended)

Requires [Docker](https://docs.docker.com/get-docker/).

```bash
# 1. Clone the repo
git clone https://github.com/advikaaasingh19-lgtm/personal-finance-dashboard.git
cd personal-finance-dashboard

# 2. Add your Gemini API key (see "API key" below)
echo "GEMINI_API_KEY=your_key_here" > .env

# 3. Build the image
docker build -t finpilot .

# 4. Run the container
docker run --rm -p 8501:8501 --env-file .env finpilot
```

Open [http://localhost:8501](http://localhost:8501).

Handy extras:

```bash
# keep your categories and budgets between runs
docker run --rm -p 8501:8501 --env-file .env \
  -v "$(pwd)/data:/app/data" finpilot

# rebuild after changing code or requirements
docker build --no-cache -t finpilot .
```

> If your container uses a different port or app path, adjust the `-p` mapping and the volume target to match your `Dockerfile`.

### Option B: Run locally with Python

```bash
git clone https://github.com/advikaaasingh19-lgtm/personal-finance-dashboard.git
cd personal-finance-dashboard

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run finance_app.py
```

### 🔑 API key

Create a free key in [Google AI Studio](https://aistudio.google.com/), then add it to a file named `.env` in the project root:

```
GEMINI_API_KEY=your_key_here
```

`.env` is git-ignored and listed in `.dockerignore`, so it is never baked into the image. Never commit your key.

### 📚 Build the knowledge index (optional locally)

```bash
python build_knowledge.py
```

The app also builds the index automatically on first use if it is missing.

## ☁️ Deploying to Render

FinPilot is deployed on [Render](https://render.com) as a Docker web service.

1. Push the repo to GitHub. Make sure `.env` and `chroma_db/` are git-ignored.
2. In Render, click **New → Web Service** and connect your GitHub repo.
3. Set **Runtime** to **Docker** (Render detects the `Dockerfile` in the repo root) and choose the `main` branch.
4. Under **Environment**, add:

   | Key | Value |
   |---|---|
   | `GEMINI_API_KEY` | your Gemini API key |

5. Click **Create Web Service**. Render builds the image and starts the container.
6. Every push to `main` triggers an automatic redeploy.

**Port note:** Render provides the port through the `PORT` environment variable. The container must start Streamlit on that port and on `0.0.0.0`, for example:

```dockerfile
CMD ["sh", "-c", "streamlit run finance_app.py --server.port=${PORT:-8501} --server.address=0.0.0.0"]
```

### Things to know about the free tier

- **Cold starts:** the service sleeps after a period of inactivity, so the first request wakes it up and is slow.
- **Temporary disk:** the container's filesystem is wiped on every restart or redeploy. The vector index is rebuilt automatically, but `budgets.json` and any categories learned at runtime are **not** persistent.
- **Secrets:** keep the API key in Render's Environment settings, never in the repo or the Dockerfile.

## 📄 CSV Format

| Column         | Example        | Notes                                                    |
|----------------|----------------|----------------------------------------------------------|
| `Date`         | `05 Nov 2026`  | `DD Mon YYYY` (falls back to flexible day-first parsing) |
| `Details`      | `SWIGGY ORDER` | Merchant / description                                   |
| `Amount`       | `1,250.00`     | Commas are handled                                       |
| `Debit/Credit` | `Debit`        | `Debit` or `Credit`                                      |

## 🏷️ Categories

Categories live in `categories.json` as `"Category": ["keyword1", "keyword2"]`. Matching is case-insensitive and uses *contains* logic.

```json
{
  "Uncategorized": [],
  "travel": ["ETIHAD AIRWAYS"]
}
```

## 📖 Adding Knowledge for the Copilot

Add a `.txt` file to `knowledge_base/` in this format:

```
TITLE: Budgeting Basics
SOURCE: https://example.com/budgeting

First paragraph of content.

Second paragraph of content.
```

Use real URLs in `SOURCE:`, since these are what the copilot cites. Then re-run `python build_knowledge.py`, or restart the app so the index rebuilds. With Docker, rebuild the image so the new files are included.

## 🗂️ Project Structure

```
finance_app.py       # Streamlit app (UI, charts, tabs)
finance_ai.py        # Gemini copilot: tools, function calling, model fallback
rag.py               # Retrieval: embed query, search ChromaDB
build_knowledge.py   # Ingestion: chunk, embed, and index knowledge files
knowledge_base/      # .txt files with TITLE / SOURCE headers
categories.json      # Category → keywords mapping
budgets.json         # Auto-generated when you save budgets (git-ignored)
Dockerfile           # Container image definition
.dockerignore        # Keeps .env, venv, chroma_db and data out of the image
requirements.txt     # Python dependencies
```

## 🛠️ Tech Stack

Python · Streamlit · Pandas · NumPy · Plotly · Gemini API (`google-genai`) · ChromaDB · python-dotenv · Docker · Render

## 🔒 Privacy & Security

- Transactions are processed in the running app. Don't commit real bank statements (`*.csv` is git-ignored).
- When you use the copilot, summaries of your spending are sent to the Gemini API to produce answers.
- API keys live in `.env` locally (never copied into the Docker image) and in Render environment variables when deployed.
- The public demo is shared, so use the built-in demo data there rather than uploading real statements.

## ⚠️ Disclaimer

FinPilot provides general information and analytics, not financial advice.

## 🔮 Roadmap

- Combine spending analytics and knowledge retrieval in a single answer
- Persistent storage for budgets and categories (Render disk or a hosted database)
- Support for more bank statement formats
- `docker-compose` setup and a CI pipeline that builds and tests the image

## 📜 License

MIT
