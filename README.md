# 💰 FinPilot: AI-Powered Personal Finance Dashboard

A Streamlit app that turns a bank-statement CSV into an interactive dashboard, with an AI copilot that answers questions about your spending and explains budgeting and saving concepts with cited sources.

**🔗 Live demo:** [https://advika-finance-dashboard.streamlit.app/]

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
4. If the index doesn't exist yet (for example, on a fresh server), it is built automatically on the first question.

## 🚀 Getting Started

```bash
# 1. Clone the repo
git clone https://github.com/advikaaasingh19-lgtm/personal-finance-dashboard.git
cd personal-finance-dashboard

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your Gemini API key (see below)

# 5. Run the app
streamlit run finance_app.py
```

### 🔑 API key

Create a free key in [Google AI Studio](https://aistudio.google.com/), then add it to a file named `.env` in the project root:

```
GEMINI_API_KEY=your_key_here
```

`.env` is git-ignored. Never commit your key.

### 📚 Build the knowledge index (optional locally)

```bash
python build_knowledge.py
```

The app also builds the index automatically on first use if it is missing.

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

Use real URLs in `SOURCE:`, since these are what the copilot cites. Then re-run `python build_knowledge.py`, or restart the app so the index rebuilds.

## ☁️ Deployment (Streamlit Community Cloud)

1. Push the repo to GitHub (make sure `.env` and `chroma_db/` are git-ignored).
2. Go to [share.streamlit.io](https://share.streamlit.io), click **Create app**, and pick the repo, the `main` branch, and `finance_app.py`.
3. Under **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_key_here"
   ```
4. Deploy. Pushes to `main` redeploy automatically.

> **Note:** the server's disk is temporary. The vector index is rebuilt after a restart, and files like `budgets.json` are not permanent in the cloud.

## 🗂️ Project Structure

```
finance_app.py       # Streamlit app (UI, charts, tabs)
finance_ai.py        # Gemini copilot: tools, function calling, model fallback
rag.py               # Retrieval: embed query, search ChromaDB
build_knowledge.py   # Ingestion: chunk, embed, and index knowledge files
knowledge_base/      # .txt files with TITLE / SOURCE headers
categories.json      # Category → keywords mapping
budgets.json         # Auto-generated when you save budgets (git-ignored)
requirements.txt     # Python dependencies
```

## 🛠️ Tech Stack

Python · Streamlit · Pandas · NumPy · Plotly · Gemini API (`google-genai`) · ChromaDB · python-dotenv

## 🔒 Privacy & Security

- Transactions are processed in the running app. Don't commit real bank statements (`*.csv` is git-ignored).
- When you use the copilot, summaries of your spending are sent to the Gemini API to produce answers.
- API keys live in `.env` locally and in Streamlit Secrets when deployed.

## ⚠️ Disclaimer

FinPilot provides general information and analytics, not financial advice.

## 🔮 Roadmap

- Combine spending analytics and knowledge retrieval in a single answer
- Persistent storage for budgets and categories in the cloud
- Support for more bank statement formats

## 📜 License

MIT
