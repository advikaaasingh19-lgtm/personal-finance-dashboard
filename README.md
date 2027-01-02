# 💰 FinPilot-AI: AI-Powered Personal Finance Dashboard

![CI](https://github.com/advikaaasingh19-lgtm/personal-finance-dashboard/actions/workflows/tests.yml/badge.svg)

An AI-powered personal finance dashboard built with **Python, Streamlit, Google Gemini API, and ChromaDB**.

FinPilot transforms bank-statement CSV files into interactive financial insights and uses an AI copilot to answer questions about spending, budgeting, and savings through transaction analytics and retrieval-augmented generation (RAG).

**Live Demo:** [FinPilot-AI](https://personal-finance-dashboard-latest.onrender.com/)

> ⏳ The demo runs on Render's free tier, so it sleeps when idle. The first load after a quiet period can take up to a minute while the container wakes up.

**Source Code:** [GitHub Repository](https://github.com/advikaaasingh19-lgtm/personal-finance-dashboard)

![FinPilot Dashboard](docs/dashboard.png)

---

## ✨ Features

### 📊 Interactive Finance Dashboard

- Upload bank-statement CSV files or explore the application using synthetic demo data.
- Automatically categorize transactions using customizable keyword-based rules.
- Learn new categorization rules when transactions are manually re-categorized.
- Ship with starter categories (food, transport, shopping, groceries, entertainment, utilities, fitness) so new users see a meaningful breakdown immediately.
- **AI category suggestions:** Gemini proposes categories for uncategorized merchants. You review and edit them, and only approved suggestions are saved (and learned as keywords). Descriptions that differ only by a reference number are merged into one merchant, and only cleaned merchant names are sent to the model, never amounts or dates. The model can only pick from a fixed category list, and the app tracks how many suggestions you accept unchanged.
- Visualize spending by category, monthly income versus expenses, spending trends, top merchants, and cumulative expenses.
- Set monthly category budgets with progress indicators and over-budget alerts.
- Generate insights such as highest spending categories, month-over-month changes, and largest expenses.
- Filter transactions by date range and category.
- Export categorized transactions to CSV.

### 🤖 AI Finance Copilot

**1. Gemini Function Calling**

- Integrates Google Gemini with custom Python analytics tools.
- Supports category-wise spending analysis, monthly expense comparisons, top spending categories, and merchant search (for example "How much did I spend on Swiggy?").
- Computes numerical results directly from transaction data rather than relying on the language model to perform calculations.
- Validates tool arguments against available categories and months.

**2. Retrieval-Augmented Generation (RAG)**

- Answers financial knowledge questions using a curated knowledge base.
- Generates embeddings using Gemini Embeddings.
- Stores and retrieves relevant document chunks using ChromaDB.
- Provides source titles and URLs to support knowledge-grounded responses.

**3. Model Fallback**

- Supports multiple Gemini models through a configurable fallback mechanism.
- Improves resilience when a configured model is unavailable.

---

## 🧠 System Architecture

```mermaid
flowchart TD
    A["User"] --> B["Streamlit Dashboard"]
    B --> C["AI Finance Copilot"]

    C --> D["Gemini Function Calling"]
    C --> E["RAG Pipeline"]

    D --> F["Python Analytics Tools"]
    F --> G["Transaction Data"]

    E --> H["Gemini Embeddings"]
    H --> I["ChromaDB Vector Database"]
    I --> J["Retrieved Knowledge + Sources"]

    G --> K["Gemini Response"]
    J --> K

    K --> L["Financial Answer with Calculations and Sources"]
```

### How the AI Copilot Works

1. `build_knowledge.py` reads text documents from `knowledge_base/`, splits them into chunks, generates embeddings, and stores them in ChromaDB.
2. `rag.py` embeds the user's question and retrieves relevant passages with their source metadata.
3. `finance_ai.py` provides Gemini with custom analytics tools and retrieved knowledge context.
4. Gemini can invoke Python tools to retrieve exact financial calculations from the transaction dataset.
5. The model generates a natural-language response using computed results and relevant knowledge sources.

The knowledge index is built automatically if it does not already exist.

### Deployment Architecture

```text
Your computer --docker build--> Docker image --docker push--> Docker Hub
                                                                  |
                                              Render pulls the image and runs it
                                                                  v
                                  Streamlit app  (GEMINI_API_KEY and GEMINI_MODELS
                                  are set in Render, never stored in the image)
                                                                  |
                                           Gemini API  +  ChromaDB (inside the container)
```

The app is packaged as a Docker image, so it runs the same way on a laptop and on Render.

---

## 📈 Evaluation Framework

FinPilot includes a dedicated evaluation framework to measure the correctness of its analytics and retrieval components.

### Evaluation Coverage

| Component | Evaluation Coverage |
|---|---:|
| Analytics | 20 test questions (5 category, 5 month comparison, 4 top categories, 6 merchant search) |
| RAG | 15 knowledge retrieval questions |
| Gemini tool calling | 20 test questions configured |
| Unit testing | 160 automated tests |

### Current Evaluation Results

| Metric | Result |
|---|---:|
| Analytics questions passed | 20/20 |
| Analytics numerical accuracy | 100% |
| RAG Hit Rate@1 | 100% |
| RAG Hit Rate@3 | 100% |
| Automated unit tests | 160/160 passed |

### Evaluation Overview

![FinPilot-AI Evaluation Results](docs/evaluation_results.png)

### Evaluation Methodology and Limitations

- Analytics results are compared against independently calculated ground-truth values using synthetic demo transactions generated with a fixed seed and a fixed end date, so expected answers are identical on every run.
- The evaluation data is categorized with a frozen rule set (`evaluation/eval_categories.json`) that the app never edits, giving eight expense categories (food delivery, coffee, transport, shopping, groceries, bills, entertainment, fitness). Earlier versions used data that was entirely "Uncategorized", which made category questions trivial.
- The analytics evaluation checks that the Python tools agree with a second, independent implementation. It does not test the language model; that is the job of the Gemini tool-calling evaluation below.
- RAG retrieval results are measured against expected document titles.
- The current knowledge base contains two documents, so retrieval scores should be interpreted in the context of this small corpus.
- Live Gemini tool-calling evaluation is currently disabled in the saved benchmark run to avoid API quota consumption. Its accuracy has not yet been established by the current report.
- Unit-test results represent the verified local test run.

### Running the Evaluation

```bash
python -m evaluation.run_eval
```

The framework generates:

- `evaluation/results/evaluation_results.json`
- `evaluation/results/evaluation_results.csv`

---

## 🧪 Automated Testing

FinPilot uses **pytest** to test its analytics functionality.

The current test suite covers:

- Category-wise spending calculations.
- Case-insensitive category matching.
- Unknown category handling.
- Monthly expense comparisons.
- Same-month and missing-month comparisons.
- Top-category calculations and ordering.
- Excluding credit transactions from expenses.
- Merchant search, including plain-text (non-regex) matching and agreement with an independent calculation.
- AI categorization: output cleaning, unknown or malformed model answers, input sanitizing, caching and error handling (using a fake Gemini client, so no API calls).
- Retry, fallback and caching behaviour of the copilot.

Run the tests:

```bash
python -m pytest -v
```

---

## ⚙️ Continuous Integration

GitHub Actions automatically validates the project when code is pushed to the configured branches or a pull request is opened against `main`.

The CI workflow performs:

1. Repository checkout.
2. Python environment setup.
3. Dependency installation.
4. Automated pytest execution.
5. Python syntax validation using `compileall`.

Workflow configuration: `.github/workflows/tests.yml`

**Latest verified status:** All 160 automated tests and the Python syntax check passed.

---

## 🧯 Reliability and API Quota

The Gemini free tier allows only a small number of requests per day, so the copilot is built to degrade gracefully:

- **Instant answers:** one-click answers (spending by category, top categories, month comparison) are computed directly with pandas and never use the API.
- **Model switching:** when a model is overloaded (`503`/`504`) or times out, the app switches to the next model immediately instead of waiting, remembers which models are struggling for a minute, and tries the model that worked last first. A `429` quota error skips that model, and a bad API key stops immediately.
- **Caching:** an identical question on identical data is answered from memory with zero API requests.
- **Session limit:** each browser session is capped at a fixed number of live AI questions.
- **Speed:** every Gemini request has a 30-second timeout (never longer than the time left), the knowledge lookup is capped at 10 seconds, and each question has a 75-second total budget, so a stalled network gives a clear message instead of hanging. The limits are adjustable with `GEMINI_TIMEOUT_SECONDS` and `GEMINI_TOTAL_BUDGET_SECONDS`, and `GEMINI_THINKING_BUDGET=0` can be tried to speed up answers.
- **Direct answers:** questions that only concern your own transactions skip the knowledge-base lookup (one API call fewer), and simple questions are answered directly with pandas, with no API call at all: "How much did I spend on Swiggy?", top categories, spending in each category, and the latest-two-months comparison. Anything with extra conditions (a month, a merchant, a time range) goes to the AI instead. The evaluation turns that shortcut off so it measures the model.
- **Degraded mode:** if the AI is unavailable when you ask a guidance question, the app still shows the relevant knowledge-base passages with their sources, clearly labelled as not tailored to your transactions.
- **Safe errors:** users see a short message; raw API errors go to the server log only.
- **Tests:** these behaviours are covered by offline tests (`tests/test_ai_resilience.py`) that use a fake Gemini client, so CI never calls the API.

The live-API smoke test is `scripts/try_gemini_tools.py` and is run manually.

## 🚀 Getting Started

### Option A: Run with Docker

Requires [Docker](https://docs.docker.com/get-docker/).

```bash
git clone https://github.com/advikaaasingh19-lgtm/personal-finance-dashboard.git
cd personal-finance-dashboard

# Add your Gemini API key (see "Configure the Gemini API Key" below)
echo "GEMINI_API_KEY=your_key_here" > .env

# Build the image and run the container
docker build -t finpilot .
docker run --rm -p 8501:8501 --env-file .env finpilot
```

Open [http://localhost:8501](http://localhost:8501).

- `.env` is listed in `.dockerignore`, so it is never copied into the image. The key is passed in when the container starts.
- If port 8501 is already in use, map another one, for example `-p 8502:8501`, and open `http://localhost:8502`.
- Budgets and learned categories are stored inside the container, so they are lost when it stops.

### Option B: Run locally with Python

#### 1. Clone the Repository

```bash
git clone https://github.com/advikaaasingh19-lgtm/personal-finance-dashboard.git

cd personal-finance-dashboard
```

#### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```powershell
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

#### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

#### 4. Configure the Gemini API Key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_key_here
```

Get an API key from [Google AI Studio](https://aistudio.google.com/).

Never commit your API key to GitHub.

Optional settings in the same file: `GEMINI_MODELS` (comma-separated model order), `GEMINI_TIMEOUT_SECONDS`, `GEMINI_TOTAL_BUDGET_SECONDS` and `GEMINI_THINKING_BUDGET`. See `.env.example`.

#### 5. Run the Application

```bash
streamlit run finance_app.py
```

The application will be available at:

```text
http://localhost:8501
```

#### 6. Build the Knowledge Index (Optional)

```bash
python build_knowledge.py
```

The application can also build the index automatically when needed.

---

## ☁️ Deploying to Render

The live demo runs on [Render](https://render.com) as a Docker image pulled from Docker Hub.

**Update the live site**

```bash
# 1. Build the image (linux/amd64 is what Render runs)
docker build --platform linux/amd64 -t <dockerhub-user>/personal-finance-dashboard:latest .

# 2. Log in once, then upload the image
docker login
docker push <dockerhub-user>/personal-finance-dashboard:latest
```

3. In Render, open the service and click **Manual Deploy → Deploy latest reference**.

If Render keeps serving an old version, push the image under a new tag (for example `:v3`), set the service's image URL in **Settings** to that tag, and deploy again.

To redeploy automatically on every push instead, create a new Render web service from the GitHub repository with the **Docker** runtime.

**Environment variables** (Render → Environment)

| Key | Value |
|---|---|
| `GEMINI_API_KEY` | your Gemini API key |
| `GEMINI_MODELS` | optional, comma-separated model order, for example `gemini-3.6-flash,gemini-3.7-flash` |

**Port:** Render provides the port through the `PORT` environment variable. The Dockerfile's start command uses it and falls back to 8501 locally. The knowledge index is built in the background at startup, so a slow Gemini call can never stop the app from starting.

**Free tier notes**

- **Cold starts:** the service sleeps after a period of inactivity, so the first request wakes it up and is slow.
- **Temporary disk:** the container's filesystem is wiped on every restart or redeploy. The vector index is rebuilt automatically, but `budgets.json` and any categories learned at runtime are **not** persistent.
- **Secrets:** keep the API key in Render's Environment settings, never in the repository or the Dockerfile.

---

## 📄 CSV Input Format

Upload a CSV file containing these columns:

| Column | Example | Description |
|---|---|---|
| `Date` | `05 Nov 2026` | Transaction date |
| `Details` | `SWIGGY ORDER` | Merchant or description |
| `Amount` | `1,250.00` | Transaction amount |
| `Debit/Credit` | `Debit` | Transaction type |

The parser supports comma-separated amounts and flexible day-first date parsing.

---

## 🏷️ Transaction Categorization

Categories are maintained in `categories.json`. The evaluation uses its own frozen copy, `evaluation/eval_categories.json`, so using the app never changes evaluation results.

Example:

```json
{
  "Uncategorized": [],
  "travel": ["ETIHAD AIRWAYS"]
}
```

Categorization uses case-insensitive keyword matching with contains-based matching.

When a user manually changes a transaction category, the application can learn the corresponding merchant keyword.

---

## 📚 Extending the Knowledge Base

Add `.txt` documents inside `knowledge_base/`.

Use the following format:

```text
TITLE: Budgeting Basics
SOURCE: https://example.com/budgeting

First paragraph of content.

Second paragraph of content.
```

Rebuild the knowledge index:

```bash
python build_knowledge.py
```

Use reliable financial education sources and valid URLs.

---

## 🗂️ Project Structure

```text
finance_app.py        # Streamlit app (UI, charts, tabs)
finance_ai.py         # Gemini copilot: tools, model fallback, timeouts, direct answers
ai_categorize.py      # AI category suggestions for uncategorized merchants
rag.py                # Retrieval: embed the question, search ChromaDB
build_knowledge.py    # Ingestion: chunk, embed and index knowledge files
demo_data.py          # Synthetic demo transactions
knowledge_base/       # .txt files with TITLE / SOURCE headers
categories.json       # Category -> keywords rules used by the app
evaluation/           # Evaluation framework, questions and frozen category rules
tests/                # Automated tests (no network or API key needed)
scripts/              # Manual tools: speed diagnosis and live Gemini smoke test
docs/                 # Images and architecture notes
Dockerfile            # Container image definition
.dockerignore         # Keeps .env, CSV files and test files out of the image
.env.example          # Template for environment variables
requirements.txt      # Python dependencies
pytest.ini            # Test configuration
.github/workflows/    # GitHub Actions CI
```

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Streamlit | Interactive dashboard |
| Pandas & NumPy | Data processing and analytics |
| Plotly | Interactive visualizations |
| Google Gemini API | AI copilot and embeddings |
| Function Calling | Transaction analytics integration |
| ChromaDB | Vector database |
| RAG | Knowledge retrieval and grounded responses |
| Pytest | Automated testing |
| GitHub Actions | Continuous integration |
| Docker | Containerized deployment |
| Render | Hosting |
| Git & GitHub | Version control |

---

## 🔐 Privacy and Security

- Transaction CSV files are excluded from Git using `.gitignore`.
- API keys are stored in environment variables locally and deployment secrets in production.
- The Docker image never contains your `.env` file or CSV statements, because both are listed in `.dockerignore`.
- AI category suggestions send only cleaned merchant names to Gemini, never amounts or dates.
- The public demo is shared, so use the built-in demo data there instead of uploading real statements.
- When the AI copilot is used, relevant transaction information and prompts may be sent to the Gemini API for processing.
- Avoid uploading sensitive financial information when using demo or public deployments.
- FinPilot does not replace professional financial advice.

---

## 🗺️ Future Improvements

- Combine transaction analytics and financial knowledge retrieval into richer contextual answers.
- Expand the financial knowledge base and improve retrieval evaluation.
- Conduct quota-aware Gemini tool-calling benchmarks.
- Add persistent cloud storage for budgets and categories.
- Support additional bank-statement formats.
- Expand automated testing and improve evaluation coverage.
- Add a `docker-compose` setup and a CI step that builds the Docker image.

---

## 📜 License

This project is licensed under the MIT License.
