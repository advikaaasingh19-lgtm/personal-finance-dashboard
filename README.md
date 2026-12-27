# 💰 FinPilot-AI: AI-Powered Personal Finance Dashboard

An AI-powered personal finance dashboard built with **Python, Streamlit, Google Gemini API, and ChromaDB**.

FinPilot transforms bank-statement CSV files into interactive financial insights and uses an AI copilot to answer questions about spending, budgeting, and savings through transaction analytics and retrieval-augmented generation (RAG).

**Live Demo:** [FinPilot-AI](https://personal-finance-dashboard-latest.onrender.com/)

**Source Code:** [GitHub Repository](https://github.com/advikaaasingh19-lgtm/personal-finance-dashboard)

![FinPilot Dashboard](docs/dashboard.png)

---

## ✨ Features

### 📊 Interactive Finance Dashboard

- Upload bank-statement CSV files or explore the application using synthetic demo data.
- Automatically categorize transactions using customizable keyword-based rules.
- Learn new categorization rules when transactions are manually re-categorized.
- Visualize spending by category, monthly income versus expenses, spending trends, top merchants, and cumulative expenses.
- Set monthly category budgets with progress indicators and over-budget alerts.
- Generate insights such as highest spending categories, month-over-month changes, and largest expenses.
- Filter transactions by date range and category.
- Export categorized transactions to CSV.

### 🤖 AI Finance Copilot

**1. Gemini Function Calling**

- Integrates Google Gemini with custom Python analytics tools.
- Supports category-wise spending analysis, monthly expense comparisons, and top spending categories.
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

---

## 📈 Evaluation Framework

FinPilot includes a dedicated evaluation framework to measure the correctness of its analytics and retrieval components.

### Evaluation Coverage

| Component | Evaluation Coverage |
|---|---:|
| Analytics | 15 test questions |
| RAG | 15 knowledge retrieval questions |
| Gemini tool calling | 15 test questions configured |
| Unit testing | 9 automated tests |

### Current Evaluation Results

| Metric | Result |
|---|---:|
| Analytics questions passed | 15/15 |
| Analytics numerical accuracy | 100% |
| RAG Hit Rate@1 | 100% |
| RAG Hit Rate@3 | 100% |
| Automated unit tests | 9/9 passed |

### Evaluation Overview

![FinPilot-AI Evaluation Results](docs/evaluation_results.png)

### Evaluation Methodology and Limitations

- Analytics results are compared against independently calculated ground-truth values using synthetic demo transactions.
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

**Latest verified status:** All 9 automated tests and the Python syntax check passed.

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/advikaaasingh19-lgtm/personal-finance-dashboard.git

cd personal-finance-dashboard
```

### 2. Create a Virtual Environment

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

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Gemini API Key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_key_here
```

Get an API key from [Google AI Studio](https://aistudio.google.com/).

Never commit your API key to GitHub.

### 5. Run the Application

```bash
streamlit run finance_app.py
```

The application will be available at:

```text
http://localhost:8501
```

### 6. Build the Knowledge Index (Optional)

```bash
python build_knowledge.py
```

The application can also build the index automatically when needed.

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

Categories are maintained in `categories.json`.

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
| Git & GitHub | Version control |

---

## 🔐 Privacy and Security

- Transaction CSV files are excluded from Git using `.gitignore`.
- API keys are stored in environment variables locally and deployment secrets in production.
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

---

## 📜 License

This project is licensed under the MIT License.