# Text-to-SQL Data Analytics Copilot

An interactive, production-ready AI data analytics copilot built with **Streamlit**, **Gemini (`google-genai`)**, **SQLite**, **Pandas**, and **Plotly**. Ask plain-English questions about the built-in retail database, or upload any CSV dataset of your own, and immediately get transparent read-only SQL queries, KPI metrics, interactive Plotly visualizations, and downloadable CSV results.

**Live App:** [Launch on Streamlit Community Cloud](https://text-to-sql-analytics-copilot-am7e9eeroeyo4snaxsfrzo.streamlit.app/)

---

## Key Features

- **Plain-English Text-to-SQL:** Translates natural-language questions into valid, read-only SQLite queries using Gemini structured outputs (Pydantic) with automatic retry and model fallback (`gemini-3.8-flash` -> `gemini-3.5-flash-lite` -> `gemini-3.5-flash`).
- **Bring Your Own Dataset (CSV Upload):** Upload one or multiple `.csv` files directly in the sidebar, with a one-click **Remove all** button to clear staged files. Uploaded files are sanitized into clean SQLite tables inside a session-isolated temporary database, and you can switch back to the sample retail database anytime.
- **Auto-Generated & Refreshable Questions:** Automatically generates 5 tailored starter questions based on your uploaded CSV schema, with a `🔄` refresh button to explore new angles and metrics on demand.
- **Full Dataset Preview:** Click **Preview Uploaded CSV** after uploading to inspect the entire dataset in an interactive, searchable, sortable table (with tabs when multiple CSVs are uploaded).
- **Automatic Visualizations & KPIs:** Renders KPI summary cards (`st.metric`), interactive Plotly charts (`bar`, `line`, `pie`, or `table`), an expandable **Generated SQL & Logic** block, and a downloadable CSV table for every query.
- **Live Schema Explorer:** Inspect any active table's columns, data types, primary keys, and row counts via `PRAGMA table_info`.
- **Two-Layer SQL Safety & Key Protection:** Enforces strict read-only SQL guardrails and keeps server-managed API keys hidden from the browser.

---

## Why Use This Instead of Pasting a CSV into AI Chat?

1. **Exact Math, Zero Hallucinations:** LLMs are unreliable at summing, averaging, or joining hundreds of raw rows in chat. Here, Gemini only writes the SQL query, and **SQLite computes the exact, deterministic answer**.
2. **Data Privacy:** Your raw rows and customer records never leave the database. Only the table schema (column names, types, and low-cardinality category values) is sent to Gemini.
3. **Scales Beyond Chat Limits:** Works cleanly across large tables and multi-table relational joins without hitting prompt context limits.
4. **Transparent & Auditable:** Every answer reveals the exact SQL query used so anyone can verify the calculation logic.
5. **Instant Dashboard UX:** Turns every question into KPI cards, interactive charts, and downloadable CSVs with zero coding required.

---

## How to Use It (3 Easy Steps)

### Option A: Explore the Built-in Retail Dataset
1. Open the app (live link above or run locally).
2. Click any prompt under **Sample Questions** in the sidebar, or type your own question in the search box and click **Run Analysis**.
3. Inspect the **Insight Logic**, expand **Generated SQL & Logic** to verify the query, interact with the Plotly chart, or click **Download CSV** to export results.

### Option B: Analyze Your Own CSV Dataset
1. In the sidebar under **Upload Your Dataset (CSV)**, upload one or more `.csv` files (use **Remove all** to clear selected files in one click) and click **Upload & Generate Questions**.
2. Click **Preview Uploaded CSV** anytime to view your full uploaded table(s), or open **Live Database Schema** to check sanitized table and column names.
3. Click any of the 5 AI-generated **Suggested Questions** (or hit `🔄` for 5 fresh ideas), or type your own question about your data.

---

## Architecture

```mermaid
flowchart LR
    U["User Question / CSV Upload (Streamlit UI)"] --> A["sql_agent.py (Schema Extractor)"]
    DB[("SQLite DB (Sample Retail or Session CSV)")] -. "PRAGMA table_info & Domain Values" .-> A
    A --> G["Gemini API (Pydantic Structured Output + Retry/Fallback)"]
    G --> V["Layer 1: Regex SQL Safety Validator"]
    V --> R["Layer 2: SQLite Read-Only URI (?mode=ro)"]
    R --> DB
    DB --> DF["Pandas DataFrame"]
    DF --> UI["KPI Metrics + Plotly Chart + CSV Table"]
```

### Repository Structure

```text
.
├── app.py              # Streamlit UI, CSV uploader/preview, KPIs & Plotly visualization engine
├── db_setup.py         # Relational schema creation & ~500-order retail dataset seeder
├── sql_agent.py        # Schema profiling, Gemini structured outputs, retry/fallback & SQL safety validator
├── run_app.bat         # One-click Windows launcher (creates .venv, installs deps, launches Streamlit)
├── requirements.txt    # Pinned Python dependencies
├── .env.example        # Environment variable template for GEMINI_API_KEY
└── README.md           # Documentation & deployment guide
```

---

## Defense-in-Depth SQL Safety Guardrails

To guarantee LLM-generated queries can never mutate or corrupt data, two independent safety layers are enforced in `sql_agent.py`:

1. **Strict Regex & Prefix Validation (`validate_sql_query`):**
   - Rejects any query that does not begin with `SELECT` or `WITH`.
   - Blocks SQL comments (`--`, `/* */`) and multi-statement separators (`;`).
   - Blocks dangerous keywords (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `ATTACH`, `DETACH`, `PRAGMA`, `EXEC`, `CREATE`, `REPLACE`, `TRUNCATE`, `VACUUM`, etc.).
2. **SQLite Read-Only URI Mode (`?mode=ro`):**
   - Every analytics query executes over a connection opened with `sqlite3.connect("file:...?mode=ro", uri=True)`, enforcing read-only access at the SQLite engine level.

---

## Built-in Sample Database Schema

`db_setup.py` automatically creates and seeds `retail_analytics.db` on first startup (zero-config for local runs and Streamlit Community Cloud):

- **`sales_reps`**: Sales representatives across regions with monthly quotas.
- **`customers`**: 80 customer accounts across segments (`Enterprise`, `Mid-Market`, `SMB`, `Startup`) and regions (`Metro Manila`, `Cebu`, `Davao`, `Luzon`, `Visayas`).
- **`products`**: 20 products across `Electronics`, `Office Gear`, `Software Licenses`, and `Accessories` with unit prices and costs.
- **`orders`**: ~500 multi-month retail orders spanning 12 months with statuses (`Completed`, `Returned`, `Pending`) and shipping fees.
- **`order_details`**: Line items with quantities, unit prices, discounts (`discount_pct`), and pre-computed net revenue (`line_total`).

---

## Local Setup

### Quickest Way on Windows
1. Copy `.env.example` to `.env` and set `GEMINI_API_KEY=your_actual_key` (optional, you can also enter a key in the sidebar).
2. Double-click **`run_app.bat`** to automatically create `.venv`, install `requirements.txt`, and launch the app.

### Manual Setup (Windows / macOS / Linux)
```bash
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\python.exe -m pip install -r requirements.txt
# macOS / Linux:        source .venv/bin/activate && pip install -r requirements.txt

cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_actual_key

streamlit run app.py
```

`retail_analytics.db` is created and seeded automatically on first launch. To re-seed manually:
```bash
python db_setup.py --force
```

---

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Create a new app on [Streamlit Community Cloud](https://share.streamlit.io/) pointing to `app.py`.
3. *(Optional)* Add `GEMINI_API_KEY = "your_key"` under **App Settings -> Secrets**. The server key stays strictly server-side and is never exposed in the browser UI, while visitors can still optionally enter their own key inside the collapsed override expander.
