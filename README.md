# Folio — Book Recommendation Chatbot

Conversational book recommendation chatbot built with **FastAPI**, **NumPy** semantic search (**ONNX `all-MiniLM-L6-v2`**, zero PyTorch at runtime over 9,800 real books), **open-weights LLMs** (Groq `qwen/qwen3.8-27b` with `openai/gpt-oss-20b` fallback), and **Google Books** enrichment.

See [PROJECT_CONTEXT.md](./PROJECT_CONTEXT.md) and [ARCHITECTURE.md](./ARCHITECTURE.md) for requirements and system design.

## Features

- Free-text conversational recommendations with session follow-ups (e.g. *"shorter"*, *"more like #2"*)
- Multi-stage backend-orchestrated pipeline: guardrails → **Prompt Guard 2** safety check (`OF4`) → preference extraction → ONNX semantic search → parallel **Google Books** + **Open Library** free-borrow check (`OF1`) → grounded `book_id`-checked explanations
- Asks at most one clarifying question when a request is too vague or off-topic
- **OF2** genre quick-pick chips and year, language, length, availability, and free-borrow filters
- **OF3** Saved Books reading list persisted in browser `localStorage` (no account needed)
- Lightweight ONNX Runtime query embedder (~241 MB RSS, ~281 MB peak, zero PyTorch/pandas at runtime) — fits **Render Free (512 MB RAM)**
- Built-in rate limiting, per-IP daily limits, global daily cap, input validation, and XSS-safe rendering

See [docs/DEMO_AND_VIVA_GUIDE.md](./docs/DEMO_AND_VIVA_GUIDE.md) for a live demo script and viva Q&A cheat-sheet.

## Run Locally

**One-click launcher (Windows):** double-click [start.bat](./start.bat) (starts the server and opens `http://127.0.0.1:8000` in your browser).

**Or from PowerShell:**

```powershell
Set-Location "d:\Codes\book-chatbot"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` in your browser.

*(Optional: only if rebuilding `data/vectors.npy` and `data/books.json` from raw CSV, install `requirements.txt` and run `python scripts/build_index.py --input data/goodreads_data.csv`.)*

## Deploy on Render (Free Tier — \$0/mo)

`render.yaml` and `requirements-render.txt` are preconfigured for Render Free:

- **Build Command:** `pip install -r requirements-render.txt && python scripts/download_model.py`
- **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- **Health Check:** `/health`

### Required Secret Environment Variables (in Render Dashboard)

| Variable | Required | Default |
|---|---|---|
| `LLM_API_KEY` | Yes | — (your Groq API key) |
| `LLM_BASE_URL` | No | `https://api.groq.com/openai/v1` |
| `LLM_MODEL` | No | `qwen/qwen3.8-27b` |
| `LLM_FALLBACK_MODEL` | No | `openai/gpt-oss-20b` |
| `GOOGLE_BOOKS_API_KEY` | Recommended | — |
| `EMBEDDING_ONNX_FILE` | No | `onnx/model.onnx` |
| `RATE_LIMIT_PER_MIN` | No | `10` |
| `RATE_LIMIT_PER_DAY_IP` | No | `60` |
| `GLOBAL_DAILY_CAP` | No | `500` |

*Note: Render Free services sleep after 15 minutes of inactivity (~30–60s cold start). Open your live URL a minute before any demo.*

## Attribution

Book catalog metadata and descriptions come from the **Best Books (10k) Multi-Genre Data** dataset (Kaggle, `ishikajohari`), enriched at runtime with links, covers, and availability via the **Google Books API**.
