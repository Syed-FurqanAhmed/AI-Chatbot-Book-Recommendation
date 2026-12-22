# ARCHITECTURE.md — Book Recommendation Chatbot

> SDLC Phase 3 (System Design). Companion to `PROJECT_CONTEXT.md`; if the two disagree, fix both. Written Wed 9 Dec 2026. Deadline: Sat 12 Dec 2026.
> Items marked **VERIFY** rest on third-party or recent information and must be checked at build time.

---

## 1. Design principles

1. **Reliable core first.** Three days, one developer: a small pipeline that works beats a large one that half works.
2. **Real books only.** The LLM never decides which books exist. Books come from the dataset; the LLM only reads them and explains.
3. **Backend-orchestrated.** Python code controls every step. The LLM is called for two narrow jobs, which suits small free models.
4. **Zero cost, swappable parts.** Provider, model and host are configuration, not code.
5. **Safe for a public link.** Keys stay on the server, with rate limits and a daily cap.

---

## 2. System architecture

```
 Browser (HTML/CSS/JS chat page)
    │  POST /api/chat  { messages: [...last N turns...] }
    ▼
 ┌──────────────────── FastAPI backend (single container) ────────────────────┐
 │  1. Guard      length limit, rate limit, daily cap, basic input checks      │
 │  2. Understand LLM call #1 → JSON: search_text, genres, similar_to,         │
 │                 needs_clarification, clarifying_question                    │
 │  3. Retrieve   embed search_text → cosine search over dataset vectors       │
 │                 → top-K candidates (+ optional genre filter)                │
 │  4. Enrich     Google Books lookup per top candidate (parallel, cached)     │
 │  5. Explain    LLM call #2 → short "why this fits" per book (grounded)      │
 │  6. Respond    { reply_text, cards[], clarifying_question? }                │
 └───────┬──────────────────┬──────────────────────┬───────────────────────────┘
         │                  │                      │
   Free hosted LLM     In-memory index         Google Books API
   (open-weights)      (numpy vectors +        (links, availability, cover)
                        book metadata)
```

**Two runtime stores, no database:**
- *Dataset index* (read-only): built from the Kaggle CSV at build time, loaded into memory at startup.
- *Chat history*: held by the **browser** and re-sent on each request. The server is stateless, which suits free hosts that restart or sleep.

---

## 3. Component and module breakdown

Proposed repository layout:

```
book-chatbot/
├── app/
│   ├── main.py            # FastAPI app, routes, static files, startup loading
│   ├── config.py          # env vars: provider URL, model, key, limits
│   ├── guard.py           # rate limiting, daily cap, input validation
│   ├── llm.py             # provider-agnostic chat client + retry/fallback
│   ├── prompts.py         # the two prompts (understand, explain)
│   ├── understand.py      # call #1: parse request → structured preferences
│   ├── retrieve.py        # embeddings + cosine search + filtering
│   ├── enrich.py          # Google Books lookup, caching, timeouts
│   ├── explain.py         # call #2: grounded explanations
│   └── schemas.py         # request/response models (pydantic)
├── scripts/
│   └── build_index.py     # clean CSV → embeddings → saved index files
├── data/                  # dataset CSV (only if its licence allows redistribution)
├── static/
│   ├── index.html         # chat page
│   ├── app.js             # chat logic, cards, optional saved list
│   └── style.css
├── tests/                 # a few pipeline and API tests
├── Dockerfile
├── requirements.txt
├── .env.example           # names of variables only, never real keys
└── README.md              # run + deploy steps (also the Hugging Face Space header)
```

| Module | Responsibility | Depends on |
|---|---|---|
| `guard` | Reject bad or excessive requests before any paid/limited call | config |
| `llm` | One function `chat(messages, json_mode)`; handles timeouts, retries, fallback provider | config |
| `understand` | Turn the conversation into structured preferences | llm, prompts |
| `retrieve` | Semantic ranking over the dataset | index, embedding model |
| `enrich` | Add links/availability/cover from Google Books | httpx, cache |
| `explain` | Write one or two sentences per book using only retrieved data | llm, prompts |

---

## 4. Backend architecture

### 4.1 Request pipeline (per chat turn)

1. **Guard.** Max message length (e.g. 500 chars), max history (last ~8 messages), per-IP rate limit, global daily cap.
2. **Understand (LLM #1).** Input: recent history. Output (strict JSON):
   `search_text` (a rich description of what the user wants), `genres[]`, `similar_to` (book title if given), `needs_clarification` (bool), `clarifying_question`.
   If the request is too vague (e.g. "recommend a book"), return the single clarifying question and stop.
3. **Retrieve.** Embed `search_text` (include `similar_to` and genres), cosine-rank all dataset vectors, take top ~20, apply a soft genre boost/filter, keep top 5 (default).
4. **Enrich.** For each of the 5, query Google Books by title + author, in parallel with a short timeout. Take: info link, cover, saleability/ebook status. Failure of one lookup does not fail the response; the card simply shows "availability unknown".
5. **Explain (LLM #2).** Input: the user's request + the 5 books (title, author, genres, trimmed description). Output: one short reason per book, in JSON. The prompt forbids mentioning any book not in the list.
6. **Respond.** Return text plus cards. If retrieval similarity is below a threshold, say no good match was found instead of forcing results (FR9).

### 4.2 Why this shape

- Two small LLM calls per turn keep token use low (free tiers are token-limited; one third-party source reports about 12,000 tokens per minute on Groq's free tier — **VERIFY**).
- No LLM function calling is required. Backend code decides when to search and enrich, which is more reliable with small free models. Function calling can be added later without changing the data flow.
- Follow-ups ("shorter", "more like #2") work because call #1 sees the recent history, and previously shown book titles are included in the history text.

### 4.3 API contract

`POST /api/chat`

```json
// request
{ "messages": [ {"role": "user", "content": "a light fantasy read"} ] }

// response
{
  "reply": "Here are a few light fantasy picks…",
  "clarifying_question": null,
  "cards": [
    {
      "title": "…", "author": "…", "genres": ["…"],
      "why": "…",
      "availability": "buy | ebook | preview | unknown",
      "link": "https://…", "cover": "https://… or null"
    }
  ]
}
```

`GET /health` → `{"status":"ok"}` (for the host's health checks).
Errors return `{ "error": "<friendly message>" }` with a suitable HTTP status (400 invalid, 429 limited, 502 upstream failure).

---

## 5. Frontend architecture

- **Single static page**, served by FastAPI. Plain HTML, CSS and JavaScript (no build step, no framework), which is quick to build and debug.
- **Chat view:** message bubbles, input box, "thinking…" indicator, mobile-friendly layout.
- **Cards:** title, author, genre tags, "why this fits you", availability badge, link button, cover if present. Matches the sheet's "recommendation cards with details; availability/status and external links".
- **State:** conversation array kept in JavaScript; the last N messages are sent each request.
- **Optional extras (only if time remains):** genre chips that prefill the request; "Save" button storing books in `localStorage`; filters.
- **Safety in the UI:** insert model text with `textContent` (never `innerHTML`) so model or dataset text cannot inject HTML or scripts; open links with `rel="noopener noreferrer"`.

---

## 6. Data design and data flow

**There is no database.** Rationale: no accounts and no stored user data; the book data is read-only.

### Dataset (Kaggle "Best Books (10k) Multi-Genre Data")

Reported columns include book, author, description, genres. No language, year or page count. Language, year and length filters therefore come from Google Books or are left as optional features.

### Build step (`scripts/build_index.py`)

1. Load CSV; drop rows with empty or junk descriptions; de-duplicate by title+author.
2. Build a text per book: `"{title} by {author}. Genres: {genres}. {description}"` (truncate long descriptions).
3. Embed with `all-MiniLM-L6-v2` (384 dimensions) and L2-normalise.
4. Save vectors (`.npy`, float16 acceptable) and metadata (JSON/Parquet).

### Runtime search

- Load vectors into a NumPy matrix at startup (about 10,000 × 384).
- Query = one embedding; scores = one matrix–vector product. At this size brute force is instant, so **FAISS/Chroma are not needed** (one less dependency).

### Where the index is built

Preferred: build during the Docker image build, so large binary files are not committed. Fallback: commit float16 vectors if small enough for the host's git limits (**VERIFY** file-size limits on the chosen host).

---

## 7. External integrations

| Service | Purpose | Notes |
|---|---|---|
| **Free hosted LLM (open-weights)** | Calls #1 and #2 | Default: Groq running `qwen/qwen3.8-27b` (verified active 19 Dec 2026; `llama-3.3-70b-versatile` unavailable). Fallback configured: `openai/gpt-oss-20b`. Safety check (OF4): `meta-llama/llama-prompt-guard-2-86m` (`app/moderation.py`, fail-open). |
| **Open Library API** | Free-borrow & public-domain check (OF1) | Parallel async lookup via `openlibrary.org/search.json` (`app/openlibrary.py`), 3s timeout, LRU cache, runs concurrently with Google Books. |
| **Google Books API** | Links, cover, saleability/ebook status | Use a free API key if needed to avoid shared-quota throttling (**VERIFY** limits). Cache results in memory. 3-second timeout. |
| **Sentence-embedding model** | Dataset (offline build) and query embeddings (runtime) | Offline index built with `sentence-transformers` (`all-MiniLM-L6-v2`); runtime queries run via lightweight **`onnxruntime` + `tokenizers`** using official `onnx/model.onnx` (no PyTorch/pandas at runtime, fits Render Free 512 MB RAM). |

**Provider-agnostic client.** Groq, Cerebras, OpenRouter and GitHub Models expose the same chat-completions request format. `llm.py` posts that JSON with `httpx` to a configurable base URL. "Compatible format" is only a wire format; the models are open-weights. Switching provider means changing environment variables.

**Fallback.** If the primary provider returns 429/5xx or times out, retry once, then try the secondary provider if configured, then return a friendly "busy, try again" message.

---

## 8. Authentication and security

There are no user accounts (decision D6), so there is no login or password handling. Security focuses on protecting quotas and the site.

| Risk | Mitigation |
|---|---|
| Key theft | Keys only in server environment variables / host secrets; never in the frontend or the repo; `.env` in `.gitignore`; rotate if ever exposed |
| Quota exhaustion by strangers | Per-IP rate limit (e.g. 10/min, 60/day) and a global daily cap (defaults to tune); behind a proxy, read the client IP from forwarded headers |
| Oversized or abusive input | Max message length, max history length, request body size limit |
| **Prompt injection** (user text or dataset descriptions telling the model to ignore rules) | System prompt states that book descriptions are data, not instructions; descriptions wrapped in clear delimiters; the model only outputs JSON that the backend validates; backend, not the model, decides which books are shown |
| Hallucinated books | Cards are built from dataset rows; explanation JSON is matched back to those rows; unknown titles are dropped |
| XSS | Render with `textContent`; never inject model output as HTML |
| Off-topic or unsafe requests | System prompt restricts the bot to book recommendations; optional simple blocklist or safety check (optional feature OF4) |
| CORS | Same-origin serving; no wildcard CORS |
| Privacy | No accounts, no stored conversations; avoid logging full message content |
| Dataset licence | Verify before publishing the data in a public repo (see section 12) |

---

## 9. Error handling

| Failure | Behaviour |
|---|---|
| LLM call fails or times out | Retry once → fallback provider → "I'm busy right now, please try again" |
| LLM returns invalid JSON | One repair retry; otherwise fall back to using the raw user text as `search_text` and skip explanations (show a generic line) |
| Google Books slow or failing | Cards still show with "availability unknown" and no link |
| No book above similarity threshold | Say so honestly and ask the user to rephrase; never fabricate |
| Rate limit hit | HTTP 429 with a clear message and retry hint |
| Host asleep/cold start | Frontend shows a loading state; a first request may be slow |
| Unexpected exception | Generic error to the user; details in server logs (without message content) |

---

## 10. Scalability and performance

This is a demo-scale system. It targets a handful of concurrent users, not growth.

- Stateless backend → easy to run more instances if ever needed.
- In-memory index (~10k vectors) → instant search; startup load only.
- Parallel Google Books calls with caching reduce latency.
- Main bottleneck: free LLM rate limits. Mitigations: small prompts, 5 books per turn, trimmed descriptions, fallback providers, daily cap.
- A free host's counters and cache reset on restart. That is acceptable for the demo.

---

## 11. Technology choices and justifications

| Choice | Why | Alternatives rejected |
|---|---|---|
| Python + **FastAPI** | User knows Python; async HTTP calls; automatic validation; simple to deploy | Flask (fine, but weaker async), Django (too heavy) |
| **Plain HTML/JS** frontend | No build tooling, fast to write, easy to explain | React/Next.js (extra setup for no gain in 3 days), Streamlit (limited card/UI control) |
| **Open-weights LLM via free hosted API** | Teacher requires open-source; zero cost; no GPU needed | Self-hosting a model (no free GPU/RAM), paid APIs (no budget) |
| **Groq as default provider** | Fast, free key without a card (**VERIFY**), many open models, easy fallback list | Others kept as fallbacks |
| **Backend-orchestrated pipeline** (no function calling) | More reliable with small models; fewer failure points | Agent-style tool calling |
| `all-MiniLM-L6-v2` embeddings | Small, CPU-friendly, widely used | Larger embedding models (slower, more memory) |
| **NumPy brute-force search** | 10k vectors; no extra dependency | FAISS/Chroma (unneeded complexity) |
| **No database** | No accounts, read-only data | SQLite/Postgres (adds risk for no benefit) |
| **Hugging Face Spaces (Docker)** as host | Reported free CPU tier with much more RAM than 512 MB hosts (**VERIFY**), supports FastAPI in Docker, public URL, matches the account the user will create | Render free (reported 512 MB RAM, ~0.1 CPU, sleeps after 15 min idle, ~1 min cold start; usable as fallback if the model fits) |
| Google Books API | Free, has links and saleability fields | Paid book APIs |

**Hosting caveats to confirm on Day 1–2:** Spaces may sleep after inactivity (wake the app before the demo); memory must fit the embedding model plus the index; secrets go in the Space's secret settings.

---

## 12. Dependencies and open items

1. **Dataset licence** (user to check on Kaggle). If it forbids public redistribution, do not commit the CSV to a public repo; consider "GoodReads Best Books" (reported CC0) instead.
2. **Free LLM key:** create a Groq key (and optionally a second provider as fallback).
3. **Hugging Face account** (needed for the Space).
4. **Google Books API key** (optional but recommended).
5. Confirm model availability and tool/JSON-mode behaviour of the chosen model.
6. Credit the dataset source on the site.

---

## 13. SDLC mapping and next steps

| SDLC phase | Status | Output |
|---|---|---|
| 1. Planning | ✔ | Scope, deadline, constraints (`PROJECT_CONTEXT.md`) |
| 2. Requirements analysis | ✔ | Functional/non-functional requirements |
| 3. System design | ✔ (this file, pending approval) | Architecture, modules, API contract |
| 4. Development | Next | Day 1–2 build prompts |
| 5. Testing | Planned | Manual scenarios + a few automated tests: vague request, specific request, follow-up, no-match, API failure, rate-limit, prompt-injection attempt |
| 6. Deployment | Planned | Docker image on the free host, secrets configured, public link, wake-up check before demo |
| 7. Maintenance | Light | Watch quotas and provider changes; swap provider through config |

**Build order (matches the Wed–Sat plan):**
- **Day 1 (Wed):** repo skeleton, accounts and keys, dataset cleaning, `build_index.py`, retrieval working from a script.
- **Day 2 (Thu):** LLM client, understand + explain prompts, Google Books enrichment, `/api/chat`, chat UI with cards.
- **Day 3 (Fri):** deploy early, rate limiting and caps, tests, bug fixes, optional extras only if stable.
- **Sat:** demo. No new features.
