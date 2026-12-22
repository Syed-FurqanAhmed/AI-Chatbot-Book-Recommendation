# PROJECT_CONTEXT.md — Book Recommendation Chatbot

> Single source of truth for the project. Written at the end of SDLC Phases 1–2 (Planning, Requirements). Paste this file into any new chat or coding tool to continue without losing context. Keep it updated as decisions change.

**Last updated:** Wed 9 Dec 2026
**Status:** Requirements frozen. `ARCHITECTURE.md` written and approved (9 Dec). Antigravity build prompts are next. No code written yet.

---

## 1. Project overview

| Item | Value |
|---|---|
| Title | Book Recommendation Chatbot |
| Course | AI project, Dept. of ISE, The Oxford College of Engineering |
| Sheet entry | Sl. No. 105 in "112 Chatbot Projects" sheet |
| Type | Individual project |
| Deadline | **Saturday 12 Dec 2026** (demo/submission) |
| Graded on | **Working app only** (no report, SDLC documents or presentation required) |
| Delivery | Hosted public link (live URL) |

### Teacher-given specification (from the Excel row)

- **Problem statement:** Users need a convenient way to get reliable, timely information and help with discovery, recommendations, schedules and booking information. Manual searching across sources is slow and confusing. The chatbot gives a conversational interface and retrieves relevant information before responding.
- **Searching strategy:** Extract preferences → filter structured listings by location/date/category → rank semantically → check live availability through a trusted API where applicable.
- **Expected UI:** Chat screen; location/date/preferences fields; category chips; recommendation cards with details; availability/status and external booking links.
- **Suggested OpenAI-listed tools:** Responses API, File Search, function calling, Moderation, optional web search / Code Interpreter / vision / audio.
- **Phases listed in the sheet:** (1) UI, (2) preference extraction, (3) knowledge retrieval, (4) live listings/availability via approved API, (5) recommendation explanation.

### Adaptation to books

The sheet text is generic (it fits events/travel better than books). Agreed adaptation:

- "Location" → book **language / region of availability**
- "Date" → **publication year range**
- "Category" → **genre**
- "Schedules / booking" → **availability status and external buy/borrow links** (no real booking)

The core aim is **book recommendation**. Availability/links are a secondary layer.

---

## 2. Goals and objectives

1. Deliver a working, publicly accessible conversational chatbot that recommends real books matching a user's free-text request.
2. Follow the teacher's pipeline: preference extraction → semantic ranking → availability/links → explanation.
3. Never invent books: every recommendation comes from real data.
4. Cost: **zero spend** (free tiers and open-source models only).
5. Finish a stable core by Saturday; extras only if time remains.

---

## 3. Key decisions and justifications

| # | Decision | Justification |
|---|---|---|
| D1 | **Open-source AI model is the chatbot's brain** (via a free hosted API). The teacher confirmed (user-reported) that "OpenAI" in the assignment means open-source models only. | Meets the teacher's requirement and the zero-cost constraint. The user had no paid OpenAI access. |
| D2 | OpenAI-specific tools (Responses API, File Search, Moderation) are **replaced by open-source equivalents** (see section 6). | Those tools are OpenAI products and do not exist for open-source models. |
| D3 | **Candidates come from the Kaggle dataset** via semantic search; **Google Books enriches** each result (links, availability, cover). | Simplest and fastest for a 3-day timeline; still satisfies "rank semantically". Replaces the earlier idea of live search then re-rank. |
| D4 | Dataset: Kaggle **"Best Books (10k) Multi-Genre Data"** (by ishikajohari). Reported as ~10,000 rows, ~7 MB; columns include book, author, description, genres. | Small enough for free hosting; has descriptions and genres for embeddings. **Licence not yet verified (see section 9).** |
| D5 | **Fully conversational** chat: remembers the session, accepts follow-ups ("shorter", "more like the second one"), asks at most one clarifying question when the request is vague. | User choice. |
| D6 | **No accounts.** Anonymous chat; optional saved-books list stored in the browser (optional feature). | Removes database, login and password handling; reduces security work. |
| D7 | **Python backend + simple web frontend.** | User is most comfortable with Python; no stack restrictions. |
| D8 | **Public link** requires server-side API keys, rate limiting and a request cap. | Prevents strangers from exhausting free quotas. |
| D9 | **Trimmed scope** for a 3-day deadline (section 5). | Reliable core beats a half-finished full plan. |
| D10 | Build prompts will be written for **Antigravity** using the **Hydrogen** model. | User's chosen build tool. |
| D11 | **Backend-orchestrated pipeline**: code controls the steps; the LLM is called twice per turn (understand request, explain picks). No LLM function calling. | More reliable with small free models; fewer failure points. |
| D12 | **Stateless backend**: the browser keeps the chat and re-sends recent history; no database. | Fits free hosts that restart or sleep; no stored user data. |
| D13 | **Hugging Face Spaces (Docker)** as primary host, Groq as default LLM provider. | Reported free tier with far more RAM than 512 MB hosts; free key without a card (both VERIFY). |

---

## 4. Requirements

### 4.1 Functional requirements — MUST HAVE

- **FR1** Chat interface (web, mobile-friendly) with message history for the current session.
- **FR2** Accept a free-text request (e.g. "a light read for a flight", "something like Atomic Habits but fiction").
- **FR3** Extract preferences from the message and conversation (genre, mood, similar books, etc.) using the open-source LLM.
- **FR4** Semantic search over the Kaggle dataset (embeddings + local vector index) to find and rank candidate books.
- **FR5** Enrich each candidate with Google Books data (link, availability/saleability, cover if available).
- **FR6** Show recommendation **cards**: title, author, short "why this fits you" explanation, availability status, external link(s).
- **FR7** Follow-up handling within a session (refine, compare, "more like #2").
- **FR8** Ask **one** clarifying question only when the request is too vague.
- **FR9** If nothing fits, say so. **Never invent a book** that is not in the data.
- **FR10** Public deployment with rate limiting and a daily request cap; API keys only on the server.

### 4.2 Functional requirements — OPTIONAL (status updated 22 Dec 2026)

- **OF1** Open Library / Internet Archive free-borrow check — **Implemented (`app/openlibrary.py`)**
- **OF2** Genre chips and filters: language, publication year range, length, free-to-borrow only — **Implemented (`app/main.py`, `static/`)**
- **OF3** Saved-books list in the browser (`localStorage`) — **Implemented (`static/app.js` drawer)**
- **OF4** Moderation / safety check on user input (`meta-llama/llama-prompt-guard-2-86m`) — **Implemented (`app/moderation.py`)**
- **OF5** Specific local library or store availability (details never defined; lowest priority) — *Not implemented*

### 4.3 Non-functional requirements

- **Cost:** zero. Free tiers and open-source models only. No paid keys.
- **Security:** keys never reach the browser; keys not committed to the repo; input length limits; basic rate limiting; no personal data stored.
- **Privacy:** anonymous use, no accounts. Session memory is temporary.
- **Reliability:** graceful messages when the model API, Google Books, or a rate limit fails.
- **Performance:** responses should feel interactive (target to confirm during testing).
- **Maintainability:** small codebase, one config place for model/provider settings, clear README.
- **Attribution:** credit the dataset source on the site.

---

## 5. Scope and timeline

Today is Wed 9 Dec; deadline is Sat 12 Dec.

| Window | Focus |
|---|---|
| Wed 9 Dec (Day 1) | Planning and requirements done (this file). Write `ARCHITECTURE.md`. Set up accounts and data. Start the backend skeleton. |
| Thu 10 Dec (Day 2) | Core pipeline: dataset cleaning, embeddings, semantic search, LLM chat, Google Books enrichment, UI cards. |
| Fri 11 Dec (Day 3) | Deploy the public link early, test, fix bugs, add optional extras only if the core is stable. |
| Sat 12 Dec | Demo/submission. Do not start new features. |

SDLC phases still apply: Planning ✔, Requirements ✔, **System Design** (next: `ARCHITECTURE.md`), Development, Testing, Deployment, Maintenance (light: keep keys/quotas healthy, fix issues after demo).

---

## 6. Technology stack and AI capabilities

**Status: finalised in `ARCHITECTURE.md` (approved 9 Dec).** Items marked VERIFY must be checked at build time.

| Layer | Choice |
|---|---|
| Language | Python |
| Backend | FastAPI |
| Frontend | Simple HTML/CSS/JavaScript chat page (no heavy framework) |
| Chat model | Open-weights LLM through a free hosted API. Default: **Groq** with `qwen/qwen3.8-27b` (verified active 19 Dec 2026; `llama-3.3-70b-versatile` was no longer listed). Same-provider fallback: `openai/gpt-oss-20b`. Additional configurable fallbacks: Cerebras, OpenRouter free models, GitHub Models, Gemini free tier |
| Embeddings | Open-source sentence-embedding model (example: `all-MiniLM-L6-v2`) |
| Vector search | In-memory NumPy cosine search over precomputed vectors (no FAISS/Chroma; 10k books is small) |
| Book data | Kaggle dataset (candidates) + Google Books API (enrichment) |
| Hosting | **Render Free Web Service** (512 MB RAM, \$0/mo, single Uvicorn worker, `render.yaml`) — updated 19 Dec 2026 after confirming Hugging Face Docker Spaces now require PRO (\$9/mo) for free accounts. Query embeddings run via lightweight **ONNX Runtime** (`onnxruntime` + `tokenizers`, no PyTorch/pandas at runtime). |
| Build tool | Antigravity with the Hydrogen model |

### Mapping from the sheet's OpenAI tools to open-source equivalents

| Sheet tool | This project |
|---|---|
| Responses API | Open-weights chat model via free hosted API |
| Function calling | Not used: backend code orchestrates the pipeline (more reliable with small free models) |
| File Search | Embeddings + in-memory index over the Kaggle dataset |
| Moderation | Optional: open-source safety check or simple rule filters |
| Web search / Code Interpreter / vision / audio | Not used |

---

## 7. Application workflow

1. User opens the public page and types a request.
2. Backend checks limits (rate limit, length) and passes the message plus session history to the LLM.
3. LLM extracts preferences (and asks one clarifying question if the request is too vague).
4. Backend embeds the preferences and searches the vector index for the closest books in the dataset.
5. Backend enriches top candidates through Google Books (link, availability, cover).
6. LLM writes a short "why this fits" explanation for each pick, using only the retrieved data.
7. Frontend renders recommendation cards. The user can refine and the loop repeats.

---

## 8. Constraints and assumptions

**Constraints**
- Deadline Sat 12 Dec 2026; individual work.
- Zero budget; free tiers only (rate and quota limits apply).
- Free hosting has small memory limits, so the dataset and index must stay small.
- The public link exposes the app to abuse; protections are required.

**Assumptions**
- Teacher's confirmation that "OpenAI" means open-source models only is as reported by the user.
- A free hosted open-source model with acceptable quality and enough free quota exists and can be used from a public deployment (to verify).
- Google Books API is usable without cost at demo volume (to verify limits).
- The chosen Kaggle dataset can be used publicly with credit (to verify).

**Dependencies**
- Accounts: GitHub ✔, Kaggle ✔, Hugging Face ✘ (to create; useful for model access/hosting).
- Kaggle dataset download, Google Books API, a free LLM API key, a free host.

---

## 9. Open items (not blockers for design, must be closed before deploy)

1. **Verify the dataset licence** on its Kaggle page. If it does not allow public use, switch to "GoodReads Best Books" (reported as CC0).
2. **Create a free Groq key** (and optionally a second provider as fallback) and confirm the model and limits.
3. **Create a Hugging Face account** and confirm the Space's RAM, sleep and file-size limits.
4. Decide which optional features to attempt on Day 3.
5. The "local library/store availability" idea was mentioned once but never defined; treated as optional and lowest priority.

---

## 10. Project rules agreed with the user

- Follow all seven SDLC phases in order; do not skip phases.
- Clarify doubts one question at a time until ~99% confident; ask, do not assume.
- No code files until this file and `ARCHITECTURE.md` are finalised and approved.
- Prioritise correctness, feasibility, security and maintainability over speed.
- Keep this file and `ARCHITECTURE.md` consistent; update both as decisions change.
- Distinguish essential from optional features; avoid unnecessary complexity.
- After the documents: write ready-to-paste build prompts for Antigravity (Hydrogen), split by day.

---

## 11. Current status and pending work

- ✔ Phase 1 — Project understanding
- ✔ Phase 2 — Clarification (24 questions resolved)
- ✔ Phase 3 — This file
- ✔ Phase 4 — `ARCHITECTURE.md` (approved 9 Dec)
- ☐ Build prompts for Antigravity (Day 1 / Day 2 / Day 3) — in progress
- ☐ Development, testing, deployment, maintenance

**To continue in a new chat:** paste this file and `ARCHITECTURE.md`, then ask for the next build prompt.
