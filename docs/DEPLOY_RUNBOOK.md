# Deploy Runbook — Folio (Book Recommendation Chatbot)

"Key and lock" deployment checklist for **GitHub → Render Free (\$0/mo)**.  
The app code, `render.yaml`, `requirements-render.txt`, `scripts/download_model.py`, and prebuilt 9,800-book index (`data/vectors.npy` + `data/books.json`) are already verified and committed locally on branch `main`.

> **Security reminder:** Never commit `.env`, `D:\API Keys.txt`, or `data/goodreads_data.csv`.  
> Check the Kaggle licence for *Best Books (10k) Multi-Genre Data* (`ishikajohari`) before making the GitHub repository **Public**. If unsure, create a **Private** GitHub repository (Render Free connects to private GitHub repos cleanly).

---

## Step 1 — Push Local Repo to GitHub (2 minutes)

1. Go to **https://github.com/new**.
2. Repository name: `folio-book-chatbot` (or your preferred name).
3. Choose **Private** (recommended until Kaggle licence is double-checked) or **Public**.
4. Leave **"Add a README"**, **".gitignore"**, and **"license"** **unchecked** (you already have them).
5. Click **Create repository**.
6. Copy the repository HTTPS URL (e.g. `https://github.com/Syed-FurqanAhmed/folio-book-chatbot.git`).
7. Run these 3 commands in PowerShell:

```powershell
Set-Location "d:\Codes\book-chatbot"
git remote add origin https://github.com/Syed-FurqanAhmed/folio-book-chatbot.git
git push -u origin main
```

*(Note: `data/vectors.npy` is ~7.5 MB and `data/books.json` is ~10.2 MB — both are well under GitHub's 100 MB per-file limit, so no Git LFS is needed.)*

---

## Step 2 — Deploy on Render Free (3 minutes)

1. Go to **https://dashboard.render.com** and sign in with **GitHub**.
2. Click **New + → Blueprint**.
3. Select your `folio-book-chatbot` repository and click **Connect**.
4. Render reads [render.yaml](../render.yaml) automatically:
   - **Service name:** `folio-book-chatbot`
   - **Runtime:** Python `3.11.11`
   - **Plan:** **Free** (\$0/mo, 512 MB RAM)
   - **Build command:** `pip install -r requirements-render.txt && python scripts/download_model.py`
   - **Start command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Health check:** `/health`
5. Render will prompt for the two secret environment variables (`sync: false`):
   - `LLM_API_KEY` → paste your **Groq** key (from `D:\API Keys.txt`)
   - `GOOGLE_BOOKS_API_KEY` → paste your **Google Books** key (from `D:\API Keys.txt`)
6. Click **Apply**. First build takes ~2–4 minutes (installs slim ONNX dependencies and downloads `model.onnx` + `tokenizer.json`).

---

## Step 3 — Verify Live URL (1 minute)

Once Render shows **Live**, open your `https://folio-book-chatbot.onrender.com` URL (exact URL shown at the top of the Render dashboard):

1. Check `https://<your-app>.onrender.com/health` → expects `{"status":"ok"}`.
2. Check `https://<your-app>.onrender.com/api/genres` → expects 12 real dataset genres.
3. Open `https://<your-app>.onrender.com/` and test:
   - Starter prompt (*"Cozy fantasy for a long flight"*) → returns 5 real books with covers/links and *"Why this fits"* explanations.
   - Follow-up (*"More like #1, shorter"*) → returns refined picks excluding `#1`.
   - Vague request (*"recommend a book"*) → asks 1 clarifying question.
   - **Filters** drawer → Year / Language / Length / Available-only toggles cleanly.

---

## Demo & Maintenance Notes

- **Cold starts:** Render Free sleeps after **15 minutes** of inactivity (~30–60s to wake up). Open your live URL **1–2 minutes before** presenting/demoing.
- **Memory budget:** Measured locally at **~241 MB RSS (~281 MB peak)** — comfortably under Render Free's 512 MB limit.
- **Rate limits & quota protection:** Built-in caps default to `10/min` per IP, `60/day` per IP, and `500/day` globally. Adjust in Render **Environment** tab if needed.
- **Groq model swap:** Default is `qwen/qwen3.8-27b` with fallback `openai/gpt-oss-20b`. If Groq changes models later, update `LLM_MODEL` / `LLM_FALLBACK_MODEL` in Render **Environment** — no code change needed.
- **Key hygiene:** After pasting your keys into Render, consider deleting or moving `D:\API Keys.txt` somewhere private, and rotate keys if ever exposed.

---

## Troubleshooting

| Symptom | Check |
|---|---|
| `Build failed` on `download_model.py` | Check Render build logs for transient Hugging Face download error → click **Manual Deploy → Clear build cache & deploy**. |
| `502 Bad Gateway` on `/api/chat` | Verify `LLM_API_KEY` is set correctly in Render **Environment** (no leading/trailing spaces) and `LLM_MODEL` is active on Groq. |
| `503` catalog index not loaded | Confirm `data/vectors.npy` and `data/books.json` appear in your GitHub repo under `data/`. |
| Out of memory on Render | Confirm Start Command uses single Uvicorn worker (no `--workers 2`). Check `EMBEDDING_ONNX_FILE=onnx/model.onnx`. |
