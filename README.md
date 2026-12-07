# AI Tutor

> Project #58 - [Manzi's 100 GitHub Projects Roadmap](https://github.com/Manzi-ol)

Paste your notes, ask a question, and get an answer built only from those notes.
Retrieval uses a hand-written TF-IDF index and cosine similarity, so it runs
offline with no model download and no API key.

When `OPENAI_API_KEY` is set, the retrieved passages can be passed to an
OpenAI-compatible model for a smoother answer. The offline extractive answer is
always available and is what the tests use.

## Features

- Paragraph and sentence splitting
- TF-IDF index with stopword removal and cosine similarity
- Extractive answer assembled from the best matching sentences
- Sources with match scores so you can check the answer
- Clear "not in your notes" response instead of guessing
- Optional LLM rewrite grounded in the retrieved passages
- JSON API plus a web UI

## Install and run

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate      # macOS / Linux
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000.

## API

`POST /api/ask`

```json
{
  "notes": "Photosynthesis converts light energy into chemical energy. Plants need sunlight, water and carbon dioxide.",
  "question": "What do plants need for photosynthesis?"
}
```

Response:

```json
{
  "answer": "Based on your notes: Plants need sunlight, water and carbon dioxide.",
  "sources": [{"text": "...", "score": 0.62}],
  "confidence": 62,
  "method": "tf-idf"
}
```

Add `"use_ai": true` to request an LLM rewrite when a key is configured. If the
model call fails, the offline answer is returned unchanged.

## Test

```bash
python -m unittest -v
```

## Layout

| File | Purpose |
|------|---------|
| `tutor.py` | Index, retrieval, extractive answer, optional LLM |
| `app.py` | Flask routes |
| `templates/index.html` | Notes and question UI |
| `test_tutor.py` | Tests |

---

Built by [Manzi](https://github.com/Manzi-ol) - Phase 3: AI-Powered.

## Deploy

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Manzi-ol/ai-tutor)

The repo ships a `render.yaml` blueprint, a `Procfile`, and a `Dockerfile`, so it can run on any container host:

```bash
docker build -t ai-tutor .
docker run -p 8000:8000 -e PORT=8000 ai-tutor
```
