# PokeAI

PokeAI is a Flask workspace with Snorlax for document-grounded RAG, Mew for general voice-first chat, and selectable visual themes. It supports Gemini and Groq API keys. Mew never queries the knowledge base; full general chat requires one of those model API keys.

## Run locally

Requirements: Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python app.py
```

Open `http://127.0.0.1:5055`. Add `GEMINI_API_KEY` or `GROQ_API_KEY` to `.env` to enable a hosted model. `LLM_PROVIDER=auto` prefers Gemini; set it to `groq` or `gemini` to select a provider explicitly. Never commit `.env` or API keys.

## Deploy and keep it updated

The root `render.yaml` defines a Render web service. To create it, open Render, choose **New > Blueprint**, connect `nishgitt/PokeAI`, and deploy the Blueprint from the `main` branch. Render builds with `requirements.txt`, runs Gunicorn, and checks `/api/status` for health. `autoDeployTrigger: commit` redeploys the linked service after each commit pushed to the linked branch.

Configure `GEMINI_API_KEY` or `GROQ_API_KEY` as a secret environment variable in the Render service settings. The app can start without either key in offline mode; Snorlax can still answer from documents, while Mew displays a setup message for general chat.

By default, uploaded documents and collection metadata are stored alongside the app. Set `POKEAI_DATA_DIR` to a persistent mounted directory in the host settings to keep them across redeploys. For example, mount a persistent disk at `/var/data` and set `POKEAI_DATA_DIR=/var/data`. The app creates its `sample_docs` directory there automatically. Persistent disks may require a paid hosting plan; the Blueprint leaves one out so the initial service stays on the free plan.

## Data and privacy

Uploaded documents are excluded from Git by `.gitignore`. Saved chat history is stored in each browser's local storage. The app does not include user accounts or cross-device chat sync.

Uploads are limited to 10 MB and support `.txt`, `.md`, and text-based `.pdf` files. Scanned PDFs need OCR. The in-memory index is rebuilt when the service starts.
