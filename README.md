# ARYAN GPT — RAG Chatbot

A Streamlit chatbot that responds to questions from uploaded documents and public web pages, or acts as a general AI assistant with Groq. Supports PDF (text-based), DOCX, TXT, CSV, and XLSX. Documents are embedded with MiniLM and searched using a FAISS index held in the visitor's session.

## Run locally

Use Python 3.12.

```bash
python -m venv .venv
# Activate the virtual environment (Windows: .venv\\Scripts\\activate)
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run main.py
```

Create a local `.env` containing `GROQ_API_KEY=your_key_here`. Never commit your API key.

## Deploy to Streamlit Community Cloud

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
2. Create an app from this GitHub repository, branch `main`, entrypoint `main.py`. Select Python 3.12 in Advanced settings.
3. Add this secret in Advanced settings or the app's Secrets settings:
   ```toml
   GROQ_API_KEY = "your_key_here"
   ```
4. Deploy the app. Without a configured key the interface loads, but chat is disabled.

Vercel automatic deployments are disabled for this repository because Vercel's Python function entrypoint is not a Streamlit server. Other repositories are unaffected. The previous failed deployment remains in the commit history.

## Testing

```bash
python -m unittest discover -s tests -v
```

Tests use a mock chat model and deterministic fake embeddings, so no Groq key or model download is needed. The first real document submission loads the MiniLM embedding model. Files are processed in memory, with a 20 MB per-file upload limit and bounded document text. The URL loader accepts public HTTP(S) text and HTML pages only, not private network addresses. For public hosting, be aware that visitors' chat requests can consume your Groq API quota. Do not upload sensitive documents to a public demo.
