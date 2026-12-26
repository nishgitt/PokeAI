import json
import os
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from agent import AgenticRAG
from llm import LLMClient
from retriever import HybridRetriever

load_dotenv()

BASE_DIR = Path(__file__).parent
DEFAULT_DATA_DIR = "/tmp/pokeai" if os.getenv("VERCEL") else str(BASE_DIR)
DATA_DIR = Path(os.getenv("POKEAI_DATA_DIR", DEFAULT_DATA_DIR))
DOCS_DIR = DATA_DIR / "sample_docs"
LIBRARY_PATH = DATA_DIR / "library.json"
DEFAULT_COLLECTION = "General"
ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf"}
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_library():
    try:
        data = json.loads(LIBRARY_PATH.read_text(encoding="utf-8"))
        collections = data.get("collections", [])
        documents = data.get("documents", {})
        if not isinstance(collections, list) or not isinstance(documents, dict):
            raise ValueError("Invalid library metadata")
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        collections, documents = [], {}
    clean = []
    for item in collections:
        if isinstance(item, str) and item.strip() and item.strip() not in clean:
            clean.append(item.strip())
    if DEFAULT_COLLECTION not in clean:
        clean.insert(0, DEFAULT_COLLECTION)
    return {"collections": clean, "documents": documents}


library = load_library()


def save_library():
    temporary = LIBRARY_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(library, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(LIBRARY_PATH)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB max upload

llm = LLMClient()
retriever = HybridRetriever(llm_client=llm)
retriever.index_directory(DOCS_DIR)
rag = AgenticRAG(retriever=retriever, llm=llm, max_retries=2)


def list_library_sources():
    result = []
    for source in retriever.list_sources():
        name = source["source"]
        path = DOCS_DIR / name
        metadata = library["documents"].get(name, {})
        collection = metadata.get("collection", DEFAULT_COLLECTION)
        if collection not in library["collections"]:
            collection = DEFAULT_COLLECTION
        try:
            modified_at = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
        except OSError:
            modified_at = None
        result.append({**source, "collection": collection, "modified_at": modified_at})
    return result


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/status")
def status():
    return jsonify({
        "llm_provider": llm.provider,
        "llm_sources": {
            "gemini": {"configured": bool(llm.gemini_key), "model": llm.gemini_model, "embed_model": llm.gemini_embed_model},
            "groq": {"configured": bool(llm.groq_key), "model": llm.groq_model},
            "openai": {"configured": bool(llm.openai_key), "model": llm.openai_model},
            "ollama": {"configured": llm.ollama_enabled, "model": llm.ollama_model, "base_url": llm.ollama_url},
        },
        "vector_backend": retriever.vector_backend,
        "chunk_size": retriever.chunk_size,
        "chunk_overlap": retriever.chunk_overlap,
        "embedding_mode": retriever.embedding_mode,
        "total_chunks": len(retriever.chunks),
        "sources": list_library_sources(),
        "collections": library["collections"],
    })


@app.route("/api/collections", methods=["POST"])
def create_collection():
    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()
    if not name:
        return jsonify({"error": "Enter a collection name."}), 400
    if len(name) > 40:
        return jsonify({"error": "Collection names must be 40 characters or fewer."}), 400
    existing = next((item for item in library["collections"] if item.casefold() == name.casefold()), None)
    if existing:
        return jsonify({"error": "That collection already exists."}), 409
    library["collections"].append(name)
    save_library()
    return jsonify({"collections": library["collections"], "created": name})


@app.route("/api/documents/<filename>/collection", methods=["PATCH"])
def move_document(filename: str):
    safe_name = secure_filename(filename)
    target = DOCS_DIR / safe_name
    if safe_name != filename or not target.exists() or not target.is_file():
        return jsonify({"error": "Document not found."}), 404
    data = request.get_json(silent=True) or {}
    collection = str(data.get("collection", "")).strip()
    match = next((item for item in library["collections"] if item.casefold() == collection.casefold()), None)
    if not match:
        return jsonify({"error": "Choose an existing collection."}), 400
    metadata = library["documents"].setdefault(safe_name, {})
    metadata["collection"] = match
    metadata["updated_at"] = now_iso()
    save_library()
    return jsonify({"sources": list_library_sources(), "message": f"Moved {safe_name} to {match}."})


@app.route("/api/mew", methods=["POST"])
def mew_chat():
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()[:4000]
    if not message:
        return jsonify({"error": "Say or type a message for Mew."}), 400

    settings = data.get("settings") if isinstance(data.get("settings"), dict) else {}
    provider_override = settings.get("provider") or None
    model_override = settings.get("model") or None
    ollama_url = settings.get("ollama_url") or None
    custom_system = str(settings.get("system") or "").strip()
    temperature = float(settings.get("temperature", 0.55))
    temperature = max(0.0, min(temperature, 1.5))

    can_run = llm.is_live or (provider_override not in (None, "", "auto", "offline") and llm.is_provider_ready(provider_override))
    if can_run:
        history = data.get("history", [])
        lines = []
        if isinstance(history, list):
            for item in history[-12:]:
                if not isinstance(item, dict):
                    continue
                role = "You" if item.get("role") == "user" else "Mew" if item.get("role") == "assistant" else None
                content = str(item.get("content", "")).strip()[:2000]
                if role and content:
                    lines.append(f"{role}: {content}")
        context = "\n".join(lines)
        prompt = (f"Conversation so far:\n{context}\n\n" if context else "") + f"You: {message}\nMew:"
        system_prompt = custom_system or "You are Mew, a warm, concise voice-first assistant. Speak naturally, keep most replies to a few clear sentences, and ask a brief follow-up when useful. Do not claim to have read documents unless the user says so."
        try:
            answer = llm.ask(
                prompt,
                system=system_prompt,
                temperature=temperature,
                provider_override=provider_override,
                model_override=model_override,
                ollama_url=ollama_url,
            )
        except Exception as exc:
            err_type = type(exc).__name__
            err_msg = str(exc)
            print(f"[ERROR] /api/mew provider={provider_override or llm.provider} {err_type}: {err_msg}", flush=True)
            return jsonify({
                "error": f"Mew could not reach the chat model ({provider_override or llm.provider}): {err_type}: {err_msg}",
                "provider": provider_override or llm.provider,
                "error_type": err_type,
                "detail": err_msg,
            }), 502
        return jsonify({"assistant": "Mew", "answer": answer, "mode": provider_override or llm.provider, "citations": [], "trace": []})

    lowered = message.lower().strip(" .!?\t\n")
    if lowered in {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}:
        answer = "Hi, I’m Mew, your general chatbot and voice assistant. Add a Gemini or Groq API key to enable full conversations."
        return jsonify({"assistant": "Mew", "answer": answer, "mode": "offline", "citations": [], "trace": []})
    if any(phrase in lowered for phrase in ("who are you", "what can you do", "introduce yourself")):
        answer = "I’m Mew, a general chatbot with voice input and spoken replies. I don’t search your knowledge base. Add a Gemini or Groq API key to enable full chat."
        return jsonify({"assistant": "Mew", "answer": answer, "mode": "offline", "citations": [], "trace": []})

    return jsonify({
        "error": "Mew needs a Gemini or Groq API key for general chat. Add one in the server settings; Mew does not use the knowledge base.",
    }), 503


@app.route("/api/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    top_k = int(data.get("top_k", 4))
    top_k = max(1, min(top_k, 8))
    runtime_config = data.get("settings") if isinstance(data.get("settings"), dict) else None

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    try:
        result = rag.ask(question, top_k=top_k, runtime_config=runtime_config)
        return jsonify(result)
    except Exception as exc:
        err_type = type(exc).__name__
        err_msg = str(exc)
        print(f"[ERROR] /api/ask {err_type}: {err_msg}", flush=True)
        return jsonify({"error": f"{err_type}: {err_msg}"}), 502


@app.route("/api/reindex", methods=["POST"])
def reindex():
    data = request.get_json(silent=True) or {}
    chunk_size = data.get("chunk_size", retriever.chunk_size)
    overlap = data.get("chunk_overlap", retriever.chunk_overlap)
    embedding_mode = data.get("embedding_mode", retriever.embedding_mode)
    total_chunks = retriever.index_directory(
        DOCS_DIR,
        chunk_size=chunk_size,
        overlap=overlap,
        embedding_mode=embedding_mode,
    )
    return jsonify({
        "message": f"Re-indexed {total_chunks} chunks (size={retriever.chunk_size}, overlap={retriever.chunk_overlap}, vectors={retriever.vector_backend}).",
        "total_chunks": total_chunks,
        "vector_backend": retriever.vector_backend,
        "chunk_size": retriever.chunk_size,
        "chunk_overlap": retriever.chunk_overlap,
        "embedding_mode": retriever.embedding_mode,
        "sources": list_library_sources(),
    })


@app.route("/api/documents/clear", methods=["DELETE"])
def clear_documents():
    removed = 0
    if DOCS_DIR.exists():
        for path in list(DOCS_DIR.iterdir()):
            if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS:
                path.unlink(missing_ok=True)
                removed += 1
    library["documents"] = {}
    save_library()
    total_chunks = retriever.index_directory(DOCS_DIR)
    return jsonify({
        "message": f"Deleted {removed} document(s).",
        "removed": removed,
        "total_chunks": total_chunks,
        "sources": list_library_sources(),
    })


@app.route("/api/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file attached."}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400

    safe_name = secure_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if not safe_name or ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Only .txt, .md, and .pdf files are supported."}), 400

    collection = str(request.form.get("collection", DEFAULT_COLLECTION)).strip()
    match = next((item for item in library["collections"] if item.casefold() == collection.casefold()), None)
    if not match:
        return jsonify({"error": "Choose an existing collection before uploading."}), 400

    save_path = DOCS_DIR / safe_name
    previous_contents = save_path.read_bytes() if save_path.exists() else None
    file.save(str(save_path))
    try:
        total_chunks = retriever.index_directory(DOCS_DIR)
        if safe_name not in {item["source"] for item in retriever.list_sources()}:
            raise ValueError("No readable text was found.")
    except Exception:
        if previous_contents is None:
            save_path.unlink(missing_ok=True)
        else:
            save_path.write_bytes(previous_contents)
        retriever.index_directory(DOCS_DIR)
        return jsonify({"error": f"Could not index {safe_name}. Check that it contains readable text and is not password-protected."}), 422
    metadata = library["documents"].setdefault(safe_name, {})
    metadata.update({"collection": match, "uploaded_at": now_iso()})
    save_library()
    return jsonify({
        "message": f"Uploaded and indexed {safe_name} in {match}.",
        "total_chunks": total_chunks,
        "sources": list_library_sources(),
    })


@app.route("/api/delete/<filename>", methods=["DELETE"])
def delete_doc(filename: str):
    safe_name = secure_filename(filename)
    target = DOCS_DIR / safe_name
    if not target.exists() or not target.is_file():
        return jsonify({"error": "File not found."}), 404

    target.unlink()
    library["documents"].pop(safe_name, None)
    save_library()
    total_chunks = retriever.index_directory(DOCS_DIR)
    return jsonify({
        "message": f"Removed {safe_name}.",
        "total_chunks": total_chunks,
        "sources": list_library_sources(),
    })


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5055))
    print(f"\nAgentic RAG AI running at http://127.0.0.1:{port}")
    print(f"LLM mode: {llm.provider} | Vector backend: {retriever.vector_backend}")
    print(f"Indexed chunks: {len(retriever.chunks)} from {len(retriever.list_sources())} file(s)\n")
    app.run(host="127.0.0.1", port=port, debug=True, use_reloader=False)
