from dataclasses import dataclass
import math
from pathlib import Path
import re
import numpy as np
from pypdf import PdfReader

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "what",
    "when", "where", "which", "who", "why", "with", "can", "do", "does", "my",
    "our", "their", "your", "about", "after", "before", "into", "over", "under",
}


@dataclass
class Chunk:
    id: str
    source: str
    text: str


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with common stopwords removed."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


def load_document_text(path: Path) -> str:
    """Read text from .txt, .md, or .pdf files."""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def split_into_chunks(source: str, text: str, chunk_size: int = 120, overlap: int = 25) -> list[Chunk]:
    """Split text by paragraphs first, then pack into overlapping word chunks."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[Chunk] = []
    buffer_words: list[str] = []
    index = 1

    for para in paragraphs:
        words = para.split()
        if not buffer_words:
            buffer_words = words
        elif len(buffer_words) + len(words) <= chunk_size:
            buffer_words.extend(words)
        else:
            chunks.append(Chunk(id=f"{source}#c{index}", source=source, text=" ".join(buffer_words)))
            index += 1
            tail = buffer_words[-overlap:] if overlap > 0 else []
            buffer_words = tail + words

        while len(buffer_words) > chunk_size * 1.4:
            piece = buffer_words[:chunk_size]
            chunks.append(Chunk(id=f"{source}#c{index}", source=source, text=" ".join(piece)))
            index += 1
            buffer_words = buffer_words[chunk_size - overlap :]

    if buffer_words:
        chunks.append(Chunk(id=f"{source}#c{index}", source=source, text=" ".join(buffer_words)))

    return chunks


class HybridRetriever:
    """
    Modern Hybrid Search combining:
    1. BM25 keyword search (catches exact terms, numbers, policy names)
    2. Vector cosine search (catches meaning via Gemini embeddings or local TF-IDF)
    3. Reciprocal Rank Fusion (RRF) to merge both ranked lists cleanly
    """

    def __init__(self, llm_client=None):
        self.llm = llm_client
        self.chunks: list[Chunk] = []
        self.chunk_tokens: list[list[str]] = []
        self.doc_freqs: dict[str, int] = {}
        self.avg_doc_len: float = 1.0
        self.vocab: dict[str, int] = {}
        self.tfidf_matrix: np.ndarray | None = None
        self.remote_vectors: np.ndarray | None = None
        self.vector_backend: str = "local-tfidf"
        self.chunk_size: int = 120
        self.chunk_overlap: int = 25
        self.embedding_mode: str = "auto"

    def index_directory(self, docs_dir: Path, chunk_size: int | None = None, overlap: int | None = None, embedding_mode: str | None = None) -> int:
        """Load and index all supported files inside docs_dir."""
        if chunk_size is not None:
            self.chunk_size = max(50, min(int(chunk_size), 400))
        if overlap is not None:
            self.chunk_overlap = max(0, min(int(overlap), self.chunk_size // 2))
        if embedding_mode in ("auto", "gemini", "local-tfidf"):
            self.embedding_mode = embedding_mode

        all_chunks: list[Chunk] = []
        if docs_dir.exists():
            for path in sorted(docs_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in {".txt", ".md", ".pdf"}:
                    text = load_document_text(path)
                    if text.strip():
                        all_chunks.extend(split_into_chunks(path.name, text, chunk_size=self.chunk_size, overlap=self.chunk_overlap))

        self.chunks = all_chunks
        self._build_bm25()
        self._build_vectors()
        return len(self.chunks)

    def list_sources(self) -> list[dict]:
        """Return summary counts per indexed file."""
        counts: dict[str, int] = {}
        for chunk in self.chunks:
            counts[chunk.source] = counts.get(chunk.source, 0) + 1
        return [{"source": name, "chunks": count} for name, count in sorted(counts.items())]

    def _build_bm25(self):
        self.chunk_tokens = [tokenize(c.text) for c in self.chunks]
        self.doc_freqs = {}
        for tokens in self.chunk_tokens:
            for term in set(tokens):
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1
        total_len = sum(len(t) for t in self.chunk_tokens)
        self.avg_doc_len = (total_len / len(self.chunk_tokens)) if self.chunk_tokens else 1.0

    def _build_vectors(self):
        if not self.chunks:
            self.tfidf_matrix = None
            self.remote_vectors = None
            self.vector_backend = "none"
            return

        # Always build a fast local TF-IDF matrix as fallback.
        terms = sorted(self.doc_freqs.keys())
        self.vocab = {term: idx for idx, term in enumerate(terms)}
        n_docs = len(self.chunks)
        matrix = np.zeros((n_docs, len(self.vocab)), dtype=np.float32)

        for i, tokens in enumerate(self.chunk_tokens):
            if not tokens:
                continue
            tf: dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            for term, count in tf.items():
                j = self.vocab[term]
                idf = math.log((n_docs + 1) / (self.doc_freqs[term] + 1)) + 1.0
                matrix[i, j] = (count / len(tokens)) * idf

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.tfidf_matrix = matrix / norms

        # Upgrade to Gemini dense embeddings when allowed and a key is available.
        self.remote_vectors = None
        self.vector_backend = "local-tfidf"
        if self.embedding_mode != "local-tfidf" and self.llm and self.llm.has_remote_embeddings:
            try:
                vecs = self.llm.embed_texts([c.text for c in self.chunks])
                if len(vecs) == len(self.chunks):
                    arr = np.array(vecs, dtype=np.float32)
                    v_norms = np.linalg.norm(arr, axis=1, keepdims=True)
                    v_norms[v_norms == 0] = 1.0
                    self.remote_vectors = arr / v_norms
                    self.vector_backend = f"gemini:{self.llm.gemini_embed_model}"
            except Exception:
                self.remote_vectors = None
                self.vector_backend = "local-tfidf"

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n_docs = len(self.chunks)
        scores = np.zeros(n_docs, dtype=np.float32)
        q_tokens = tokenize(query)
        if not q_tokens or n_docs == 0:
            return scores

        for i, tokens in enumerate(self.chunk_tokens):
            doc_len = len(tokens)
            tf: dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self.doc_freqs.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + k1 * (1.0 - b + b * (doc_len / self.avg_doc_len))
                score += idf * ((freq * (k1 + 1.0)) / denom)
            scores[i] = score
        return scores

    def _vector_scores(self, query: str) -> np.ndarray:
        n_docs = len(self.chunks)
        if n_docs == 0:
            return np.zeros(0, dtype=np.float32)

        if self.remote_vectors is not None and self.llm and self.llm.has_remote_embeddings:
            try:
                q_vec = np.array(self.llm.embed_texts([query])[0], dtype=np.float32)
                q_norm = np.linalg.norm(q_vec)
                if q_norm > 0:
                    q_vec = q_vec / q_norm
                return self.remote_vectors @ q_vec
            except Exception:
                pass

        if self.tfidf_matrix is None or not self.vocab:
            return np.zeros(n_docs, dtype=np.float32)

        q_tokens = tokenize(query)
        q_vec = np.zeros(len(self.vocab), dtype=np.float32)
        for term in q_tokens:
            if term in self.vocab:
                j = self.vocab[term]
                idf = math.log((n_docs + 1) / (self.doc_freqs[term] + 1)) + 1.0
                q_vec[j] += idf
        norm = np.linalg.norm(q_vec)
        if norm == 0:
            return np.zeros(n_docs, dtype=np.float32)
        q_vec = q_vec / norm
        return self.tfidf_matrix @ q_vec

    def search(self, query: str, top_k: int = 4, rrf_k: int = 60) -> list[dict]:
        """Run BM25 + Vector search and merge rankings with Reciprocal Rank Fusion."""
        if not self.chunks:
            return []

        bm25 = self._bm25_scores(query)
        vec = self._vector_scores(query)

        bm25_order = np.argsort(-bm25)
        vec_order = np.argsort(-vec)

        bm25_ranks = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}
        vec_ranks = {int(idx): rank + 1 for rank, idx in enumerate(vec_order)}

        fused = []
        for idx, chunk in enumerate(self.chunks):
            rrf_score = (1.0 / (rrf_k + bm25_ranks[idx])) + (1.0 / (rrf_k + vec_ranks[idx]))
            fused.append({
                "id": chunk.id,
                "source": chunk.source,
                "text": chunk.text,
                "bm25": round(float(bm25[idx]), 4),
                "vector": round(float(vec[idx]), 4),
                "score": round(float(rrf_score), 5),
            })

        fused.sort(key=lambda item: item["score"], reverse=True)
        return fused[:top_k]
