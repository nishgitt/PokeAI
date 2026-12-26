import json
import logging
import os
import re
import time
import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("pokeai.llm")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class LLMRequestError(RuntimeError):
    """Raised when a hosted LLM API call fails with actionable diagnostic info."""

    def __init__(self, provider: str, model: str, detail: str, status_code: int | None = None):
        self.provider = provider
        self.model = model
        self.detail = detail
        self.status_code = status_code
        super().__init__(f"{provider} ({model}) failed: {detail}")


class LLMClient:
    """
    Simple LLM wrapper that automatically picks the best available mode:
    1. Explicit LLM_PROVIDER=groq or LLM_PROVIDER=gemini (if matching key is set)
    2. Auto: Gemini if GEMINI_API_KEY is set, otherwise Groq if GROQ_API_KEY is set
    3. Offline mode (no key needed, uses deterministic fallbacks)
    """

    CONNECT_TIMEOUT = 5
    READ_TIMEOUT = 15
    EMBED_TIMEOUT = (5, 10)

    def __init__(self):
        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        self.gemini_embed_model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()

        self.groq_key = os.getenv("GROQ_API_KEY", "").strip()
        self.groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()

        self.requested_provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()
        if self.requested_provider == "groq" and self.groq_key:
            self.provider = "groq"
        elif self.requested_provider == "gemini" and self.gemini_key:
            self.provider = "gemini"
        elif self.gemini_key:
            self.provider = "gemini"
        elif self.groq_key:
            self.provider = "groq"
        else:
            self.provider = "offline"

        self.connect_timeout = float(os.getenv("LLM_CONNECT_TIMEOUT", str(self.CONNECT_TIMEOUT)))
        self.read_timeout = float(os.getenv("LLM_READ_TIMEOUT", str(self.READ_TIMEOUT)))
        logger.info(
            "Initialized LLMClient provider=%s requested=%s gemini_key=%s groq_key=%s timeout=(%s, %s)",
            self.provider,
            self.requested_provider,
            bool(self.gemini_key),
            bool(self.groq_key),
            self.connect_timeout,
            self.read_timeout,
        )

    @property
    def is_live(self) -> bool:
        return self.provider in ("gemini", "groq")

    @property
    def has_remote_embeddings(self) -> bool:
        return bool(self.gemini_key)

    def _timeout(self) -> tuple[float, float]:
        return (self.connect_timeout, self.read_timeout)

    def ask(self, prompt: str, system: str = "You are a helpful, precise AI assistant.", temperature: float = 0.2) -> str:
        """Send a prompt to the active LLM provider and return plain text."""
        if self.provider == "gemini":
            try:
                return self._call_gemini(prompt, system, temperature)
            except Exception as primary_err:
                if self.requested_provider == "auto" and self.groq_key:
                    logger.warning("Gemini failed in auto mode (%s: %s); falling back to Groq.", type(primary_err).__name__, primary_err)
                    return self._call_groq(prompt, system, temperature)
                raise
        if self.provider == "groq":
            try:
                return self._call_groq(prompt, system, temperature)
            except Exception as primary_err:
                if self.requested_provider == "auto" and self.gemini_key:
                    logger.warning("Groq failed in auto mode (%s: %s); falling back to Gemini.", type(primary_err).__name__, primary_err)
                    return self._call_gemini(prompt, system, temperature)
                raise
        raise RuntimeError("No API key configured (running in offline mode).")

    def ask_json(self, prompt: str, system: str = "Return ONLY valid JSON.", temperature: float = 0.0) -> dict:
        """Ask the LLM for JSON and parse it safely even if wrapped in code fences."""
        raw = self.ask(prompt, system=system + " Respond with valid JSON only.", temperature=temperature)
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE | re.MULTILINE)
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError(f"LLM did not return JSON: {raw[:200]}")
        return json.loads(match.group(0))

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate dense semantic embeddings using Gemini when available."""
        if not self.gemini_key or not texts:
            return []

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.gemini_embed_model}:batchEmbedContents?key={self.gemini_key}"
        payload = {
            "requests": [
                {
                    "model": f"models/{self.gemini_embed_model}",
                    "content": {"parts": [{"text": text[:2000]}]},
                }
                for text in texts
            ]
        }
        headers = {"Content-Type": "application/json", "Connection": "close"}
        t0 = time.monotonic()
        logger.info("Calling Gemini embeddings model=%s count=%d", self.gemini_embed_model, len(texts))
        response = requests.post(url, headers=headers, json=payload, timeout=self.EMBED_TIMEOUT)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        logger.info("Gemini embeddings finished status=%s elapsed_ms=%d", response.status_code, elapsed_ms)
        if response.status_code >= 400:
            raise LLMRequestError("gemini", self.gemini_embed_model, self._extract_error(response), response.status_code)
        data = response.json()
        return [item["values"] for item in data.get("embeddings", [])]

    @staticmethod
    def _extract_error(response: requests.Response) -> str:
        body = (response.text or "").strip().replace("\n", " ")
        try:
            parsed = response.json()
            err = parsed.get("error")
            if isinstance(err, dict):
                msg = err.get("message") or err.get("status") or body
                return f"HTTP {response.status_code}: {str(msg)[:300]}"
            if isinstance(err, str):
                return f"HTTP {response.status_code}: {err[:300]}"
        except ValueError:
            pass
        return f"HTTP {response.status_code}: {body[:300]}"

    def _call_gemini(self, prompt: str, system: str, temperature: float) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.gemini_model}:generateContent?key={self.gemini_key}"
        headers = {
            "Content-Type": "application/json",
            "Connection": "close",
        }
        payload = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": 512,
            },
        }
        t0 = time.monotonic()
        logger.info("Calling Gemini generateContent model=%s timeout=%s", self.gemini_model, self._timeout())
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=self._timeout())
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            logger.exception("Gemini request exception elapsed_ms=%d %s: %s", elapsed_ms, type(exc).__name__, exc)
            raise LLMRequestError("gemini", self.gemini_model, f"{type(exc).__name__}: {exc}") from exc

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        logger.info("Gemini response status=%s elapsed_ms=%d", response.status_code, elapsed_ms)
        if response.status_code >= 400:
            detail = self._extract_error(response)
            logger.error("Gemini error model=%s %s", self.gemini_model, detail)
            raise LLMRequestError("gemini", self.gemini_model, detail, response.status_code)

        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    def _call_groq(self, prompt: str, system: str, temperature: float) -> str:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.groq_key}",
            "Content-Type": "application/json",
            "Connection": "close",
            "User-Agent": "PokeAI/1.0",
        }
        payload = {
            "model": self.groq_model,
            "temperature": temperature,
            "max_tokens": 512,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        t0 = time.monotonic()
        logger.info("Calling Groq chat/completions model=%s timeout=%s", self.groq_model, self._timeout())
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=self._timeout())
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            logger.exception("Groq request exception elapsed_ms=%d %s: %s", elapsed_ms, type(exc).__name__, exc)
            raise LLMRequestError("groq", self.groq_model, f"{type(exc).__name__}: {exc}") from exc

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        logger.info("Groq response status=%s elapsed_ms=%d", response.status_code, elapsed_ms)
        if response.status_code >= 400:
            detail = self._extract_error(response)
            logger.error("Groq error model=%s %s", self.groq_model, detail)
            raise LLMRequestError("groq", self.groq_model, detail, response.status_code)

        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
