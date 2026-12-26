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
    """Raised when a hosted or local LLM API call fails with actionable info."""

    def __init__(self, provider: str, model: str, detail: str, status_code: int | None = None):
        self.provider = provider
        self.model = model
        self.detail = detail
        self.status_code = status_code
        super().__init__(f"{provider} ({model}) failed: {detail}")


class LLMClient:
    """
    Simple LLM wrapper supporting Gemini, Groq, OpenAI, Ollama, and Offline fallback.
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

        self.openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

        self.ollama_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip().rstrip("/")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2").strip()
        self.ollama_enabled = bool(os.getenv("OLLAMA_BASE_URL", "").strip())

        self.requested_provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()
        self.provider = self._resolve_provider(self.requested_provider)

        self.connect_timeout = float(os.getenv("LLM_CONNECT_TIMEOUT", str(self.CONNECT_TIMEOUT)))
        self.read_timeout = float(os.getenv("LLM_READ_TIMEOUT", str(self.READ_TIMEOUT)))
        logger.info(
            "Initialized LLMClient provider=%s requested=%s gemini=%s groq=%s openai=%s ollama=%s",
            self.provider,
            self.requested_provider,
            bool(self.gemini_key),
            bool(self.groq_key),
            bool(self.openai_key),
            self.ollama_enabled,
        )

    def _resolve_provider(self, requested: str | None) -> str:
        req = (requested or "auto").strip().lower()
        if req == "groq" and self.groq_key:
            return "groq"
        if req == "gemini" and self.gemini_key:
            return "gemini"
        if req == "openai" and self.openai_key:
            return "openai"
        if req == "ollama":
            return "ollama"
        if req == "offline":
            return "offline"
        if self.gemini_key:
            return "gemini"
        if self.groq_key:
            return "groq"
        if self.openai_key:
            return "openai"
        return "offline"

    @property
    def is_live(self) -> bool:
        return self.provider in ("gemini", "groq", "openai", "ollama")

    def is_provider_ready(self, provider: str | None) -> bool:
        p = self._resolve_provider(provider)
        return p in ("gemini", "groq", "openai", "ollama")

    @property
    def has_remote_embeddings(self) -> bool:
        return bool(self.gemini_key)

    def _timeout(self) -> tuple[float, float]:
        return (self.connect_timeout, self.read_timeout)

    def ask(
        self,
        prompt: str,
        system: str = "You are a helpful, precise AI assistant.",
        temperature: float = 0.2,
        provider_override: str | None = None,
        model_override: str | None = None,
        max_tokens: int = 512,
        ollama_url: str | None = None,
    ) -> str:
        """Send a prompt to the active (or overridden) LLM provider and return plain text."""
        chosen = self._resolve_provider(provider_override) if provider_override and provider_override != "auto" else self.provider
        allow_fallback = (provider_override in (None, "", "auto")) and self.requested_provider == "auto"

        if chosen == "gemini":
            try:
                return self._call_gemini(prompt, system, temperature, model_override or self.gemini_model, max_tokens)
            except Exception as err:
                if allow_fallback and self.groq_key:
                    logger.warning("Gemini failed in auto mode (%s); falling back to Groq.", err)
                    return self._call_groq(prompt, system, temperature, self.groq_model, max_tokens)
                raise
        if chosen == "groq":
            try:
                return self._call_groq(prompt, system, temperature, model_override or self.groq_model, max_tokens)
            except Exception as err:
                if allow_fallback and self.gemini_key:
                    logger.warning("Groq failed in auto mode (%s); falling back to Gemini.", err)
                    return self._call_gemini(prompt, system, temperature, self.gemini_model, max_tokens)
                raise
        if chosen == "openai":
            return self._call_openai(prompt, system, temperature, model_override or self.openai_model, max_tokens)
        if chosen == "ollama":
            return self._call_ollama(prompt, system, temperature, model_override or self.ollama_model, ollama_url or self.ollama_url)
        raise RuntimeError("No API key configured (running in offline mode).")

    def ask_json(
        self,
        prompt: str,
        system: str = "Return ONLY valid JSON.",
        temperature: float = 0.0,
        provider_override: str | None = None,
        model_override: str | None = None,
    ) -> dict:
        """Ask the LLM for JSON and parse it safely even if wrapped in code fences."""
        raw = self.ask(
            prompt,
            system=system + " Respond with valid JSON only.",
            temperature=temperature,
            provider_override=provider_override,
            model_override=model_override,
        )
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

    def _call_gemini(self, prompt: str, system: str, temperature: float, model: str, max_tokens: int) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={self.gemini_key}"
        headers = {"Content-Type": "application/json", "Connection": "close"}
        payload = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        t0 = time.monotonic()
        logger.info("Calling Gemini model=%s timeout=%s", model, self._timeout())
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=self._timeout())
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            logger.exception("Gemini request exception elapsed_ms=%d %s: %s", elapsed_ms, type(exc).__name__, exc)
            raise LLMRequestError("gemini", model, f"{type(exc).__name__}: {exc}") from exc

        logger.info("Gemini response status=%s elapsed_ms=%d", response.status_code, int((time.monotonic() - t0) * 1000))
        if response.status_code >= 400:
            raise LLMRequestError("gemini", model, self._extract_error(response), response.status_code)
        return response.json()["candidates"][0]["content"]["parts"][0]["text"].strip()

    def _call_groq(self, prompt: str, system: str, temperature: float, model: str, max_tokens: int) -> str:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.groq_key}",
            "Content-Type": "application/json",
            "Connection": "close",
            "User-Agent": "PokeAI/1.0",
        }
        payload = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        }
        t0 = time.monotonic()
        logger.info("Calling Groq model=%s timeout=%s", model, self._timeout())
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=self._timeout())
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            logger.exception("Groq request exception elapsed_ms=%d %s: %s", elapsed_ms, type(exc).__name__, exc)
            raise LLMRequestError("groq", model, f"{type(exc).__name__}: {exc}") from exc

        logger.info("Groq response status=%s elapsed_ms=%d", response.status_code, int((time.monotonic() - t0) * 1000))
        if response.status_code >= 400:
            raise LLMRequestError("groq", model, self._extract_error(response), response.status_code)
        return response.json()["choices"][0]["message"]["content"].strip()

    def _call_openai(self, prompt: str, system: str, temperature: float, model: str, max_tokens: int) -> str:
        if not self.openai_key:
            raise LLMRequestError("openai", model, "OPENAI_API_KEY is not configured on the server.")
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.openai_key}",
            "Content-Type": "application/json",
            "Connection": "close",
        }
        payload = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        }
        t0 = time.monotonic()
        logger.info("Calling OpenAI model=%s timeout=%s", model, self._timeout())
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=self._timeout())
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            logger.exception("OpenAI request exception elapsed_ms=%d %s: %s", elapsed_ms, type(exc).__name__, exc)
            raise LLMRequestError("openai", model, f"{type(exc).__name__}: {exc}") from exc

        logger.info("OpenAI response status=%s elapsed_ms=%d", response.status_code, int((time.monotonic() - t0) * 1000))
        if response.status_code >= 400:
            raise LLMRequestError("openai", model, self._extract_error(response), response.status_code)
        return response.json()["choices"][0]["message"]["content"].strip()

    def _call_ollama(self, prompt: str, system: str, temperature: float, model: str, base_url: str) -> str:
        url = f"{base_url.rstrip('/')}/api/chat"
        payload = {
            "model": model,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        }
        t0 = time.monotonic()
        logger.info("Calling Ollama url=%s model=%s", url, model)
        try:
            response = requests.post(url, json=payload, timeout=self._timeout())
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            logger.exception("Ollama request exception elapsed_ms=%d %s: %s", elapsed_ms, type(exc).__name__, exc)
            raise LLMRequestError("ollama", model, f"{type(exc).__name__}: {exc}") from exc

        logger.info("Ollama response status=%s elapsed_ms=%d", response.status_code, int((time.monotonic() - t0) * 1000))
        if response.status_code >= 400:
            raise LLMRequestError("ollama", model, self._extract_error(response), response.status_code)
        return response.json()["message"]["content"].strip()
