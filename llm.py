import json
import os
import re
import requests
from dotenv import load_dotenv

load_dotenv()


class LLMClient:
    """
    Simple LLM wrapper that automatically picks the best available mode:
    1. Gemini (if GEMINI_API_KEY is set)
    2. Groq   (if GROQ_API_KEY is set)
    3. Offline mode (no key needed, uses deterministic fallbacks)
    """

    def __init__(self):
        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
        self.gemini_embed_model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()

        self.groq_key = os.getenv("GROQ_API_KEY", "").strip()
        self.groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()

        requested_provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()
        if requested_provider == "groq" and self.groq_key:
            self.provider = "groq"
        elif requested_provider == "gemini" and self.gemini_key:
            self.provider = "gemini"
        elif self.gemini_key:
            self.provider = "gemini"
        elif self.groq_key:
            self.provider = "groq"
        else:
            self.provider = "offline"

    @property
    def is_live(self) -> bool:
        return self.provider in ("gemini", "groq")

    @property
    def has_remote_embeddings(self) -> bool:
        return bool(self.gemini_key)

    def ask(self, prompt: str, system: str = "You are a helpful, precise AI assistant.", temperature: float = 0.2) -> str:
        """Send a prompt to the active LLM provider and return plain text."""
        if self.provider == "gemini":
            return self._call_gemini(prompt, system, temperature)
        if self.provider == "groq":
            return self._call_groq(prompt, system, temperature)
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
        response = requests.post(url, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        return [item["values"] for item in data.get("embeddings", [])]

    def _call_gemini(self, prompt: str, system: str, temperature: float) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.gemini_model}:generateContent?key={self.gemini_key}"
        payload = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        response = requests.post(url, json=payload, timeout=40)
        response.raise_for_status()
        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    def _call_groq(self, prompt: str, system: str, temperature: float) -> str:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.groq_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.groq_model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        response = requests.post(url, headers=headers, json=payload, timeout=40)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
