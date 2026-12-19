"""Wrapper around Google Gemini (google-genai). Works in offline mode if no key is set."""
import json
import re

from config import GEMINI_API_KEY, LLM_MODEL


class LLMClient:
    def __init__(self):
        self.client = None
        if GEMINI_API_KEY:
            from google import genai
            self.client = genai.Client(api_key=GEMINI_API_KEY)

    @property
    def available(self) -> bool:
        return self.client is not None

    def complete(self, prompt: str, system: str | None = None, temperature: float = 0.2) -> str:
        if not self.client:
            raise RuntimeError("GEMINI_API_KEY is not set")
        from google.genai import types
        config = types.GenerateContentConfig(system_instruction=system, temperature=temperature)
        resp = self.client.models.generate_content(model=LLM_MODEL, contents=prompt, config=config)
        return resp.text or ""

    def complete_json(self, prompt: str, system: str | None = None) -> dict:
        text = self.complete(prompt + "\n\nRespond with ONLY valid JSON, no markdown.",
                             system=system, temperature=0)
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise ValueError("LLM did not return JSON")
        return json.loads(match.group(0))