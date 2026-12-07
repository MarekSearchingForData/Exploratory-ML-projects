"""Minimal OpenAI-compatible chat client (LM Studio, llama.cpp server, ...)."""
import time
from dataclasses import dataclass

import requests


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    wall_seconds: float


class ChatClient:
    def __init__(self, base_url: str, model: str, temperature: float = 0.0):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.temperature = temperature

    def chat(self, system: str, user: str, max_tokens: int) -> Completion:
        t0 = time.perf_counter()
        r = requests.post(self.url, timeout=1800, json={
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        })
        r.raise_for_status()
        body = r.json()
        usage = body.get("usage") or {}
        return Completion(
            text=(body["choices"][0]["message"]["content"] or "").strip(),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            wall_seconds=time.perf_counter() - t0,
        )
