"""Async adapters for OpenAI-compatible endpoints, Tavily and Upstash."""

import json
import re

from chat import LIMIT, ChatError


class Services:
    def __init__(self, http, env):
        self.http = http
        self.providers = []
        for name, url, default in [
            ("OPENAI", "https://api.openai.com/v1", "gpt-4o-mini"),
            (
                "TOGETHER",
                "https://api.together.xyz/v1",
                "meta-llama/Llama-3.3-70B-Instruct-Turbo",
            ),
        ]:
            if key := env.get(name + "_API_KEY"):
                self.providers.append((url, key, env.get(name + "_MODEL") or default))
        self.search_key = env.get("TAVILY_API_KEY")
        self.url = env.get("UPSTASH_URL", "").rstrip("/")
        self.token = env.get("UPSTASH_TOKEN")
        profile = env.get("XIO_PROFILE")
        self.storage = bool(self.url or self.token)
        if self.storage and not (
            self.url.startswith("https://")
            and self.token
            and re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", profile or "")
        ):
            raise ValueError(
                "Set UPSTASH_URL (HTTPS), UPSTASH_TOKEN and a unique XIO_PROFILE together."
            )
        self.key = f"xio:v2:{profile}"

    async def post(self, url, key, data, timeout=8):
        response = await self.http.post(
            url, headers={"Authorization": "Bearer " + key}, json=data, timeout=timeout
        )
        response.raise_for_status()
        return response.json()

    async def complete(self, provider, prompt):
        url, key, model = provider
        data = await self.post(
            url + "/chat/completions",
            key,
            {"model": model, "messages": prompt, "max_tokens": 512},
            30,
        )
        return data["choices"][0]["message"]["content"]

    async def search(self, query):
        if not self.search_key:
            raise ChatError("Set TAVILY_API_KEY to enable search.")
        data = await self.post(
            "https://api.tavily.com/search",
            self.search_key,
            {"query": query, "max_results": 3},
        )
        return "\n".join(
            item["url"] + " " + item["content"][:1200] for item in data["results"]
        )

    async def load(self):
        if not self.storage:
            return []
        data = await self.post(self.url, self.token, ["GET", self.key])
        turns = json.loads(data["result"] or "[]")
        if not isinstance(turns, list) or not all(
            isinstance(t, list) and len(t) == 2 and all(isinstance(s, str) for s in t)
            for t in turns
        ):
            raise ValueError("Invalid history")
        return turns[-LIMIT:]

    async def save(self, history):
        if self.storage:
            data = await self.post(
                self.url, self.token, ["SET", self.key, json.dumps(history[-LIMIT:])]
            )
            if data.get("result") != "OK":
                raise ChatError("Save failed.")
