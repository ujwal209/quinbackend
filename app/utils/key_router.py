import asyncio
import os
import logging
from functools import lru_cache
import time
from dotenv import load_dotenv
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_groq import ChatGroq

load_dotenv()

# Locked exclusively to Groq GPT-OSS as requested
GROQ_GPT_OSS_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
if "gpt-oss" not in GROQ_GPT_OSS_MODEL:
    GROQ_GPT_OSS_MODEL = "openai/gpt-oss-120b"

def _parse_keys(env_var: str, fallback_single: str) -> list[str]:
    raw = os.getenv(env_var, "")
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    if not keys:
        single = os.getenv(fallback_single, "").strip()
        if single:
            keys = [single]
    return keys


class RoundRobinKeyPool:
    """Async-safe round-robin API key pool with automatic 429 cooldown tracking."""

    def __init__(self, name: str, keys: list[str], cooldown_seconds: int = 60):
        self.name = name
        self.keys = list(dict.fromkeys(keys))
        self.cooldown_seconds = cooldown_seconds
        self._index = 0
        self._cooldowns: dict[str, float] = {}
        self._lock = asyncio.Lock()

    @property
    def size(self) -> int:
        return len(self.keys)

    async def get_key(self) -> str:
        if not self.keys:
            raise RuntimeError(f"No API keys configured for {self.name}.")

        async with self._lock:
            now = time.monotonic()
            total = len(self.keys)
            for _ in range(total):
                candidate = self.keys[self._index % total]
                self._index = (self._index + 1) % total
                if self._cooldowns.get(candidate, 0) <= now:
                    return candidate

            raise RuntimeError(f"All {self.name} keys are cooling down.")

    async def mark_rate_limited(self, key: str, retry_after: str | None = None):
        try:
            delay = max(self.cooldown_seconds, float(retry_after or 0))
        except ValueError:
            delay = self.cooldown_seconds
        async with self._lock:
            self._cooldowns[key] = time.monotonic() + delay
        logging.getLogger(__name__).warning("provider_key_cooldown pool=%s", self.name)


groq_pool = RoundRobinKeyPool("GROQ_API_KEYS", _parse_keys("GROQ_API_KEYS", "GROQ_API_KEY"))
tavily_pool = RoundRobinKeyPool("TAVILY_API_KEYS", _parse_keys("TAVILY_API_KEYS", "TAVILY_API_KEY"))

async def get_groq_llm(temperature: float = 0.2, max_tokens: int = 4096) -> tuple["ChatGroq", str]:
    """Returns a LangChain ChatGroq instance bound strictly to openai/gpt-oss-120b."""
    api_key = await groq_pool.get_key()
    return _groq_client(api_key, temperature, max_tokens), api_key


@lru_cache(maxsize=32)
def _groq_client(api_key: str, temperature: float, max_tokens: int) -> "ChatGroq":
    from langchain_groq import ChatGroq

    return ChatGroq(
        api_key=api_key,
        model=GROQ_GPT_OSS_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=0,
        timeout=18,
    )
