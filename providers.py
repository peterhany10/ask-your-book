"""LLM providers.

The app never stores a key in code. It reads one from the environment:

  GEMINI_API_KEY        -> Google Gemini (generativelanguage.googleapis.com)
  LLM_BASE_URL + LLM_API_KEY -> any OpenAI-compatible endpoint
  (nothing set)         -> Pollinations, a free key-less OpenAI-compatible endpoint

Set LLM_PROVIDER to gemini | openai | pollinations | none to force one.
"""

import json
import os
import urllib.error
import urllib.request

TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "75"))
GEMINI_MODELS = [m for m in [
    os.environ.get("GEMINI_MODEL"),
    "gemini-3.5-flash-lite",   # current free-tier default (Dec 2026)
    "gemini-3.8-flash",
    "gemini-2.5-flash-lite",
] if m]


class ProviderError(RuntimeError):
    pass


def _post(url: str, payload: dict, headers: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:400]
        raise ProviderError(f"HTTP {e.code}: {detail}") from e
    except Exception as e:
        raise ProviderError(str(e)) from e


def _gemini(system: str, user: str) -> str:
    key = os.environ["GEMINI_API_KEY"]
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 900},
    }
    last = None
    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        try:
            data = _post(url, payload, {})
        except ProviderError as e:
            last = e
            if "404" in str(e) or "not found" in str(e).lower():
                continue
            raise
        try:
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError):
            last = ProviderError(f"unexpected Gemini response: {str(data)[:300]}")
    raise last or ProviderError("no Gemini model available")


def _openai_compatible(base: str, key: str, model: str, system: str, user: str) -> str:
    data = _post(
        base.rstrip("/") + "/chat/completions",
        {
            "model": model,
            "temperature": 0.2,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        },
        {"Authorization": f"Bearer {key}"} if key else {},
    )
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError):
        raise ProviderError(f"unexpected response: {str(data)[:300]}")


def available() -> str:
    forced = os.environ.get("LLM_PROVIDER", "auto").lower()
    if forced == "none":
        return "none"
    if forced == "gemini":
        return "gemini" if os.environ.get("GEMINI_API_KEY") else "none"
    if forced == "openai":
        return "openai" if os.environ.get("LLM_BASE_URL") else "none"
    if forced == "pollinations":
        return "pollinations"
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    if os.environ.get("LLM_BASE_URL") and os.environ.get("LLM_API_KEY"):
        return "openai"
    if os.environ.get("POLLINATIONS_ENABLE") == "1":
        return "pollinations"      # key-less demo endpoint, opt-in only (rate limited)
    return "none"


def ask(system: str, user: str) -> dict:
    """Return {text, provider}. Raises ProviderError when the provider fails."""
    provider = available()
    if provider == "none":
        raise ProviderError("no LLM provider configured")
    if provider == "gemini":
        return {"text": _gemini(system, user), "provider": "gemini"}
    if provider == "openai":
        return {
            "text": _openai_compatible(
                os.environ["LLM_BASE_URL"],
                os.environ.get("LLM_API_KEY", ""),
                os.environ.get("LLM_MODEL", "gpt-4o-mini"),
                system,
                user,
            ),
            "provider": "openai-compatible",
        }
    return {
        "text": _openai_compatible(
            os.environ.get("POLLINATIONS_BASE_URL", "https://text.pollinations.ai/openai"),
            os.environ.get("POLLINATIONS_API_KEY", ""),
            os.environ.get("POLLINATIONS_MODEL", "openai"),
            system,
            user,
        ),
        "provider": "pollinations",
    }
