"""LLM providers.

The app never stores a key in code. A key is read from the environment, or from
Streamlit secrets when the app runs on Streamlit Community Cloud:

  GEMINI_API_KEY (or GOOGLE_API_KEY) -> Google Gemini
  LLM_BASE_URL + LLM_API_KEY         -> any OpenAI-compatible endpoint
  POLLINATIONS_ENABLE=1              -> free key-less demo endpoint (opt-in)

Set LLM_PROVIDER to gemini | openai | pollinations | none to force one.
"""

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "90"))
DISCOVERY_TIMEOUT = 12      # لستة الموديلات؛ لو بطأت بنكمّل باللستة الاحتياطية

# Only used when listing the key's models fails.
FALLBACK_GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]
_MODEL_CACHE = []


class ProviderError(RuntimeError):
    pass


def setting(name: str, default: str = "") -> str:
    """Read a setting from the environment, then from Streamlit secrets."""
    value = os.environ.get(name)
    if value:
        return value
    try:
        import streamlit as st
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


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


def gemini_models(key: str) -> list:
    """Ask the API which models this key can use, so a renamed model cannot break the app."""
    global _MODEL_CACHE
    wanted = setting("GEMINI_MODEL")
    if not _MODEL_CACHE:
        names = []
        try:
            url = ("https://generativelanguage.googleapis.com/v1beta/models"
                   "?pageSize=100&key=" + urllib.parse.quote(key))
            with urllib.request.urlopen(url, timeout=DISCOVERY_TIMEOUT) as r:
                data = json.loads(r.read().decode("utf-8"))
            for m in data.get("models", []):
                if "generateContent" in (m.get("supportedGenerationMethods") or []):
                    names.append(m.get("name", "").split("/", 1)[-1])
        except Exception:
            names = []

        def version(name):
            return [int(n) for n in re.findall(r"\d+", name)] or [0]

        flash = sorted([n for n in names if "flash" in n], key=version, reverse=True)
        other = sorted([n for n in names
                        if "flash" not in n and "embedding" not in n and "aqa" not in n],
                       key=version, reverse=True)
        _MODEL_CACHE = (flash + other) or list(FALLBACK_GEMINI_MODELS)
    return ([wanted] if wanted else []) + [m for m in _MODEL_CACHE if m != wanted]


def _gemini(system: str, user: str) -> dict:
    key = setting("GEMINI_API_KEY") or setting("GOOGLE_API_KEY")
    if not key:
        raise ProviderError("مفيش مفتاح Gemini")
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 900},
    }
    last = None
    for model in gemini_models(key)[:4]:
        url = ("https://generativelanguage.googleapis.com/v1beta/models/"
               + urllib.parse.quote(model) + ":generateContent?key=" + urllib.parse.quote(key))
        try:
            data = _post(url, payload, {})
        except ProviderError as e:
            last = e
            message = str(e).lower()
            if "404" in message or "400" in message or "not found" in message:
                continue          # model retired or not available to this key: try the next one
            if "timed out" in message or "timeout" in message:
                try:              # شبكة بطيئة: محاولة تانية بنفس الموديل قبل ما نستسلم
                    data = _post(url, payload, {})
                except ProviderError as retry_error:
                    last = retry_error
                    continue
            else:
                raise
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError):
            last = ProviderError(f"unexpected Gemini response: {str(data)[:300]}")
            continue
        if text:
            return {"text": text, "model": model}
        last = ProviderError("Gemini رجع جواب فاضي")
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
    forced = (setting("LLM_PROVIDER", "auto") or "auto").lower()
    has_gemini = bool(setting("GEMINI_API_KEY") or setting("GOOGLE_API_KEY"))
    if forced == "none":
        return "none"
    if forced == "gemini":
        return "gemini" if has_gemini else "none"
    if forced == "openai":
        return "openai" if setting("LLM_BASE_URL") else "none"
    if forced == "pollinations":
        return "pollinations"
    if has_gemini:
        return "gemini"
    if setting("LLM_BASE_URL") and setting("LLM_API_KEY"):
        return "openai"
    if setting("POLLINATIONS_ENABLE") == "1":
        return "pollinations"      # key-less demo endpoint, opt-in only (rate limited)
    return "none"


def ask(system: str, user: str) -> dict:
    """Return {text, provider}. Raises ProviderError when the provider fails."""
    provider = available()
    if provider == "none":
        raise ProviderError("no LLM provider configured")
    if provider == "gemini":
        out = _gemini(system, user)
        return {"text": out["text"], "provider": f"gemini ({out['model']})"}
    if provider == "openai":
        return {
            "text": _openai_compatible(
                setting("LLM_BASE_URL"),
                setting("LLM_API_KEY"),
                setting("LLM_MODEL", "gpt-4o-mini"),
                system,
                user,
            ),
            "provider": "openai-compatible",
        }
    return {
        "text": _openai_compatible(
            setting("POLLINATIONS_BASE_URL", "https://text.pollinations.ai/openai"),
            setting("POLLINATIONS_API_KEY"),
            setting("POLLINATIONS_MODEL", "openai"),
            system,
            user,
        ),
        "provider": "pollinations",
    }
