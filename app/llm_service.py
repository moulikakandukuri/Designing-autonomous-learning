"""LLM & Environment Configuration Service.

Manages API keys safely via .env (never exposing raw secrets to the UI),
initializes LangChain chat models matching the original repository's Groq
defaults (with optional Gemini/OpenAI support), and validates connectivity.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv, set_key

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

# Load .env on module import
load_dotenv(ENV_PATH, override=True)

SUPPORTED_PROVIDERS = {
    "groq": {
        "label": "Groq (Original Repository Default)",
        "env_var": "GROQ_API_KEY",
        "chat_model": "llama-3.3-70b-versatile",
        "tools_model": "openai/gpt-oss-20b",
        "key_url": "https://console.groq.com/keys",
        "models": [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "openai/gpt-oss-20b",
            "qwen/qwen3-32b",
        ],
    },
    "google_genai": {
        "label": "Google Gemini (Optional Alternative)",
        "env_var": "GOOGLE_API_KEY",
        "chat_model": "gemini-2.5-flash",
        "tools_model": "gemini-2.5-flash",
        "key_url": "https://aistudio.google.com/apikey",
        "models": [
            "gemini-2.5-flash",
            "gemini-2.0-flash",
            "gemini-2.5-pro",
        ],
    },
    "openai": {
        "label": "OpenAI (Optional Alternative)",
        "env_var": "OPENAI_API_KEY",
        "chat_model": "gpt-4o-mini",
        "tools_model": "gpt-4o-mini",
        "key_url": "https://platform.openai.com/api-keys",
        "models": [
            "gpt-4o-mini",
            "gpt-4o",
        ],
    },
}


def reload_env() -> None:
    """Reload environment variables from .env without wiping manually set env vars."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=True)


def _mask_key(val: Optional[str]) -> Optional[str]:
    """Return a safe indicator that a key is set without exposing any key characters."""
    if not val:
        return None
    cleaned = val.strip()
    if not cleaned or cleaned.startswith("your_") or cleaned.endswith("_here"):
        return None
    return "protected in .env"


def _sanitize_error(message: str) -> str:
    """Remove any configured API key values from error strings before returning or logging."""
    safe = str(message)
    for env_name in ("GROQ_API_KEY", "TAVILY_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        secret = get_valid_env(env_name)
        if secret and len(secret) >= 6:
            safe = safe.replace(secret, "[REDACTED]")
    return safe


def _friendly_llm_error(provider: str, model: str, exc: Exception) -> str:
    """Convert raw provider errors into clear, safe user-facing messages."""
    raw = _sanitize_error(str(exc))
    low = raw.lower()
    if "missing groq_api_key" in low or "missing google_api_key" in low or "missing openai_api_key" in low:
        return raw
    if "401" in raw or "invalid_api_key" in low or "authentication" in low or "unauthorized" in low:
        return f"Authentication failed for {provider}. Please verify that your API key is valid and active (raw: {raw[:180]})."
    if "404" in raw or "model_not_found" in low or "decommissioned" in low:
        return f"Model '{model}' is unavailable for {provider}. Try selecting another model (e.g. llama-3.3-70b-versatile or llama-3.1-8b-instant) in Settings."
    if "429" in raw or "rate_limit" in low or "rate limit" in low:
        return f"Rate limit reached on {provider}:{model}. Wait a few seconds and retry."
    return raw


def get_valid_env(name: str) -> Optional[str]:
    """Return an env var value if set and not a placeholder."""
    val = os.environ.get(name, "").strip()
    if not val or val.startswith("your_") or val.endswith("_here"):
        return None
    return val


def get_active_provider() -> str:
    """Return the active LLM provider, defaulting to Groq (repo default)."""
    configured = os.environ.get("ALA_PROVIDER", "").strip().lower()
    if configured in SUPPORTED_PROVIDERS:
        return configured
    if get_valid_env("GROQ_API_KEY"):
        return "groq"
    if get_valid_env("GOOGLE_API_KEY") or get_valid_env("GEMINI_API_KEY"):
        return "google_genai"
    if get_valid_env("OPENAI_API_KEY"):
        return "openai"
    return "groq"


def get_provider_key(provider: str) -> Optional[str]:
    """Fetch API key for a given provider."""
    if provider == "google_genai":
        return get_valid_env("GOOGLE_API_KEY") or get_valid_env("GEMINI_API_KEY")
    info = SUPPORTED_PROVIDERS.get(provider)
    if not info:
        return None
    return get_valid_env(info["env_var"])


def get_active_model_name(provider: Optional[str] = None, purpose: Literal["chat", "structured", "tools"] = "chat") -> str:
    """Get model identifier for the requested provider and purpose."""
    prov = provider or get_active_provider()
    override = os.environ.get("ALA_MODEL", "").strip()
    if override and purpose != "tools":
        return override
    info = SUPPORTED_PROVIDERS.get(prov, SUPPORTED_PROVIDERS["groq"])
    return info["tools_model"] if purpose == "tools" else info["chat_model"]


def is_llm_configured() -> bool:
    """Return True if the active LLM provider has a valid API key."""
    return bool(get_provider_key(get_active_provider()))


def is_tavily_configured() -> bool:
    """Return True if Tavily web search API key is set."""
    return bool(get_valid_env("TAVILY_API_KEY"))


def get_status_summary() -> dict:
    """Return safe, secret-free configuration status for the UI."""
    reload_env()
    active_provider = get_active_provider()
    active_model = get_active_model_name(active_provider, "chat")
    groq_key = get_valid_env("GROQ_API_KEY")
    tavily_key = get_valid_env("TAVILY_API_KEY")
    google_key = get_valid_env("GOOGLE_API_KEY") or get_valid_env("GEMINI_API_KEY")
    openai_key = get_valid_env("OPENAI_API_KEY")

    return {
        "active_provider": active_provider,
        "active_provider_label": SUPPORTED_PROVIDERS[active_provider]["label"],
        "active_model": active_model,
        "llm_configured": is_llm_configured(),
        "tavily_configured": bool(tavily_key),
        "research_mode": (
            "full_langgraph_tavily"
            if (active_provider == "groq" and groq_key and tavily_key)
            else "tavily_plus_llm"
            if (is_llm_configured() and tavily_key)
            else "llm_synthesis_no_tavily"
            if is_llm_configured()
            else "not_configured"
        ),
        "keys": {
            "GROQ_API_KEY": {
                "configured": bool(groq_key),
                "preview": _mask_key(groq_key),
                "required": active_provider == "groq",
                "url": "https://console.groq.com/keys",
                "label": "Groq API Key (Free tier available - original repo default)",
            },
            "TAVILY_API_KEY": {
                "configured": bool(tavily_key),
                "preview": _mask_key(tavily_key),
                "required": False,
                "url": "https://app.tavily.com/",
                "label": "Tavily Search API Key (Free tier - enables live web research)",
            },
            "GOOGLE_API_KEY": {
                "configured": bool(google_key),
                "preview": _mask_key(google_key),
                "required": active_provider == "google_genai",
                "url": "https://aistudio.google.com/apikey",
                "label": "Google Gemini API Key (Optional alternative LLM)",
            },
            "OPENAI_API_KEY": {
                "configured": bool(openai_key),
                "preview": _mask_key(openai_key),
                "required": active_provider == "openai",
                "url": "https://platform.openai.com/api-keys",
                "label": "OpenAI API Key (Optional alternative LLM)",
            },
        },
        "providers": SUPPORTED_PROVIDERS,
        "env_file_exists": ENV_PATH.exists(),
    }


def save_settings(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    groq_api_key: Optional[str] = None,
    tavily_api_key: Optional[str] = None,
    google_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
) -> dict:
    """Persist provided settings to local .env file and update current process env."""
    if not ENV_PATH.exists():
        ENV_PATH.write_text("# Autonomous Learning Agent local environment config\n", encoding="utf-8")

    def _update(env_name: str, value: Optional[str]) -> None:
        if value is None:
            return
        cleaned = value.strip()
        if not cleaned:
            return
        set_key(str(ENV_PATH), env_name, cleaned, quote_mode="never")
        os.environ[env_name] = cleaned

    if provider and provider in SUPPORTED_PROVIDERS:
        set_key(str(ENV_PATH), "ALA_PROVIDER", provider, quote_mode="never")
        os.environ["ALA_PROVIDER"] = provider

    if model is not None:
        cleaned_model = model.strip()
        if cleaned_model:
            set_key(str(ENV_PATH), "ALA_MODEL", cleaned_model, quote_mode="never")
            os.environ["ALA_MODEL"] = cleaned_model
        elif "ALA_MODEL" in os.environ:
            set_key(str(ENV_PATH), "ALA_MODEL", "", quote_mode="never")
            os.environ.pop("ALA_MODEL", None)

    _update("GROQ_API_KEY", groq_api_key)
    _update("TAVILY_API_KEY", tavily_api_key)
    _update("GOOGLE_API_KEY", google_api_key)
    _update("OPENAI_API_KEY", openai_api_key)

    return get_status_summary()


def init_llm(purpose: Literal["chat", "structured", "tools"] = "chat", temperature: float = 0.2):
    """Initialize a LangChain chat model for the active provider."""
    reload_env()
    provider = get_active_provider()
    api_key = get_provider_key(provider)
    if not api_key:
        info = SUPPORTED_PROVIDERS[provider]
        raise RuntimeError(
            f"Missing {info['env_var']}. Please add your API key in Settings "
            f"(get one at {info['key_url']}) or inside the .env file."
        )

    # Ensure provider env var is explicitly populated for LangChain SDKs
    if provider == "google_genai" and not os.environ.get("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = api_key
    elif provider == "groq":
        os.environ["GROQ_API_KEY"] = api_key
    elif provider == "openai":
        os.environ["OPENAI_API_KEY"] = api_key

    from langchain.chat_models import init_chat_model

    model_name = get_active_model_name(provider, purpose)
    return init_chat_model(f"{provider}:{model_name}", temperature=temperature)


def test_connections() -> dict:
    """Test real connectivity to the configured LLM and optional Tavily search."""
    reload_env()
    provider = get_active_provider()
    model = get_active_model_name(provider, "chat")
    results = {
        "llm": {"ok": False, "provider": provider, "model": model, "message": ""},
        "tavily": {"ok": False, "configured": is_tavily_configured(), "message": ""},
    }

    # Test LLM
    try:
        llm = init_llm("chat", temperature=0.0)
        resp = llm.invoke("Reply with exactly: CONNECTION_OK")
        text = str(getattr(resp, "content", resp)).strip()
        results["llm"]["ok"] = True
        results["llm"]["message"] = f"Connected successfully to {provider}:{model} (response: {text[:40]})."
    except Exception as exc:
        results["llm"]["ok"] = False
        results["llm"]["message"] = _friendly_llm_error(provider, model, exc)

    # Test Tavily if configured
    if is_tavily_configured():
        try:
            from tavily import TavilyClient

            client = TavilyClient(api_key=get_valid_env("TAVILY_API_KEY"))
            res = client.search("Generative AI overview", max_results=1)
            count = len(res.get("results", []))
            results["tavily"]["ok"] = True
            results["tavily"]["message"] = f"Tavily Search connected ({count} result returned)."
        except Exception as exc:
            results["tavily"]["ok"] = False
            results["tavily"]["message"] = _sanitize_error(str(exc))
    else:
        results["tavily"]["message"] = "Not configured (optional — add TAVILY_API_KEY for live web search)."

    return results

