"""
Provider-aware thinking/reasoning support for OpenAI-compatible APIs.

Each provider exposes thinking differently. This module normalises:
  - request parameterisation (what to add to the API call)
  - response extraction   (where thinking lives in the response)
  - multi-turn rules      (whether to strip reasoning from history)

Supported providers / patterns
────────────────────────────────────────────────────────────────────────────────
Provider        Detection                   API param               Response field
────────────────────────────────────────────────────────────────────────────────
MiniMax         provider=="minimax"         extra_body reasoning_split=True
                                                                    msg.reasoning_details[]
DeepSeek-R1     "deepseek-reasoner" in      (always on)             msg.reasoning_content
                model
DeepSeek-chat   "deepseek" in base_url      extra_body thinking      msg.reasoning_content
Fireworks       "fireworks" in base_url     extra_body thinking      msg.reasoning_content
OpenRouter      "openrouter" in base_url    extra_body reasoning     msg.reasoning (string)
xAI Grok-3-mini "grok-3-mini" in model     reasoning_effort kwarg   msg.reasoning_content
Together AI     "together" in base_url      (always on for R1)      <think> tags in content
Generic         fallback                    no optional fields       msg.reasoning_content
────────────────────────────────────────────────────────────────────────────────
"""

from typing import Optional
from urllib.parse import urlsplit


# ── Detection helpers ──────────────────────────────────────────────────────────

def _m(model: str) -> str:
    return model.lower()

def _host(base_url: str) -> str:
    try:
        return (urlsplit(base_url or "").hostname or "").lower()
    except ValueError:
        return ""


def is_thinking_capable(provider: str, model: str, base_url: str) -> bool:
    """Known adapter route, not a claim that an arbitrary hosted model can reason."""
    host = _host(base_url)
    return provider == "minimax" or host in {
        "api.deepseek.com", "api.fireworks.ai", "openrouter.ai", "api.together.xyz",
    } or (host == "api.x.ai" and model.lower().startswith("grok-3-mini"))


def get_thinking_kwargs(
    provider: str,
    model: str,
    base_url: str,
    budget_tokens: int,
) -> dict:
    """
    Return kwargs to merge into client.chat.completions.create() to enable
    thinking for this provider/model.  Returns {} when not applicable.

    budget_tokens=0 → thinking disabled, always returns {}.
    """
    if not budget_tokens:
        return {}

    m, host = _m(model), _host(base_url)

    # MiniMax: reasoning_split flag; no token budget exposed
    if provider == "minimax":
        return {"extra_body": {"reasoning_split": True}}

    # DeepSeek-reasoner: thinking is always on — model name IS the trigger
    if host == "api.deepseek.com" and "deepseek-reasoner" in m:
        return {}

    # DeepSeek-chat / V3.2 via DeepSeek API
    if host == "api.deepseek.com":
        return {"extra_body": {"thinking": {"type": "enabled"}}}

    # Fireworks AI: Anthropic-compatible thinking param with budget
    if host == "api.fireworks.ai":
        return {"extra_body": {"thinking": {
            "type": "enabled",
            "budget_tokens": max(budget_tokens, 1024),  # minimum enforced by Fireworks
        }}}

    # OpenRouter: unified reasoning param
    if host == "openrouter.ai":
        return {"extra_body": {"reasoning": {"max_tokens": budget_tokens}}}

    # xAI Grok-3-mini: native top-level kwarg (not extra_body)
    if host == "api.x.ai" and m.startswith("grok-3-mini"):
        effort = "high" if budget_tokens >= 8000 else "low"
        return {"reasoning_effort": effort}

    # Together AI (DeepSeek-R1): thinking always embedded in content — no param
    if host == "api.together.xyz":
        return {}

    # Do not probe an unknown server by sending a provider-specific parameter.
    return {}


def extract_thinking(
    msg,
    provider: str,
    model: str,
    base_url: str,
) -> tuple[Optional[str], str]:
    """
    Return (thinking_text, answer_text) from a chat completion message.
    thinking_text is None when no thinking is present.
    answer_text is always the clean final answer (no <think> tags).
    """
    content = msg.content or ""
    embedded = None
    if content.lstrip().startswith("<think>"):
        before, marker, after = content.lstrip()[len("<think>"):].partition("</think>")
        embedded = before.strip() or None
        content = after.strip() if marker else ""  # unfinished reasoning is never an answer

    # MiniMax: reasoning_details array  →  [{type: "reasoning.text", text: "..."}]
    if provider == "minimax":
        rd = getattr(msg, "reasoning_details", None)
        if rd:
            parts = []
            for item in rd:
                text = item.get("text", "") if isinstance(item, dict) else getattr(item, "text", "")
                if text:
                    parts.append(text)
            thinking = "\n".join(parts) or None
            return (thinking, content)
        return (embedded, content)

    # DeepSeek / Fireworks / xAI Grok-3-mini: reasoning_content field
    rc = getattr(msg, "reasoning_content", None)
    if rc:
        return (rc, content)

    # OpenRouter: reasoning string alias
    reasoning = getattr(msg, "reasoning", None)
    if reasoning:
        return (reasoning, content)

    return (embedded, content)


def should_strip_thinking_from_history(
    provider: str,
    model: str,
    base_url: str,
) -> bool:
    """Compatibility predicate for callers; durable chat history never stores reasoning."""
    return not (provider == "minimax" or _host(base_url) in ("api.deepseek.com", "openrouter.ai"))


def in_flight_reasoning(msg, provider, base_url):
    """Opaque provider fields for this tool exchange only, never durable chat history."""
    host = _host(base_url)
    if provider == "minimax" or host == "openrouter.ai":
        details = getattr(msg, "reasoning_details", None)
        if details:
            return {"reasoning_details": details}
    if host == "api.deepseek.com":
        content = getattr(msg, "reasoning_content", None)
        if isinstance(content, str):
            return {"reasoning_content": content}
    if host == "openrouter.ai":
        content = getattr(msg, "reasoning", None)
        if isinstance(content, str):
            return {"reasoning": content}
    return {}
