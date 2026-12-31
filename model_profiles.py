"""Local model routing and job admission. Neither reads credentials from the network."""

from copy import deepcopy
from threading import Lock
from time import monotonic


CONTEXT_WINDOWS: dict[str, int] = {
    "claude-opus-4-6": 200_000,
    "claude-sonnet-4-6": 200_000,
    "claude-haiku-4-5-20251001": 200_000,
    "claude-haiku-4-5": 200_000,
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4-turbo": 128_000,
    "o1": 200_000,
    "o3-mini": 200_000,
}
DEFAULT_CONTEXT_WINDOW = 200_000  # legacy installations without profiles
UNKNOWN_PROFILE_WINDOW = 8192    # conservative planning budget, not a model spec


def _get_window(model: str, fallback: int = DEFAULT_CONTEXT_WINDOW) -> int:
    """Return raw context window for this model (before reserve deduction)."""
    normalized = model.lower()
    for key, size in CONTEXT_WINDOWS.items():
        if normalized == key or normalized.startswith(key + "-"):
            return size
    return fallback


def context_window_for(model: str, config: dict) -> int:
    return config.get("context_window", _get_window(model))


def _field(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _count(obj, name):
    value = _field(obj, name)
    return value if type(value) is int and value >= 0 else None


def usage_counts(usage) -> dict:
    """Normalize SDK objects or dicts, retaining absence rather than guessing zero.

    Anthropic supplies disjoint input/cache-read/cache-write counts. OpenAI's
    prompt/input count already includes cached tokens; its cache field is a subset.
    An explicit total (if present) takes precedence over inferred totals.
    """
    inp, out = _count(usage, "input_tokens"), _count(usage, "output_tokens")
    if inp is None:
        inp = _count(usage, "prompt_tokens")
    if out is None:
        out = _count(usage, "completion_tokens")
    read = _count(usage, "cache_read_input_tokens")
    write = _count(usage, "cache_creation_input_tokens")
    if inp is not None:
        inp += (read or 0) + (write or 0)
    if read is None:
        details = _field(usage, "prompt_tokens_details") or _field(usage, "input_tokens_details")
        read = _count(details, "cached_tokens")
    total = _count(usage, "total_tokens")
    if total is None and inp is not None and out is not None:
        total = inp + out
    return {"input": inp, "output": out, "cache_read": read, "cache_write": write, "total": total}


_CAPABILITIES = {"tools", "thinking", "prompt_caching", "reasoning_effort"}
_LIMITS = {"max_model_calls", "max_tool_calls", "max_wall_seconds", "max_total_tokens"}
_PROFILE_FIELDS = {
    "provider", "model", "use_responses_api", "thinking_budget", "reasoning_effort",
    "context_window", "output_reserve", "max_output_tokens", "capabilities", "job_limits",
}


def _mapping(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _limits(value):
    limits = _mapping(value, "job_limits")
    if limits.keys() - _LIMITS:
        raise ValueError("Unrecognized job limit")
    for key, n in limits.items():
        _integer(n, key)
    return dict(limits)


def resolve_profile(config: dict, optional_name: str | None = None) -> dict:
    """Resolve a local alias. Result contains private client settings; never log it.

    Profiles describe models, not endpoints, keys, permissions or workspaces.
    No profile is required for an existing single-model installation.
    """
    resolved = deepcopy(config)
    profiles = _mapping(resolved.pop("model_profiles", {}), "model_profiles")
    default = resolved.pop("default_profile", None)
    name = optional_name if optional_name is not None else default
    if name is not None:
        if not isinstance(name, str) or not name or name not in profiles:
            raise ValueError("Unknown model profile")
        overlay = _mapping(profiles[name], "model profile")
        if overlay.keys() - _PROFILE_FIELDS:
            raise ValueError("Unrecognized or private field in model profile")
        if "provider" in overlay and overlay["provider"] not in ("minimax", "anthropic", "openai"):
            raise ValueError("Unknown profile provider (use openai for OpenAI-compatible clients)")
        if "provider" in overlay and overlay["provider"] != resolved.get("provider", "anthropic"):
            if not overlay.get("model"):
                raise ValueError("A profile changing provider must specify its model")
            # Never reuse a different provider's endpoint or helper models.
            for key in ("openai_base_url", "fallback_model", "compaction_model", "dream_model",
                        "use_responses_api", "thinking_budget", "reasoning_effort", "capabilities"):
                resolved.pop(key, None)
            resolved["fallback_model"] = resolved["compaction_model"] = resolved["dream_model"] = overlay["model"]
        if "model" in overlay and overlay["model"] != config.get("model"):
            # Context size and opt-in reasoning dialect belong to a specific model.
            for key in ("context_window", "output_reserve", "max_output_tokens", "capabilities", "reasoning_effort"):
                resolved.pop(key, None)
        for key, value in overlay.items():
            if key in ("capabilities", "job_limits"):
                value = {**_mapping(resolved.get(key, {}), key), **_mapping(value, key)}
            resolved[key] = value

    for key in ("model", "provider"):
        if key in resolved and (not isinstance(resolved[key], str) or not resolved[key].strip()):
            raise ValueError(f"{key} must be a nonempty string")
    if name is not None and "context_window" not in resolved:
        resolved["context_window"] = _get_window(resolved.get("model", ""), UNKNOWN_PROFILE_WINDOW)
    caps = _mapping(resolved.get("capabilities", {}), "capabilities")
    if caps.keys() - _CAPABILITIES or any(type(v) is not bool for v in caps.values()):
        raise ValueError("Unrecognized or non-boolean model capability")
    _limits(resolved.get("job_limits", {}))
    for key in ("context_window", "output_reserve", "max_output_tokens", "thinking_budget"):
        if key in resolved:
            _integer(resolved[key], key, 0 if key in ("thinking_budget", "output_reserve") else 1)
    window = context_window_for(resolved.get("model", ""), resolved)
    if resolved.get("output_reserve", 0) >= window or resolved.get("max_output_tokens", 0) >= window:
        raise ValueError("Output budget must leave room for input in context_window")
    if ("output_reserve" in resolved and
            resolved.get("max_output_tokens", 0) > resolved["output_reserve"]):
        raise ValueError("max_output_tokens exceeds output_reserve")
    if "use_responses_api" in resolved and type(resolved["use_responses_api"]) is not bool:
        raise ValueError("use_responses_api must be a boolean")
    provider = resolved.get("provider", "anthropic")
    if resolved.get("use_responses_api") and provider in ("anthropic", "minimax"):
        raise ValueError("Responses requires an OpenAI-compatible provider")
    effort = resolved.get("reasoning_effort")
    if effort is not None:
        if not isinstance(effort, str) or effort not in ("minimal", "low", "medium", "high", "xhigh"):
            raise ValueError("Invalid reasoning_effort")
        if not caps.get("reasoning_effort") or caps.get("thinking") is False or provider in ("anthropic", "minimax"):
            raise ValueError("reasoning_effort requires explicit support from an OpenAI-compatible model")
    if provider == "anthropic" and ("output_reserve" in resolved or "context_window" in resolved):
        # Messages requires max_tokens even when the caller did not set a cap.
        reserve = resolved.get("output_reserve", min(20_000, window // 4))
        if reserve < 1:
            raise ValueError("Anthropic output_reserve must leave room for an answer")
        default = max(8192, (resolved.get("thinking_budget", 0) if caps.get("thinking", True) else 0) + 4096)
        resolved.setdefault("max_output_tokens", min(default, reserve))
    if provider == "anthropic" and caps.get("thinking", True) and resolved.get("thinking_budget"):
        budget = resolved["thinking_budget"]
        if budget < 1024 or ("max_output_tokens" in resolved and budget >= resolved["max_output_tokens"]):
            raise ValueError("Anthropic thinking needs at least 1024 tokens and room for an answer")
    return resolved


def responses_kwargs(config: dict, model: str | None = None) -> dict:
    """Only opt in to model-specific parameters for the configured model, not fallbacks."""
    if model is not None and model != config.get("model"):
        return {}
    kwargs = {}
    if config.get("max_output_tokens"):
        kwargs["max_output_tokens"] = config["max_output_tokens"]
    if config.get("reasoning_effort") and config.get("capabilities", {}).get("reasoning_effort"):
        kwargs["reasoning"] = {"effort": config["reasoning_effort"]}
    return kwargs


class BudgetExceeded(RuntimeError):
    """A local job limit was reached. Retrying the same operation will not help."""


class RunBudget:
    """Share one meter among a job's workers. Time/token limits are admission limits.

    Model calls count logical SDK calls, not transport retries. Usage arrives after
    a response: concurrent calls can overshoot a token limit. This is not an invoice.
    """
    def __init__(self, limits, *, clock=monotonic):
        self.limits = _limits(limits)
        self._clock = clock
        self._started = clock()
        self._lock = Lock()
        self._models = self._tools = self._tokens = self._reports = 0
        self._missing_usage = False

    @classmethod
    def from_config(cls, config, *, clock=monotonic):
        return cls(config.get("job_limits", {}), clock=clock)

    def _check(self):
        if ("max_wall_seconds" in self.limits and
                self._clock() - self._started >= self.limits["max_wall_seconds"]):
            raise BudgetExceeded("Job wall-time limit reached")
        if "max_total_tokens" in self.limits:
            if self._missing_usage:
                raise BudgetExceeded("Provider omitted usage; cannot enforce token limit")
            if self._tokens >= self.limits["max_total_tokens"]:
                raise BudgetExceeded("Job's reported token limit reached")

    def check(self):
        with self._lock:
            self._check()

    def before_model_call(self):
        with self._lock:
            self._check()
            if "max_model_calls" in self.limits and self._models >= self.limits["max_model_calls"]:
                raise BudgetExceeded("Job model-call limit reached")
            self._models += 1

    def before_tool_call(self):
        with self._lock:
            self._check()
            if "max_tool_calls" in self.limits and self._tools >= self.limits["max_tool_calls"]:
                raise BudgetExceeded("Job tool-call limit reached")
            self._tools += 1

    def record_usage(self, usage):
        counts = usage_counts(usage)
        with self._lock:
            if counts["total"] is None:
                self._missing_usage = True
                if "max_total_tokens" in self.limits:
                    raise BudgetExceeded("Provider omitted usage; cannot enforce token limit")
            else:
                self._reports += 1
                self._tokens += counts["total"]
                if "max_total_tokens" in self.limits and self._tokens > self.limits["max_total_tokens"]:
                    raise BudgetExceeded("Job's reported token limit exceeded")

    def snapshot(self):
        with self._lock:
            return {
                "model_calls": self._models, "tool_calls": self._tools,
                "reported_tokens": self._tokens, "usage_reports": self._reports,
                "elapsed_seconds": round(self._clock() - self._started, 3),
            }
