"""Per-session context occupancy, distinct from a job's cumulative usage budget."""

from dataclasses import dataclass, field

from model_profiles import context_window_for, usage_counts

OUTPUT_RESERVE = 20_000
AUTOCOMPACT_BUFFER = 13_000
WARNING_BUFFER = 20_000
BLOCKING_BUFFER = 3_000
MAX_CONSECUTIVE_FAILURES = 3


@dataclass
class TokenTracker:
    input_tokens: int = 0     # latest from API (not cumulative)
    output_tokens: int = 0    # cumulative sum
    compaction_failures: int = 0
    _warned: bool = field(default=False, repr=False)

    context_window: int | None = None
    output_reserve: int | None = None
    model: str | None = None

    @classmethod
    def from_config(cls, config: dict):
        return cls(context_window=config.get("context_window"), model=config.get("model"),
                   output_reserve=config.get("output_reserve", config.get("max_output_tokens")))

    def _usable(self, model):
        configured = self.model is None or self.model == model
        window = self.context_window if configured and self.context_window is not None else context_window_for(model, {})
        reserve = self.output_reserve if configured and self.output_reserve is not None else min(OUTPUT_RESERVE, window // 4)
        return max(1, window - reserve)

    def update(self, usage) -> None:
        counts = usage_counts(usage)
        if counts["input"] is not None:
            self.input_tokens = counts["input"]
        if counts["output"] is not None:
            self.output_tokens += counts["output"]

    def reset(self) -> None:
        """Call after successful compaction to reset counters."""
        self.input_tokens = 0
        self.output_tokens = 0
        self.compaction_failures = 0
        self._warned = False

    def record_failure(self) -> None:
        self.compaction_failures += 1

    @property
    def circuit_open(self) -> bool:
        """True when compaction has failed too many times — stop retrying."""
        return self.compaction_failures >= MAX_CONSECUTIVE_FAILURES

    def should_compact(self, model: str) -> bool:
        if self.circuit_open:
            return False
        limit = self._usable(model)
        return self.input_tokens > 0 and self.input_tokens >= (limit - min(AUTOCOMPACT_BUFFER, limit // 10))

    def should_warn(self, model: str) -> bool:
        if self._warned:
            return False
        limit = self._usable(model)
        return self.input_tokens > 0 and self.input_tokens >= (limit - min(WARNING_BUFFER, limit // 5))

    def is_blocking(self, model: str) -> bool:
        limit = self._usable(model)
        return self.input_tokens > 0 and self.input_tokens >= (limit - min(BLOCKING_BUFFER, limit // 50))

    def pct_used(self, model: str) -> float:
        limit = self._usable(model)
        if limit <= 0:
            return 0.0
        return round(self.input_tokens / limit * 100, 1)

    def status_line(self, model: str) -> str:
        pct = self.pct_used(model)
        left = self._usable(model) - self.input_tokens
        circuit = " [CIRCUIT OPEN — compaction disabled]" if self.circuit_open else ""
        return f"Context: {pct}% used ({self.input_tokens:,} / {self._usable(model):,} tokens, {left:,} remaining){circuit}"
