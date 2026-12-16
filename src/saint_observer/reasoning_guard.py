"""Reasoning-context tracker and overflow guard for saint_observer.

Provides a clean-room implementation of a reasoning-context budget manager
inspired by the ideas in Atomic Chat. Tracks token usage across prompt,
reasoning, and answer phases, warns before overflow, and suggests thinking
budgets. All network-capable functions accept an injectable opener callable
so that tests never touch the network.

Delete-nothing rule (verbatim): "nothing under the project directories and
nothing derived from measurements is ever deleted, and self-created scratch
is not deleted either. Leave it in place and let /tmp reap itself on reboot.
The rule stays absolute with zero cleanup actions."
"""

import math
import urllib.request

REASONING_GUARD_OS_FEATURES = ("hard_memory_cap",)

REASONING_GUARD_LAY = {
    "what": (
        "A reasoning-context tracker that monitors token usage across "
        "prompt, reasoning, and answer phases to prevent context overflow "
        "during local inference sessions."
    ),
    "pros": (
        "Prevents silent truncation of answers when reasoning consumes too "
        "much context; gives operators early warning before overflow; "
        "provides actionable budget suggestions for thinking models."
    ),
    "cons": (
        "Token estimates are approximate (len/4 heuristic); does not "
        "account for tokenizer-specific quirks; requires manual integration "
        "into inference pipelines."
    ),
    "who": (
        "Operators running local LLM inference with reasoning-capable models "
        "who need to manage context windows across prompt, chain-of-thought, "
        "and answer phases."
    ),
}


def estimate_tokens(text):
    """Estimate token count from text using len/4 ceiling heuristic.

    Args:
        text: The input string to estimate tokens for.

    Returns:
        Estimated token count as an integer (ceiling of len/4).

    Raises:
        ValueError: If text is not a string.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string, got " + type(text).__name__)
    return math.ceil(len(text) / 4)


def split_reasoning(text):
    """Split text containing ... content from the answer portion.

    Looks for a closing tag. If no closing tag is found, the entire
    text is treated as reasoning with an empty answer.

    Args:
        text: The raw text potentially containing reasoning blocks.

    Returns:
        A tuple of (reasoning, answer) where both are stripped strings.

    Raises:
        ValueError: If text is not a string.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string, got " + type(text).__name__)
    open_tag = "<think>"
    close_tag = "</think>"
    open_idx = text.find(open_tag)
    if open_idx == -1:
        return ("", text.strip())
    after_open = open_idx + len(open_tag)
    close_idx = text.find(close_tag, after_open)
    if close_idx == -1:
        # No closing tag found: everything after open tag is reasoning
        reasoning = text[after_open:]
        return (reasoning.strip(), "")
    reasoning = text[after_open:close_idx]
    answer = text[close_idx + len(close_tag):]
    return (reasoning.strip(), answer.strip())


def kv_bytes_per_token(n_layers_attn, n_kv_heads, head_dim, cache_type):
    """Calculate KV-cache bytes per token for a given model configuration.

    Args:
        n_layers_attn: Number of attention layers (positive integer).
        n_kv_heads: Number of key-value heads (positive integer).
        head_dim: Dimension per head (positive integer).
        cache_type: One of "f16", "q8_0", "q4_0".

    Returns:
        Bytes per token as a float.

    Raises:
        ValueError: If any argument is invalid.
    """
    if not isinstance(n_layers_attn, int) or n_layers_attn <= 0:
        raise ValueError("n_layers_attn must be a positive integer")
    if not isinstance(n_kv_heads, int) or n_kv_heads <= 0:
        raise ValueError("n_kv_heads must be a positive integer")
    if not isinstance(head_dim, int) or head_dim <= 0:
        raise ValueError("head_dim must be a positive integer")
    if cache_type == "f16":
        bytes_per_element = 2.0
    elif cache_type == "q8_0":
        bytes_per_element = 34.0 / 32.0
    elif cache_type == "q4_0":
        bytes_per_element = 18.0 / 32.0
    else:
        raise ValueError(
            "cache_type must be one of 'f16', 'q8_0', 'q4_0', got "
            + repr(cache_type)
        )
    # Each token stores K and V for each layer, each head, each dim element
    return n_layers_attn * n_kv_heads * head_dim * 2 * bytes_per_element


def suggest_thinking_budget(n_ctx, prompt_tokens, answer_reserve):
    """Suggest the maximum token budget available for reasoning/thinking.

    Args:
        n_ctx: Total context window size (positive integer).
        prompt_tokens: Tokens consumed by the prompt (non-negative integer).
        answer_reserve: Tokens to reserve for the answer (non-negative integer).

    Returns:
        Maximum tokens available for reasoning (>= 0).

    Raises:
        ValueError: If any argument is invalid.
    """
    if not isinstance(n_ctx, int) or n_ctx <= 0:
        raise ValueError("n_ctx must be a positive integer")
    if not isinstance(prompt_tokens, int) or prompt_tokens < 0:
        raise ValueError("prompt_tokens must be a non-negative integer")
    if not isinstance(answer_reserve, int) or answer_reserve < 0:
        raise ValueError("answer_reserve must be a non-negative integer")
    budget = n_ctx - prompt_tokens - answer_reserve
    return max(0, budget)


def os_explanation(sensor):
    """Plain-language OS note for the reasoning guard, or the exact unknown sentence.

    The guard is arithmetic on the token counts the caller passes in, so it
    behaves the same on Linux, Windows and macOS; nothing is claimed about a
    real Windows or macOS test because nothing OS specific is exercised.
    """
    from . import oslayer
    os_name = (sensor or {}).get("os", "unknown")
    if os_name == "unknown":
        return "OS notes: " + oslayer.UNKNOWN_PHRASE
    return (
        "OS notes: %s The reasoning guard is arithmetic on the token "
        "counts you pass in, so it behaves the same on Linux, Windows and macOS and "
        "the OS does not change the answer. It can only warn; it never truncates a "
        "request or changes an engine setting." % oslayer.detected_os_phrase(sensor)
    )


def render_text(check_result):
    """Render a check result dict into a human-readable status string.

    Args:
        check_result: A dict with keys "level", "remaining", "message".

    Returns:
        A formatted string describing the status.

    Raises:
        ValueError: If check_result is not a dict or missing required keys.
    """
    if not isinstance(check_result, dict):
        raise ValueError("check_result must be a dict")
    required_keys = {"level", "remaining", "message"}
    missing = required_keys - set(check_result.keys())
    if missing:
        raise ValueError("check_result missing keys: " + ", ".join(sorted(missing)))
    level = check_result["level"]
    remaining = check_result["remaining"]
    message = check_result["message"]
    icon_map = {"ok": "[OK]", "warn": "[WARN]", "overflow": "[OVERFLOW]"}
    icon = icon_map.get(level, "[UNKNOWN]")
    return icon + " remaining=" + str(remaining) + " | " + message


def fetch_model_info(url, opener=None):
    """Fetch model information from a URL (network call, injectable).

    Args:
        url: The URL to fetch from.
        opener: An optional callable that takes a URL string and returns
            a response-like object with a .read() method. If None, uses
            urllib.request.urlopen.

    Returns:
        The decoded response body as a string.

    Raises:
        ValueError: If url is not a non-empty string.
    """
    if not isinstance(url, str) or not url:
        raise ValueError("url must be a non-empty string")
    if opener is None:
        opener = urllib.request.urlopen
    response = opener(url)
    raw = response.read()
    if isinstance(raw, bytes):
        return raw.decode("utf-8")
    return raw


class ReasoningTracker:
    """Tracks token usage across prompt, reasoning, and answer phases.

    Args:
        n_ctx: Total context window size (positive integer).
        warn_fraction: Fraction of n_ctx at which to warn (0 < x <= 1).
        reserve_answer_tokens: Tokens to reserve for the answer phase.

    Raises:
        ValueError: If any argument is invalid.
    """

    def __init__(self, n_ctx, warn_fraction=0.85, reserve_answer_tokens=512):
        if not isinstance(n_ctx, int) or n_ctx <= 0:
            raise ValueError("n_ctx must be a positive integer")
        if not isinstance(warn_fraction, (int, float)) or warn_fraction <= 0 or warn_fraction > 1:
            raise ValueError("warn_fraction must be in range (0, 1]")
        if not isinstance(reserve_answer_tokens, int) or reserve_answer_tokens < 0:
            raise ValueError("reserve_answer_tokens must be a non-negative integer")
        self._n_ctx = n_ctx
        self._warn_fraction = warn_fraction
        self._reserve_answer_tokens = reserve_answer_tokens
        self._prompt_tokens = 0
        self._reasoning_tokens = 0
        self._answer_tokens = 0

    @property
    def n_ctx(self):
        """Total context window size."""
        return self._n_ctx

    @property
    def warn_fraction(self):
        """Fraction threshold for warning."""
        return self._warn_fraction

    @property
    def reserve_answer_tokens(self):
        """Tokens reserved for the answer phase."""
        return self._reserve_answer_tokens

    @property
    def used(self):
        """Total tokens used across all phases."""
        return self._prompt_tokens + self._reasoning_tokens + self._answer_tokens

    @property
    def remaining(self):
        """Tokens remaining before overflow."""
        return self._n_ctx - self.used

    @property
    def reasoning_share(self):
        """Fraction of used tokens that are reasoning tokens.

        Returns 0.0 if no tokens have been used.
        """
        if self.used == 0:
            return 0.0
        return self._reasoning_tokens / self.used

    def add_prompt(self, n):
        """Add tokens consumed by the prompt phase.

        Args:
            n: Number of tokens (non-negative integer).

        Raises:
            ValueError: If n is not a non-negative integer.
        """
        if not isinstance(n, int) or n < 0:
            raise ValueError("n must be a non-negative integer")
        self._prompt_tokens += n

    def add_reasoning(self, n):
        """Add tokens consumed by the reasoning phase.

        Args:
            n: Number of tokens (non-negative integer).

        Raises:
            ValueError: If n is not a non-negative integer.
        """
        if not isinstance(n, int) or n < 0:
            raise ValueError("n must be a non-negative integer")
        self._reasoning_tokens += n

    def add_answer(self, n):
        """Add tokens consumed by the answer phase.

        Args:
            n: Number of tokens (non-negative integer).

        Raises:
            ValueError: If n is not a non-negative integer.
        """
        if not isinstance(n, int) or n < 0:
            raise ValueError("n must be a non-negative integer")
        self._answer_tokens += n

    def check(self):
        """Check current context usage and return status.

        Returns:
            A dict with keys:
                - "level": "ok", "warn", or "overflow"
                - "remaining": tokens remaining (can be negative)
                - "message": human-readable status message
        """
        used = self.used
        remaining = self._n_ctx - used
        warn_threshold = self._warn_fraction * self._n_ctx

        if used >= self._n_ctx:
            level = "overflow"
            message = (
                "Context overflow: used " + str(used) + " of " + str(self._n_ctx)
                + " tokens. Reasoning will be truncated."
            )
        elif used >= warn_threshold or remaining < self._reserve_answer_tokens:
            level = "warn"
            message = (
                "Approaching context limit: used " + str(used) + " of "
                + str(self._n_ctx) + " tokens, " + str(remaining)
                + " remaining. Reserve is " + str(self._reserve_answer_tokens) + "."
            )
        else:
            level = "ok"
            message = (
                "Context usage healthy: " + str(used) + " of "
                + str(self._n_ctx) + " tokens used."
            )

        return {
            "level": level,
            "remaining": remaining,
            "message": message,
        }
