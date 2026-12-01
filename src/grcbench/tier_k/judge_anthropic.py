"""Claude as an exploratory Tier-K judge, through the Anthropic SDK (the `anthropic` backend of judge_explore).

One judge request (judge_prompt.build_messages: [system, user]) becomes one Messages API request:
  * the system message is the system prompt, marked for prompt caching: it is the same for every answer,
    so the requests after the first read it from the cache;
  * the user message is the one user turn; nothing is prefilled;
  * max_tokens is JUDGE_REQUEST's 16,384 (thinking counts toward it);
  * no temperature, top_p, seed or response_format: Claude Opus 5.5 and Sonnet 5.5 refuse sampling
    settings and take no seed, so the pre-registered request settings cannot be sent (settings() records
    what is sent instead);
  * effort sets the thinking depth (output_config.effort). `thinking` is sent only when given, e.g.
    {"type": "between_tools"} turns thinking off on Claude Sonnet 5.5; Claude Opus 5.5 cannot turn it off;
  * no refusal fallback to another model: every decision in a judge's record comes from that judge, so a
    refusal is a malformed reply (asked again, then judge_failed).
The reply's text blocks are the verdict text; stop_reason max_tokens is reported as "length" (a cut reply)
and refusal as "refusal". A request the API rejects as such (a bad key, model or parameter) raises
JudgeConfigError, which stops the run; any other API failure raises run.ChatError (sent again). The SDK
itself retries rate limits and server errors first.

cost_usd estimates a request's cost from the usage the API reports and PRICES (list prices per million
tokens; cache writes at 1.25 times the input price, the 5-minute cache; batches at half price). The
account's bill is the authority.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping

from grcbench.tier_k import judge_prompt as jp
from grcbench.tier_k import run as krun

try:                                    # the SDK is in GRC-Agent's environment; tests use stand-in clients
    import anthropic as _sdk
    _CONFIG_ERRORS: tuple[type[BaseException], ...] = (_sdk.BadRequestError, _sdk.AuthenticationError,
                                                       _sdk.PermissionDeniedError, _sdk.NotFoundError)
    _API_ERRORS: tuple[type[BaseException], ...] = (_sdk.APIStatusError, _sdk.APIConnectionError)
except ImportError:                     # pragma: no cover - only without the SDK
    _sdk = None
    _CONFIG_ERRORS = ()
    _API_ERRORS = ()

# USD per million tokens: input, output, cache read (claude-api model table, cached 3 Nov 2026)
PRICES: dict[str, dict[str, float]] = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01},
    "claude-fable-5-2": {"input": 8.00, "output": 40.00, "cache_read": 0.20},
}
CACHE_WRITE = 1.25                      # the 5-minute cache: writes cost 1.25 times the input price
BATCH_DISCOUNT = 0.5
USAGE_KEYS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "refusal": "refusal"}
PRIOR_OUTPUT_TOKENS = 2000              # the budget's guess per request before any reply has been seen


class JudgeConfigError(RuntimeError):
    """The API rejects the request itself (a bad key, model or parameter): every request would fail."""


def cost_usd(usage: Mapping[str, Any], model: str, *, batch: bool = False) -> float | None:
    """The estimated cost of one request; None for a model without a price in PRICES."""
    p = PRICES.get(model)
    if p is None:
        return None
    u = {k: float(usage.get(k) or 0) for k in USAGE_KEYS}
    usd = (u["input_tokens"] * p["input"] + u["output_tokens"] * p["output"]
           + u["cache_creation_input_tokens"] * p["input"] * CACHE_WRITE
           + u["cache_read_input_tokens"] * p["cache_read"]) / 1e6
    return usd * (BATCH_DISCOUNT if batch else 1.0)


def prior_cost_usd(messages: list[dict[str, str]], model: str, *, batch: bool = False) -> float | None:
    """A cautious cost guess for a request not sent yet: about 3 characters per token, nothing cached."""
    chars = sum(len(m["content"]) for m in messages)
    return cost_usd({"input_tokens": chars / 3, "output_tokens": PRIOR_OUTPUT_TOKENS}, model, batch=batch)


def reply(msg: Any, model: str, *, batch: bool, seconds: float | None = None) -> dict[str, Any]:
    """One Messages API reply as the judge runner reads it."""
    usage = {k: int(getattr(msg.usage, k, 0) or 0) for k in USAGE_KEYS}
    details = getattr(msg, "stop_details", None)
    return {"text": "".join(b.text for b in msg.content if getattr(b, "type", None) == "text"),
            "finish_reason": FINISH.get(msg.stop_reason, msg.stop_reason), "usage": usage, "seconds": seconds,
            "request_id": getattr(msg, "_request_id", None), "served_by": getattr(msg, "model", None),
            "refusal_category": getattr(details, "category", None) if details is not None else None,
            "cost_usd": cost_usd(usage, model, batch=batch)}


@dataclass
class Claude:
    """A Claude judge: model, effort, optional thinking setting and an Anthropic client (or a stand-in)."""

    model: str
    effort: str | None = "low"
    thinking: dict[str, Any] | None = None
    client: Any = None
    timeout: float = 1800.0

    @property
    def priced(self) -> bool:
        return self.model in PRICES

    def settings(self) -> dict[str, Any]:
        return {"effort": self.effort, "thinking": self.thinking, "max_tokens": jp.JUDGE_REQUEST["max_tokens"],
                "prompt_cache": "system prompt, 5-minute cache", "fallbacks": "none",
                "not_sent": "temperature, top_p, seed and response_format (the API takes no sampling settings "
                            "or seed for this model)"}

    def params(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        if [m.get("role") for m in messages] != ["system", "user"]:
            raise ValueError("a judge request is [system, user] (judge_prompt.build_messages)")
        p: dict[str, Any] = {
            "model": self.model, "max_tokens": jp.JUDGE_REQUEST["max_tokens"],
            "system": [{"type": "text", "text": messages[0]["content"], "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": messages[1]["content"]}]}
        if self.effort:
            p["output_config"] = {"effort": self.effort}
        if self.thinking:
            p["thinking"] = dict(self.thinking)
        return p

    def send(self, messages: list[dict[str, str]], attempt: int) -> dict[str, Any]:
        """One live request (the attempt index is not sent: there is no seed)."""
        t0 = time.monotonic()
        try:
            msg = self.client.messages.create(**self.params(messages), timeout=self.timeout)
        except _CONFIG_ERRORS as exc:
            raise JudgeConfigError(f"{type(exc).__name__}: {exc}") from None
        except _API_ERRORS as exc:
            raise krun.ChatError(f"{type(exc).__name__}: {exc}") from None
        return reply(msg, self.model, batch=False, seconds=round(time.monotonic() - t0, 3))

    # ---------------------------------------------------------------- Message Batches ------------------

    def submit(self, requests: list[tuple[str, list[dict[str, str]]]]) -> str:
        """Send one batch of (custom id, messages); returns the batch id."""
        try:
            batch = self.client.messages.batches.create(
                requests=[{"custom_id": cid, "params": self.params(m)} for cid, m in requests])
        except _CONFIG_ERRORS as exc:
            raise JudgeConfigError(f"{type(exc).__name__}: {exc}") from None
        except _API_ERRORS as exc:
            raise krun.ChatError(f"{type(exc).__name__}: {exc}") from None
        return batch.id

    def batch_status(self, batch_id: str) -> tuple[str, dict[str, int]]:
        try:
            b = self.client.messages.batches.retrieve(batch_id)
        except _API_ERRORS as exc:
            raise krun.ChatError(f"{type(exc).__name__}: {exc}") from None
        counts = getattr(b, "request_counts", None)
        return b.processing_status, {k: int(getattr(counts, k, 0) or 0)
                                     for k in ("processing", "succeeded", "errored", "canceled", "expired")}

    def batch_results(self, batch_id: str) -> dict[str, dict[str, Any]]:
        """custom id -> a reply, or {"error", "config"} for a request that did not succeed ("config": the API
        rejected the request itself)."""
        out: dict[str, dict[str, Any]] = {}
        try:
            for r in self.client.messages.batches.results(batch_id):
                res = r.result
                if res.type == "succeeded":
                    out[r.custom_id] = reply(res.message, self.model, batch=True)
                    continue
                err = getattr(res, "error", None)
                kind = getattr(getattr(err, "error", None), "type", None) or getattr(err, "type", None)
                out[r.custom_id] = {"error": f"{res.type}" + (f": {kind}" if kind else ""),
                                    "config": bool(kind and "invalid_request" in str(kind))}
        except _API_ERRORS as exc:
            raise krun.ChatError(f"{type(exc).__name__}: {exc}") from None
        return out
