"""Reliable chat-completion client wrapping mock_llm.py (default) or a live OpenRouter endpoint.

Set environment variable LLM_MODE=live and OPENROUTER_API_KEY=<your-key> to call the live
OpenRouter endpoint via requests.post. By default (mock mode), all calls go offline to mock_llm.post.
"""
import os
import time
import warnings
import requests
import mock_llm

MODEL_NAME = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3

_client_stats = {
    "rate_limit_retries": 0,
    "length_truncations": 0,
    "last_finish_reason": None,
}


def reset_client_stats() -> None:
    """Reset client-side retry and truncation counters before an independent run."""
    _client_stats["rate_limit_retries"] = 0
    _client_stats["length_truncations"] = 0
    _client_stats["last_finish_reason"] = None


def get_client_stats() -> dict:
    """Return a copy of client-side retry and truncation counters."""
    return dict(_client_stats)


def _get_api_key(live_mode: bool) -> str:
    """Read API key from OPENROUTER_API_KEY in live mode, or return a safe mock token offline."""
    if live_mode:
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable must be set when LLM_MODE=live.")
        return api_key
    return os.getenv("OPENROUTER_API_KEY", "mock-offline-token")


def _send_post(url: str, headers: dict, payload: dict, live_mode: bool):
    """Dispatch POST request to either requests.post (live) or mock_llm.post (offline)."""
    if live_mode:
        return requests.post(url, headers=headers, json=payload, timeout=30)
    return mock_llm.post(url, headers=headers, json=payload, timeout=30)


def call_llm(
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 300,
    url: str | None = None,
    headers_override: dict | None = None,
) -> str:
    """Call the chat-completion API with exponential-backoff retry on HTTP 429 only.

    Args:
        messages: List of {"role": ..., "content": ...} message dictionaries.
        temperature: Sampling temperature (0.0 for deterministic outputs).
        max_tokens: Maximum completion tokens to request.
        url: Optional endpoint URL override (defaults to mock_llm.URL).
        headers_override: Optional header override (used mainly for testing error paths).

    Returns:
        The assistant's generated text string when status_code == 200.

    Raises:
        RuntimeError: Immediately without retrying on 400, 401, 404, or after 3 failed 429 retries.
    """
    live_mode = os.getenv("LLM_MODE", "mock").strip().lower() == "live"
    target_url = url if url is not None else mock_llm.URL
    api_key = _get_api_key(live_mode)

    headers = (
        dict(headers_override)
        if headers_override is not None
        else {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
    )
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):
        resp = _send_post(target_url, headers, payload, live_mode)

        if resp.status_code == 200:
            body = resp.json()
            choice = body["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice.get("finish_reason", "stop")
            _client_stats["last_finish_reason"] = finish_reason
            if finish_reason == "length":
                _client_stats["length_truncations"] += 1
                warnings.warn(
                    f"LLM output was truncated because max_tokens={max_tokens} was reached (finish_reason='length').",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return content

        if resp.status_code == 429:
            if attempt < MAX_RETRIES:
                _client_stats["rate_limit_retries"] += 1
                delay = BASE_DELAY * (2 ** attempt)
                time.sleep(delay)
                continue
            raise RuntimeError("Rate limit (HTTP 429) persisted after maximum retries.")

        # Do not retry client/endpoint errors such as 400, 401, or 404
        try:
            err_detail = resp.json().get("error", {}).get("message", resp.text)
        except Exception:
            err_detail = getattr(resp, "text", str(resp.status_code))
        raise RuntimeError(f"LLM API request failed with HTTP {resp.status_code}: {err_detail}")

    raise RuntimeError("Unexpected exit from call_llm retry loop.")
