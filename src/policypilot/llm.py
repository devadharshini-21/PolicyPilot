"""LLM wrapper for PolicyPilot: Groq primary/fallback with Gemini backup & streaming."""

from collections.abc import Callable, Iterator
import logging
import os
import re
import time

from google import genai
from google.genai import types
from groq import Groq

from policypilot.config import settings

logger = logging.getLogger(__name__)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)

# Short cooldown (seconds) when a model hits its daily (RPD) limit so we don't waste
# seconds retrying a known-exhausted model on every request.
_RPD_COOLDOWN_UNTIL: dict[str, float] = {}
_RPD_COOLDOWN_SECONDS = 600.0


def _is_daily_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "requests per day" in msg or "(rpd)" in msg


def _is_non_retryable(exc: Exception) -> bool:
    name = type(exc).__name__
    if name in {"AuthenticationError", "NotFoundError", "BadRequestError", "PermissionDeniedError"}:
        return True
    return _is_daily_limit_error(exc)


def _call_with_retry(fn: Callable[[], str], retries: int = 1, delay_s: float = 1.5) -> str:
    """Retry transient provider errors once after a brief backoff."""
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_err = exc
            if _is_non_retryable(exc) or attempt >= retries:
                raise
            time.sleep(delay_s)
    assert last_err is not None
    raise last_err


def _groq_api_key() -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_key_here":
        raise RuntimeError("GROQ_API_KEY is missing or unset.")
    return api_key


def _gemini_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_key_here":
        raise RuntimeError("GEMINI_API_KEY is missing or unset.")
    return api_key


def _groq_model_candidates() -> list[str]:
    now = time.monotonic()
    candidates: list[str] = []
    for m in (settings.groq_model, settings.groq_fallback_model):
        if not m or m in candidates:
            continue
        if _RPD_COOLDOWN_UNTIL.get(m, 0.0) > now:
            continue
        candidates.append(m)
    return candidates


def _call_groq_model(model: str, system_prompt: str, user_prompt: str) -> str:
    """Call a specific Groq chat model and return non-empty cleaned text."""
    client = Groq(api_key=_groq_api_key(), timeout=settings.llm_timeout_s)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )
    content = (response.choices[0].message.content or "").strip()
    content = THINK_BLOCK_RE.sub("", content).strip()
    if not content:
        raise RuntimeError(f"Groq ({model}) returned an empty response.")
    return content


def _call_groq(system_prompt: str, user_prompt: str) -> tuple[str, str]:
    """Try primary Groq model, then fallback Groq model before Gemini."""
    candidates = _groq_model_candidates()
    if not candidates:
        raise RuntimeError("All Groq models are currently in RPD cooldown.")

    last_err: Exception | None = None
    for model in candidates:
        try:
            text = _call_with_retry(
                lambda m=model: _call_groq_model(m, system_prompt, user_prompt)
            )
            return text, f"groq:{model}"
        except Exception as exc:
            last_err = exc
            if _is_daily_limit_error(exc):
                _RPD_COOLDOWN_UNTIL[model] = time.monotonic() + _RPD_COOLDOWN_SECONDS
            logger.warning("Groq %s failed (%s).", model, type(exc).__name__)
    assert last_err is not None
    raise last_err


def _call_gemini(system_prompt: str, user_prompt: str) -> tuple[str, str]:
    """Call Gemini generate_content as a backup and return (text, provider_label)."""
    client = genai.Client(
        api_key=_gemini_api_key(),
        http_options=types.HttpOptions(timeout=int(settings.llm_timeout_s * 1000)),
    )
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=settings.llm_temperature,
            max_output_tokens=settings.llm_max_tokens,
        ),
    )
    content = (response.text or "").strip()
    if not content:
        raise RuntimeError("Gemini returned an empty response.")
    return content, f"gemini:{settings.gemini_model}"


def generate_answer_with_meta(system_prompt: str, user_prompt: str) -> tuple[str, str]:
    """Generate an answer and return (answer_text, provider_model_label)."""
    try:
        return _call_groq(system_prompt, user_prompt)
    except Exception as groq_err:
        logger.warning("Groq failed (%s); falling back to Gemini.", type(groq_err).__name__)
        try:
            return _call_with_retry(lambda: _call_gemini(system_prompt, user_prompt))
        except Exception as gemini_err:
            raise RuntimeError(
                f"Both LLM providers failed: Groq={type(groq_err).__name__}, "
                f"Gemini={type(gemini_err).__name__}"
            ) from gemini_err


def generate_answer(system_prompt: str, user_prompt: str) -> str:
    """Generate an answer using Groq first, falling back to Gemini on error."""
    text, _ = generate_answer_with_meta(system_prompt, user_prompt)
    return text


def _stream_groq_model(model: str, system_prompt: str, user_prompt: str) -> Iterator[str]:
    """Stream tokens from Groq chat completions, filtering out <think> blocks."""
    client = Groq(api_key=_groq_api_key(), timeout=settings.llm_timeout_s)
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        stream=True,
    )
    in_think = False
    pending = ""
    emitted = False

    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if not delta:
            continue
        pending += delta
        while pending:
            if not in_think:
                start_idx = pending.find("<think>")
                if start_idx == -1:
                    # Hold back partial "<think" prefix if present at end of buffer.
                    safe_end = len(pending)
                    for i in range(1, min(len("<think>"), len(pending)) + 1):
                        if "<think>".startswith(pending[-i:]):
                            safe_end = len(pending) - i
                            break
                    out = pending[:safe_end]
                    if out:
                        emitted = True
                        yield out
                    pending = pending[safe_end:]
                    break
                if start_idx > 0:
                    emitted = True
                    yield pending[:start_idx]
                pending = pending[start_idx + len("<think>") :]
                in_think = True
            else:
                end_idx = pending.find("</think>")
                if end_idx == -1:
                    pending = pending[-len("</think>") :]
                    break
                pending = pending[end_idx + len("</think>") :].lstrip()
                in_think = False

    if not in_think and pending:
        emitted = True
        yield pending
    if not emitted:
        raise RuntimeError(f"Groq ({model}) stream produced no visible tokens.")


def stream_answer(system_prompt: str, user_prompt: str) -> tuple[Iterator[str], str]:
    """Return (token_iterator, provider_model_label) with fallback to non-streaming."""
    for model in _groq_model_candidates():
        try:
            gen = _stream_groq_model(model, system_prompt, user_prompt)
            first = next(gen)

            def _chained(first_tok: str = first, rest: Iterator[str] = gen) -> Iterator[str]:
                yield first_tok
                yield from rest

            return _chained(), f"groq:{model}"
        except Exception as exc:
            if _is_daily_limit_error(exc):
                _RPD_COOLDOWN_UNTIL[model] = time.monotonic() + _RPD_COOLDOWN_SECONDS
            logger.warning("Groq stream %s failed (%s).", model, type(exc).__name__)

    text, provider = _call_with_retry(lambda: _call_gemini(system_prompt, user_prompt))
    return iter([text]), provider
