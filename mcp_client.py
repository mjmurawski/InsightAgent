"""
MCP client wrappers for InsightAgent.

Provides search (Serper.dev Google Search API), web scraping (Firecrawl),
observability (Langfuse), audio synthesis (Gemini 2.5 Flash TTS), and
messaging (Telegram Bot API, WhatsApp Meta Cloud API) interfaces.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import time
import wave
from typing import Any

import requests
from dotenv import load_dotenv
from firecrawl import V1FirecrawlApp
from langfuse import Langfuse
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

load_dotenv()

logger = logging.getLogger(__name__)

SERPER_API_KEY: str = os.getenv("SERPER_API_KEY", "")
FIRECRAWL_API_KEY: str = os.getenv("FIRECRAWL_API_KEY", "")
SLACK_WEBHOOK_URL: str = os.getenv("SLACK_WEBHOOK_URL", "")
TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "")
WHATSAPP_TOKEN: str = os.getenv("WHATSAPP_TOKEN", "")
WHATSAPP_PHONE_NUMBER_ID: str = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "")
WHATSAPP_TO_NUMBER: str = os.getenv("WHATSAPP_TO_NUMBER", "")
LANGFUSE_PUBLIC_KEY: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY: str = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST: str = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

_langfuse_client: Langfuse | None = None


def _get_langfuse_client() -> Langfuse:
    """Return a module-level singleton Langfuse client, initialising on first call."""
    global _langfuse_client
    if _langfuse_client is None:
        _langfuse_client = Langfuse(
            public_key=LANGFUSE_PUBLIC_KEY,
            secret_key=LANGFUSE_SECRET_KEY,
            host=LANGFUSE_HOST,
        )
    return _langfuse_client


# ── parallel_search ───────────────────────────────────────────────────────────

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type((requests.ConnectionError, requests.Timeout)),
    reraise=True,
)
def parallel_search(query: str) -> list[dict[str, str]]:
    """Search the web using the Serper.dev Google Search API and return structured results.

    Sends a POST request to ``https://google.serper.dev/search`` with the query
    as JSON, then maps the ``organic`` results array to a uniform
    ``[{title, url, snippet}]`` structure.

    Retries up to 3 times with exponential backoff on transient network errors.

    Args:
        query: The search query string to look up.

    Returns:
        A list of result dicts, each containing ``title``, ``url``, and
        ``snippet`` keys.

    Raises:
        ValueError: If ``SERPER_API_KEY`` is not configured.
        requests.HTTPError: If Serper returns a non-2xx HTTP status.
        requests.ConnectionError: On network connectivity failures (retried).
        requests.Timeout: If the request exceeds the 15-second timeout (retried).
    """
    if not SERPER_API_KEY:
        raise ValueError(
            "SERPER_API_KEY is not set. Add it to your .env file before running."
        )

    endpoint = "https://google.serper.dev/search"
    headers = {
        "X-API-KEY": SERPER_API_KEY,
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "q": query,
        "num": 5,
    }

    logger.info("parallel_search: querying Serper.dev for '%s'", query)

    try:
        response = requests.post(endpoint, headers=headers, json=payload, timeout=15)
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise requests.HTTPError(
            f"Serper.dev returned HTTP {exc.response.status_code} for query "
            f"'{query}': {exc.response.text[:300]}"
        ) from exc
    except requests.ConnectionError as exc:
        raise requests.ConnectionError(
            f"Cannot reach Serper.dev for query '{query}': {exc}"
        ) from exc
    except requests.Timeout:
        raise requests.Timeout(
            f"Serper.dev timed out after 15 s for query '{query}'"
        )

    data: dict[str, Any] = response.json()
    raw_results: list[dict[str, Any]] = data.get("organic", [])

    results: list[dict[str, str]] = [
        {
            "title": item.get("title", ""),
            "url": item.get("link", ""),
            "snippet": item.get("snippet", ""),
        }
        for item in raw_results
    ]

    logger.info(
        "parallel_search: returned %d results for query '%s'",
        len(results),
        query,
    )
    return results


# ── firecrawl_scrape ──────────────────────────────────────────────────────────

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=15),
    retry=retry_if_exception_type((requests.ConnectionError, requests.Timeout)),
    reraise=True,
)
def firecrawl_scrape(url: str) -> str:
    """Scrape a webpage via the Firecrawl API and return its content as Markdown.

    Retries up to 3 times with exponential backoff on transient network errors.

    Args:
        url: The fully-qualified URL of the page to scrape.

    Returns:
        The page body as clean, Markdown-formatted text.

    Raises:
        ValueError: If ``FIRECRAWL_API_KEY`` is not configured.
        RuntimeError: If Firecrawl returns an empty or absent markdown payload,
            or if the SDK raises an unexpected exception.
        requests.ConnectionError: On network connectivity failures (retried).
        requests.Timeout: If the scrape request times out (retried).
    """
    if not FIRECRAWL_API_KEY:
        raise ValueError(
            "FIRECRAWL_API_KEY is not set. Add it to your .env file before running."
        )

    logger.info("firecrawl_scrape: scraping '%s'", url)

    try:
        # firecrawl-py v4+ uses V1FirecrawlApp; formats is a keyword-only argument.
        app = V1FirecrawlApp(api_key=FIRECRAWL_API_KEY)
        result = app.scrape_url(url, formats=["markdown"])
    except (requests.ConnectionError, requests.Timeout):
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Firecrawl SDK raised {type(exc).__name__} while scraping '{url}': {exc}"
        ) from exc

    # V1ScrapeResponse is a Pydantic model with a .markdown field.
    if isinstance(result, dict):
        markdown: str = result.get("markdown", "") or ""
    else:
        markdown = getattr(result, "markdown", "") or ""

    if not markdown.strip():
        raise RuntimeError(
            f"Firecrawl returned empty markdown content for URL: {url}"
        )

    logger.info(
        "firecrawl_scrape: scraped %d chars from '%s'", len(markdown), url
    )
    return markdown


# ── langfuse_trace ────────────────────────────────────────────────────────────

def slack_notify(title: str, summary: str) -> None:
    """Send a research-complete notification to a Slack channel via Incoming Webhook.

    Gracefully no-ops when ``SLACK_WEBHOOK_URL`` is not configured so Slack
    is never a hard dependency for the pipeline to succeed.

    Args:
        title: The research query used as the notification headline.
        summary: A short excerpt of the report body (truncated to 500 chars).

    Returns:
        None

    Raises:
        RuntimeError: If the webhook URL is set but the POST request fails.
    """
    if not SLACK_WEBHOOK_URL:
        logger.debug("slack_notify: SLACK_WEBHOOK_URL not configured — skipping.")
        return

    short_summary = summary[:500] + ("…" if len(summary) > 500 else "")
    payload: dict[str, Any] = {
        "blocks": [
            {
                "type": "header",
                "text": {
                    "type": "plain_text",
                    "text": "🔬 InsightAgent — Research Complete",
                },
            },
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*Query:*\n{title}"},
                ],
            },
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"*Summary:*\n{short_summary}"},
            },
        ]
    }

    logger.info("slack_notify: sending notification for query '%s'", title)
    try:
        response = requests.post(SLACK_WEBHOOK_URL, json=payload, timeout=10)
        response.raise_for_status()
        logger.info("slack_notify: notification sent successfully.")
    except requests.HTTPError as exc:
        raise RuntimeError(
            f"Slack webhook returned HTTP {exc.response.status_code}: "
            f"{exc.response.text[:200]}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Slack notification failed: {type(exc).__name__}: {exc}"
        ) from exc


def _pcm_to_wav(pcm_data: bytes, sample_rate: int = 24000) -> bytes:
    """Wrap raw PCM bytes in a WAV container using Python's stdlib ``wave`` module.

    Assumes 16-bit signed little-endian mono PCM — the format returned by the
    Gemini TTS API.

    Args:
        pcm_data: Raw linear PCM audio bytes.
        sample_rate: Sample rate in Hz (default: 24000 — Gemini TTS output).

    Returns:
        Complete WAV file as bytes (header + audio data).
    """
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)     # mono
        wf.setsampwidth(2)     # 16-bit = 2 bytes per sample
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()


def generate_audio_summary(
    text: str,
    api_key: str,
    voice: str = "Aoede",
) -> bytes:
    """Convert text to spoken audio using the Gemini 2.5 Flash TTS REST API.

    Calls the ``gemini-2.5-flash-preview-tts`` model directly via the
    Generative Language REST API (no SDK dependency) and returns a WAV file.

    Available voices: Aoede, Charon, Fenrir, Kore, Puck, Orbit, Zephyr.

    Args:
        text: The spoken text to synthesise (200-300 words recommended).
        api_key: Google Gemini API key (``GEMINI_API_KEY``).
        voice: Gemini built-in voice name.  Defaults to ``"Aoede"``.

    Returns:
        WAV audio as bytes, ready to be written to disk or streamed.

    Raises:
        ValueError: If ``api_key`` is empty.
        requests.HTTPError: If the Gemini API returns a non-2xx status.
        RuntimeError: If the response structure is unexpected or audio data
            is missing.
    """
    if not api_key:
        raise ValueError("GEMINI_API_KEY is required for audio synthesis.")

    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models"
        "/gemini-2.5-flash-preview-tts:generateContent"
    )
    payload: dict[str, Any] = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": voice}
                }
            },
        },
    }

    logger.info("generate_audio_summary: calling Gemini TTS (%s, %d chars)", voice, len(text))

    try:
        response = requests.post(
            endpoint,
            json=payload,
            params={"key": api_key},
            timeout=120,
        )
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise requests.HTTPError(
            f"Gemini TTS returned HTTP {exc.response.status_code}: "
            f"{exc.response.text[:300]}"
        ) from exc

    try:
        data: dict[str, Any] = response.json()
        inline = data["candidates"][0]["content"]["parts"][0]["inlineData"]
        audio_b64: str = inline["data"]
        mime_type: str = inline.get("mimeType", "audio/pcm;rate=24000")
    except (KeyError, IndexError) as exc:
        raise RuntimeError(
            f"Unexpected Gemini TTS response structure — cannot extract audio: {exc}"
        ) from exc

    pcm_bytes = base64.b64decode(audio_b64)

    # Parse sample rate from MIME type (e.g. "audio/pcm;rate=24000")
    sample_rate = 24000
    if "rate=" in mime_type:
        try:
            sample_rate = int(mime_type.split("rate=")[1].split(";")[0].strip())
        except ValueError:
            pass

    wav_bytes = _pcm_to_wav(pcm_bytes, sample_rate=sample_rate)
    logger.info(
        "generate_audio_summary: generated %.1f s of audio (%d bytes WAV)",
        len(pcm_bytes) / (sample_rate * 2),
        len(wav_bytes),
    )
    return wav_bytes


def send_telegram_audio(audio_path: str, caption: str) -> None:
    """Send a WAV audio file to a Telegram chat via the Bot API.

    Sends the file as an audio message with a caption.  Falls back to a
    plain text message if ``audio_path`` is empty or the file is missing.

    Args:
        audio_path: Absolute path to the WAV file on disk.
        caption: Short description shown below the audio (max 1024 chars).

    Returns:
        None

    Raises:
        RuntimeError: If credentials are set but the API call fails.
    """
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logger.debug("send_telegram_audio: credentials not configured — skipping.")
        return

    import pathlib

    base_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"
    caption = caption[:1024]

    try:
        if audio_path and pathlib.Path(audio_path).exists():
            with open(audio_path, "rb") as fh:
                resp = requests.post(
                    f"{base_url}/sendAudio",
                    data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption},
                    files={"audio": ("executive_summary.wav", fh, "audio/wav")},
                    timeout=60,
                )
        else:
            # No audio file — send text message instead
            resp = requests.post(
                f"{base_url}/sendMessage",
                json={"chat_id": TELEGRAM_CHAT_ID, "text": caption},
                timeout=30,
            )
        resp.raise_for_status()
        logger.info("send_telegram_audio: message sent to Telegram chat %s.", TELEGRAM_CHAT_ID)
    except requests.HTTPError as exc:
        raise RuntimeError(
            f"Telegram API returned HTTP {exc.response.status_code}: "
            f"{exc.response.text[:200]}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Telegram send failed: {type(exc).__name__}: {exc}"
        ) from exc


def send_whatsapp_text(message: str) -> None:
    """Send a text message via the Meta WhatsApp Business Cloud API.

    Requires a Meta Developer account with a WhatsApp Business app and an
    approved sender phone number.

    Args:
        message: Message body (max 4096 chars for WhatsApp text messages).

    Returns:
        None

    Raises:
        RuntimeError: If credentials are set but the API call fails.
    """
    if not WHATSAPP_TOKEN or not WHATSAPP_PHONE_NUMBER_ID or not WHATSAPP_TO_NUMBER:
        logger.debug("send_whatsapp_text: credentials not configured — skipping.")
        return

    url = (
        f"https://graph.facebook.com/v19.0"
        f"/{WHATSAPP_PHONE_NUMBER_ID}/messages"
    )
    payload: dict[str, Any] = {
        "messaging_product": "whatsapp",
        "to": WHATSAPP_TO_NUMBER,
        "type": "text",
        "text": {"body": message[:4096]},
    }

    logger.info("send_whatsapp_text: sending to WhatsApp number %s.", WHATSAPP_TO_NUMBER)
    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {WHATSAPP_TOKEN}"},
            json=payload,
            timeout=30,
        )
        resp.raise_for_status()
        logger.info("send_whatsapp_text: message sent successfully.")
    except requests.HTTPError as exc:
        raise RuntimeError(
            f"WhatsApp API returned HTTP {exc.response.status_code}: "
            f"{exc.response.text[:200]}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"WhatsApp send failed: {type(exc).__name__}: {exc}"
        ) from exc


def langfuse_trace(
    step_name: str,
    input: dict[str, Any],  # noqa: A002
    output: dict[str, Any],
) -> None:
    """Log an agent pipeline step to Langfuse for full observability.

    Silently skips tracing if credentials are not configured so the agent
    pipeline can continue without Langfuse being a hard dependency.

    Args:
        step_name: A human-readable label for the pipeline step (e.g. ``"PLANNER"``).
        input: Arbitrary dict describing the inputs to this step.
        output: Arbitrary dict describing the outputs from this step.

    Returns:
        None

    Raises:
        RuntimeError: If Langfuse credentials are present but the trace call
            itself raises an unexpected exception.
    """
    if not LANGFUSE_PUBLIC_KEY or not LANGFUSE_SECRET_KEY:
        logger.debug(
            "langfuse_trace: credentials not set — skipping trace for '%s'",
            step_name,
        )
        return

    logger.debug("langfuse_trace: recording span for step '%s'", step_name)

    try:
        client = _get_langfuse_client()
        trace = client.trace(name=step_name)
        trace.span(
            name=step_name,
            input=input,
            output=output,
            metadata={"wall_time_utc": time.time()},
        )
        client.flush()
    except Exception as exc:
        raise RuntimeError(
            f"Langfuse trace failed for step '{step_name}': "
            f"{type(exc).__name__}: {exc}"
        ) from exc
