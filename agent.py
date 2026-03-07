"""
InsightAgent — LangGraph research pipeline.

Orchestrates five sequential nodes: PLANNER → RESEARCHER → ANALYST →
WRITER → STORAGE.  Each node is self-contained and writes a descriptive
error to ``state["error"]`` on failure; a conditional edge halts the
graph immediately so no subsequent node executes on bad state.
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for server environments
import matplotlib.pyplot as plt

import google.generativeai as genai
from dotenv import load_dotenv
from fpdf import FPDF
from langgraph.graph import END, StateGraph
from supabase import Client, create_client
from typing_extensions import TypedDict

from mcp_client import (
    firecrawl_scrape,
    generate_audio_summary,
    langfuse_trace,
    parallel_search,
    send_telegram_audio,
    send_whatsapp_text,
    slack_notify,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY: str = os.getenv("SUPABASE_KEY", "")

genai.configure(api_key=GEMINI_API_KEY)

# ── Model identifiers ─────────────────────────────────────────────────────────
# PLANNER + RESEARCHER: lekki i szybki model do planowania i reformułowania zapytań
MODEL_FLASH_LITE: str = "gemini-3.1-flash-lite-preview"
# ANALYST + WRITER: mocniejszy model do syntezy i pisania raportów
MODEL_FLASH: str = "gemini-3-flash-preview"

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)

CHARTS_DIR = Path("reports") / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

AUDIO_DIR = Path("reports") / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# ── Domain trust score table (E) ──────────────────────────────────────────────
# Scores: 0-100.  Sources not in this table default to 55.
DOMAIN_TRUST: dict[str, int] = {
    # Government / institutions
    "gov": 95, "edu": 90, "org": 72,
    # Scientific publishers
    "nature.com": 97, "science.org": 97, "pubmed.ncbi.nlm.nih.gov": 96,
    "scholar.google.com": 90, "arxiv.org": 85,
    # Major international news
    "reuters.com": 93, "apnews.com": 93, "bbc.com": 88, "bbc.co.uk": 88,
    "nytimes.com": 85, "theguardian.com": 84, "ft.com": 90,
    "bloomberg.com": 89, "wsj.com": 87, "economist.com": 88,
    # Polish reputable sources
    "gov.pl": 96, "pap.pl": 85, "wyborcza.pl": 75,
    "rzeczpospolita.pl": 78, "polsatnews.pl": 70,
    # Financial / market data
    "sec.gov": 98, "finance.yahoo.com": 70, "marketwatch.com": 72,
    "investing.com": 68,
    # Tech media
    "arstechnica.com": 81, "wired.com": 78, "theverge.com": 75,
    "techcrunch.com": 74, "zdnet.com": 70,
    # Reference
    "wikipedia.org": 72,
    # Low-credibility sources
    "reddit.com": 35, "quora.com": 40,
    "twitter.com": 38, "x.com": 38, "facebook.com": 25,
    "userbenchmark.com": 22,
}


# ── State definition ──────────────────────────────────────────────────────────

class ResearchState(TypedDict):
    """Full mutable state container for the InsightAgent pipeline.

    Every node receives and returns a complete copy of this TypedDict.
    The ``error`` field acts as a sentinel: once set, conditional edges
    short-circuit the remaining nodes and jump to END.
    """

    query: str
    language: str                        # "polski" | "english"
    subtasks: list[str]
    search_results: list[dict[str, str]]
    scraped_content: str
    source_scores: dict[str, int]        # E: {url → 0-100 trust score}
    analysis: str
    data_gaps: list[str]                 # D: gaps identified by ANALYST
    user_context: str                    # D: optional extra context from user
    chart_paths: list[str]               # A: PNG chart file paths
    chart_urls: list[str]               # A: Supabase Storage public URLs for charts
    executive_summary: str               # Audio: spoken summary text
    audio_path: str                      # Audio: path to generated WAV file
    audio_url: str                       # Audio: Supabase Storage public URL
    report: str
    report_path: str
    pdf_url: str                         # Supabase Storage public URL for PDF
    status: str
    error: Optional[str]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _is_failed(state: ResearchState) -> bool:
    """Return ``True`` when the state carries a terminal error."""
    return bool(state.get("error"))


def _fail(state: ResearchState, message: str) -> ResearchState:
    """Return an updated state marked as failed with a descriptive message."""
    logger.error(message)
    return {**state, "error": message, "status": "failed"}  # type: ignore[return-value]


def _supabase_upload(
    bucket: str,
    remote_path: str,
    data: bytes,
    content_type: str,
) -> str:
    """Upload bytes to a Supabase Storage bucket and return the public URL.

    Creates a fresh Supabase client per call so the helper is usable from
    any node without sharing state.  Returns an empty string and logs a
    warning when credentials are missing or the upload fails — callers
    should treat a blank URL as "upload skipped" and continue normally.

    The bucket must already exist in the Supabase project (create it in the
    dashboard: Storage → New bucket → set Public).

    Args:
        bucket: Bucket name (e.g. ``"reports"``, ``"charts"``, ``"audio"``).
        remote_path: Path inside the bucket (e.g. ``"report_abc123.pdf"``).
        data: Raw file bytes to upload.
        content_type: MIME type (e.g. ``"application/pdf"``, ``"image/png"``).

    Returns:
        Public URL string, or ``""`` on failure.
    """
    if not SUPABASE_URL or not SUPABASE_KEY:
        return ""
    try:
        sb: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
        sb.storage.from_(bucket).upload(
            path=remote_path,
            file=data,
            file_options={"content-type": content_type, "upsert": "true"},
        )
        url: str = sb.storage.from_(bucket).get_public_url(remote_path)
        logger.info("_supabase_upload: uploaded %s/%s → %s", bucket, remote_path, url)
        return url
    except Exception as exc:
        logger.warning(
            "_supabase_upload: failed to upload %s/%s (non-fatal): %s",
            bucket, remote_path, exc,
        )
        return ""


def _score_url(url: str) -> int:
    """Return a 0-100 trust score for a URL using domain heuristics (E).

    Checks the URL against the ``DOMAIN_TRUST`` table, first by exact
    registered domain, then by TLD suffix.  Returns 55 for unknown domains.

    Args:
        url: A fully-qualified URL string.

    Returns:
        Integer trust score between 0 and 100.
    """
    try:
        from urllib.parse import urlparse
        host = urlparse(url).netloc.lower().lstrip("www.")
        # Exact domain match
        if host in DOMAIN_TRUST:
            return DOMAIN_TRUST[host]
        # Subdomain match (e.g. "data.worldbank.org" → "worldbank.org")
        parts = host.split(".")
        if len(parts) >= 2:
            registered = ".".join(parts[-2:])
            if registered in DOMAIN_TRUST:
                return DOMAIN_TRUST[registered]
        # TLD match (.gov, .edu, .org)
        tld = parts[-1] if parts else ""
        if tld in DOMAIN_TRUST:
            return DOMAIN_TRUST[tld]
    except Exception:
        pass
    return 55  # neutral default for unknown domains


def _generate_chart(spec: dict[str, Any], output_path: str) -> bool:
    """Generate a matplotlib bar chart from a spec dict and save as PNG.

    Args:
        spec: Chart specification with keys ``title``, ``x_label``,
            ``y_label``, and ``data`` (list of ``{label, value}`` dicts).
        output_path: File path where the PNG will be saved.

    Returns:
        ``True`` on success, ``False`` if the chart cannot be generated
        (e.g. insufficient data, matplotlib error).
    """
    try:
        data = spec.get("data", [])
        if not data or len(data) < 2:
            return False

        labels = [str(d.get("label", ""))[:22] for d in data]
        values = [float(d.get("value", 0)) for d in data]
        title = _sanitize_text(spec.get("title", "Chart"))
        x_label = _sanitize_text(spec.get("x_label", ""))
        y_label = _sanitize_text(spec.get("y_label", ""))

        fig, ax = plt.subplots(figsize=(9, 4.5))
        max_val = max(values) if values else 1
        colors = ["#1f4e79" if v == max_val else "#2e75b6" for v in values]
        bars = ax.bar(labels, values, color=colors, edgecolor="white", linewidth=0.6)
        ax.bar_label(
            bars,
            labels=[f"{v:,.1f}" if v != int(v) else f"{int(v):,}" for v in values],
            padding=4,
            fontsize=9,
        )
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        if x_label:
            ax.set_xlabel(x_label, fontsize=10)
        if y_label:
            ax.set_ylabel(y_label, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        plt.xticks(rotation=30 if len(labels) > 5 else 0, ha="right", fontsize=9)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return True
    except Exception as exc:
        logger.warning("_generate_chart: failed — %s", exc)
        plt.close("all")
        return False


def _lang_instruction(state: ResearchState) -> str:
    """Return a language instruction string to append to every Gemini prompt.

    Ensures all generated text (subtasks, analysis, report) is produced in
    the language selected by the user.

    Args:
        state: Current pipeline state carrying the ``language`` field.

    Returns:
        A one-line instruction string, e.g.
        ``"IMPORTANT: Write your entire response in Polish."``
    """
    lang = state.get("language", "english").strip().lower()
    if lang == "polski":
        return "WAŻNE: Całą odpowiedź napisz w języku polskim."
    return "IMPORTANT: Write your entire response in English."


# ── Node 1: PLANNER ───────────────────────────────────────────────────────────

def planner_node(state: ResearchState) -> ResearchState:
    """Decompose the user query into 3-5 focused research sub-tasks.

    Calls Gemini 1.5 Flash with a planning prompt, parses the numbered list
    from the response, and stores the results in ``state["subtasks"]``.
    Logs the decomposition to Langfuse for observability.

    Args:
        state: Current pipeline state.

    Returns:
        Updated state with ``subtasks`` populated, or a failed state if
        the Gemini call or parsing step raises an exception.
    """
    if _is_failed(state):
        return state

    query = state["query"]
    logger.info("[PLANNER] Decomposing query: %s", query)

    prompt = (
        "You are a research planning assistant. Break the following research "
        "query into 3-5 focused, distinct sub-tasks that together comprehensively "
        "address the query.\n\n"
        f"Query: {query}\n\n"
        "Return ONLY a numbered list of sub-tasks, one per line, with no "
        "additional commentary or preamble.\n\n"
        f"{_lang_instruction(state)}"
    )

    try:
        model = genai.GenerativeModel(MODEL_FLASH_LITE)
        response = model.generate_content(prompt)
        raw_text: str = response.text.strip()
    except Exception as exc:
        return _fail(
            state,
            f"[PLANNER] Gemini ({MODEL_FLASH_LITE}) call failed: {type(exc).__name__}: {exc}",
        )

    subtasks: list[str] = []
    for line in raw_text.splitlines():
        cleaned = re.sub(r"^\s*\d+[\.\)]\s*", "", line).strip()
        if cleaned:
            subtasks.append(cleaned)

    if not subtasks:
        return _fail(
            state,
            "[PLANNER] Gemini returned an empty subtask list — cannot continue.",
        )

    logger.info("[PLANNER] Generated %d sub-tasks.", len(subtasks))

    try:
        langfuse_trace(
            step_name="PLANNER",
            input={"query": query},
            output={"subtasks": subtasks},
        )
    except RuntimeError as exc:
        logger.warning("[PLANNER] Langfuse trace skipped (non-fatal): %s", exc)

    return {**state, "subtasks": subtasks, "status": "planning_complete"}  # type: ignore[return-value]


# ── Node 2: RESEARCHER ────────────────────────────────────────────────────────

def researcher_node(state: ResearchState) -> ResearchState:
    """Search and scrape sources for every sub-task produced by the planner.

    For each sub-task, calls ``parallel_search`` to retrieve candidate URLs,
    then ``firecrawl_scrape`` on the top-2 URLs per sub-task.  Accumulates
    all Markdown into ``state["scraped_content"]``.  Individual scrape
    failures are logged as warnings and skipped rather than failing the whole
    node; the node only fails if *all* scrapes produce nothing.

    Args:
        state: Current pipeline state, expected to contain ``subtasks``.

    Returns:
        Updated state with ``search_results`` and ``scraped_content``, or a
        failed state if the search step or all scrapes raise exceptions.
    """
    if _is_failed(state):
        return state

    subtasks = state["subtasks"]
    all_search_results: list[dict[str, str]] = []
    all_markdown_parts: list[str] = []

    for idx, subtask in enumerate(subtasks, start=1):
        logger.info(
            "[RESEARCHER] Subtask %d/%d — reformulating: %s", idx, len(subtasks), subtask
        )

        # Use Gemini Flash Lite to turn the subtask into an optimal search query.
        try:
            refine_model = genai.GenerativeModel(MODEL_FLASH_LITE)
            refine_prompt = (
                "Convert the following research sub-task into a concise, effective "
                "Google search query (max 10 words, no quotes, no operators). "
                "Return ONLY the search query string, nothing else.\n\n"
                f"Sub-task: {subtask}"
            )
            refine_response = refine_model.generate_content(refine_prompt)
            search_query: str = refine_response.text.strip().strip('"').strip("'")
            logger.info("[RESEARCHER] Refined query: %s", search_query)
        except Exception as exc:
            logger.warning(
                "[RESEARCHER] Query refinement failed, using raw subtask: %s", exc
            )
            search_query = subtask

        try:
            langfuse_trace(
                step_name=f"RESEARCHER_refine_{idx}",
                input={"subtask": subtask},
                output={"search_query": search_query},
            )
        except RuntimeError as exc:
            logger.warning("[RESEARCHER] Langfuse trace skipped (non-fatal): %s", exc)

        try:
            results = parallel_search(search_query)
        except Exception as exc:
            return _fail(
                state,
                f"[RESEARCHER] Search failed for subtask '{subtask}': "
                f"{type(exc).__name__}: {exc}",
            )

        all_search_results.extend(results)

        try:
            langfuse_trace(
                step_name=f"RESEARCHER_search_{idx}",
                input={"subtask": subtask},
                output={
                    "result_count": len(results),
                    "urls": [r["url"] for r in results],
                },
            )
        except RuntimeError as exc:
            logger.warning("[RESEARCHER] Langfuse trace skipped (non-fatal): %s", exc)

        for result in results[:2]:
            url = result.get("url", "")
            if not url:
                continue

            logger.info("[RESEARCHER] Scraping: %s", url)
            try:
                markdown = firecrawl_scrape(url)
                all_markdown_parts.append(
                    f"## Source: {url}\n\n{markdown}\n\n---\n"
                )
                try:
                    langfuse_trace(
                        step_name=f"RESEARCHER_scrape_{idx}",
                        input={"url": url},
                        output={"char_count": len(markdown)},
                    )
                except RuntimeError as exc:
                    logger.warning(
                        "[RESEARCHER] Langfuse trace skipped (non-fatal): %s", exc
                    )
            except RuntimeError as exc:
                logger.warning(
                    "[RESEARCHER] Scrape failed for '%s', using snippet fallback: %s",
                    url, exc,
                )
                # Fallback: use the search snippet as lightweight content.
                snippet = result.get("snippet", "")
                title = result.get("title", url)
                if snippet:
                    all_markdown_parts.append(
                        f"## Source: {url}\n\n**{title}**\n\n{snippet}\n\n---\n"
                    )
                    logger.info("[RESEARCHER] Added snippet fallback for '%s'", url)

    if not all_markdown_parts:
        return _fail(
            state,
            "[RESEARCHER] All scrape and snippet fallback attempts failed — no content collected.",
        )

    scraped_content = "\n".join(all_markdown_parts)
    logger.info(
        "[RESEARCHER] Collected %d chars of scraped content.", len(scraped_content)
    )

    return {  # type: ignore[return-value]
        **state,
        "search_results": all_search_results,
        "scraped_content": scraped_content,
        "status": "research_complete",
    }


# ── Node 3: SCORER ────────────────────────────────────────────────────────────

def scorer_node(state: ResearchState) -> ResearchState:
    """Score source URLs for credibility (E).

    Applies domain-heuristic rules from ``DOMAIN_TRUST`` to each collected
    URL — no API call required.

    Args:
        state: Pipeline state with ``search_results``.

    Returns:
        Updated state with ``source_scores`` populated.
    """
    if _is_failed(state):
        return state

    source_scores: dict[str, int] = {
        r["url"]: _score_url(r["url"])
        for r in state["search_results"]
        if r.get("url")
    }
    logger.info("[SCORER] Scored %d source URLs.", len(source_scores))

    try:
        langfuse_trace(
            step_name="SCORER",
            input={"url_count": len(source_scores)},
            output={"source_scores": source_scores},
        )
    except RuntimeError as exc:
        logger.warning("[SCORER] Langfuse trace skipped (non-fatal): %s", exc)

    return {  # type: ignore[return-value]
        **state,
        "source_scores": source_scores,
        "status": "scoring_complete",
    }


# ── Node 4: ANALYST ───────────────────────────────────────────────────────────

def analyst_node(state: ResearchState) -> ResearchState:
    """Synthesise all scraped content with Gemini Flash.

    Passes the aggregated Markdown to Gemini with a structured analysis
    prompt.  Content is truncated to 800 000 characters to stay well within
    the 1 M-token context window while keeping processing time reasonable.

    Args:
        state: Current pipeline state with ``scraped_content`` populated.

    Returns:
        Updated state with ``analysis``, or a failed state on Gemini error.
    """
    if _is_failed(state):
        return state

    query = state["query"]
    scraped_content = state["scraped_content"]
    logger.info("[ANALYST] Synthesising %d chars of content.", len(scraped_content))

    # Hard-cap to avoid exceeding Gemini's practical context limits.
    max_chars = 800_000
    if len(scraped_content) > max_chars:
        scraped_content = (
            scraped_content[:max_chars] + "\n\n[Content truncated at 800 000 chars]"
        )

    prompt = (
        f"You are an expert research analyst. Analyse the web content below, "
        f"collected to answer the research query: \"{query}\"\n\n"
        "Produce a structured analysis covering:\n"
        "1. Key findings and verified facts\n"
        "2. Recurring themes across sources\n"
        "3. Contradictions or conflicting information between sources\n"
        "4. Gaps or areas where more information is needed\n"
        "5. Source credibility notes\n\n"
        f"Scraped Content:\n{scraped_content}\n\n"
        f"Write a thorough, well-organised analytical summary.\n\n"
        f"{_lang_instruction(state)}"
    )

    try:
        model = genai.GenerativeModel(MODEL_FLASH)
        response = model.generate_content(prompt)
        analysis: str = response.text.strip()
    except Exception as exc:
        return _fail(
            state,
            f"[ANALYST] Gemini ({MODEL_FLASH}) call failed: {type(exc).__name__}: {exc}",
        )

    logger.info("[ANALYST] Analysis complete — %d chars.", len(analysis))

    # ── D: Detect data gaps ───────────────────────────────────────────────────
    gap_prompt = (
        f"Based on this analysis about \"{query}\", identify 2-4 specific "
        "information gaps or missing data points that would significantly "
        "improve the research quality.\n\n"
        "Return ONLY a JSON array (no other text): "
        "[\"<gap 1>\", \"<gap 2>\", ...]\n"
        "If the analysis is comprehensive, return [].\n\n"
        f"Analysis:\n{analysis[:25_000]}\n\n"
        f"{_lang_instruction(state)}"
    )
    data_gaps: list[str] = []
    try:
        gap_model = genai.GenerativeModel(MODEL_FLASH_LITE)
        gap_resp = gap_model.generate_content(gap_prompt)
        match = re.search(r"\[.*\]", gap_resp.text.strip(), re.DOTALL)
        if match:
            parsed = json.loads(match.group())
            data_gaps = [str(g).strip() for g in parsed if str(g).strip()][:4]
        logger.info("[ANALYST] Identified %d data gaps.", len(data_gaps))
    except Exception as exc:
        logger.warning("[ANALYST] Gap detection failed (non-fatal): %s", exc)

    try:
        langfuse_trace(
            step_name="ANALYST",
            input={
                "query": query,
                "scraped_char_count": len(state["scraped_content"]),
            },
            output={
                "analysis_char_count": len(analysis),
                "data_gaps": data_gaps,
                "analysis_preview": analysis[:500],
            },
        )
    except RuntimeError as exc:
        logger.warning("[ANALYST] Langfuse trace skipped (non-fatal): %s", exc)

    return {  # type: ignore[return-value]
        **state,
        "analysis": analysis,
        "data_gaps": data_gaps,
        "status": "analysis_complete",
    }


# ── Node 5: VISUALIZER ───────────────────────────────────────────────────────

def visualizer_node(state: ResearchState) -> ResearchState:
    """Extract numerical data from the analysis and generate bar charts (A).

    Prompts Gemini Flash Lite to identify plottable data in the analysis text
    and return structured chart specifications as JSON.  Each valid spec is
    rendered to a PNG file via matplotlib and stored in ``reports/charts/``.
    Up to 4 charts are generated; individual failures are silently skipped.

    Args:
        state: Pipeline state with ``analysis`` populated.

    Returns:
        Updated state with ``chart_paths`` list.  Never fails the pipeline.
    """
    if _is_failed(state):
        return state

    analysis = state["analysis"]
    logger.info("[VISUALIZER] Extracting chart data from analysis.")

    chart_prompt = (
        "Analyse the following research text and extract ALL numerical data "
        "that can be meaningfully shown as bar charts (comparisons, rankings, "
        "market shares, performance benchmarks, growth rates, etc.).\n\n"
        "Return ONLY a JSON array. Each element must match exactly:\n"
        '{"title": "...", "x_label": "...", "y_label": "...", '
        '"data": [{"label": "...", "value": <number>}, ...]}\n\n'
        "Rules:\n"
        "- Each chart must have at least 2 data points.\n"
        "- Values must be real numbers extracted from the text, not invented.\n"
        "- Return [] if no suitable numerical data exists.\n"
        "- Return ONLY the JSON array, no other text.\n\n"
        f"Research Analysis:\n{analysis[:35_000]}"
    )

    chart_specs: list[dict[str, Any]] = []
    try:
        model = genai.GenerativeModel(MODEL_FLASH_LITE)
        resp = model.generate_content(chart_prompt)
        match = re.search(r"\[.*\]", resp.text.strip(), re.DOTALL)
        if match:
            parsed = json.loads(match.group())
            if isinstance(parsed, list):
                chart_specs = parsed
        logger.info("[VISUALIZER] Received %d chart specs from Gemini.", len(chart_specs))
    except Exception as exc:
        logger.warning("[VISUALIZER] Chart spec extraction failed (non-fatal): %s", exc)

    chart_paths: list[str] = []
    chart_urls: list[str] = []
    for spec in chart_specs[:4]:
        chart_name = f"chart_{uuid.uuid4().hex[:8]}.png"
        out_path = str(CHARTS_DIR / chart_name)
        if _generate_chart(spec, out_path):
            chart_paths.append(out_path)
            logger.info("[VISUALIZER] Chart saved: %s", out_path)
            with open(out_path, "rb") as fh:
                chart_data = fh.read()
            url = _supabase_upload("charts", chart_name, chart_data, "image/png")
            if url:
                chart_urls.append(url)

    logger.info("[VISUALIZER] Generated %d / %d charts.", len(chart_paths), len(chart_specs))

    try:
        langfuse_trace(
            step_name="VISUALIZER",
            input={"specs_requested": len(chart_specs)},
            output={"charts_generated": len(chart_paths), "chart_urls": chart_urls},
        )
    except RuntimeError as exc:
        logger.warning("[VISUALIZER] Langfuse trace skipped (non-fatal): %s", exc)

    return {  # type: ignore[return-value]
        **state,
        "chart_paths": chart_paths,
        "chart_urls": chart_urls,
        "status": "visualization_complete",
    }


# ── Node 6: WRITER ────────────────────────────────────────────────────────────

def writer_node(state: ResearchState) -> ResearchState:
    """Generate a structured Markdown report and render it as a PDF.

    Calls Gemini 1.5 Pro with the analyst's output, requests a full report
    (title, executive summary, detailed findings, key takeaways, limitations,
    references), then renders the Markdown to a PDF file via FPDF2.

    Args:
        state: Current pipeline state with ``analysis`` and ``search_results``.

    Returns:
        Updated state with ``report`` (Markdown text) and ``report_path``
        (PDF file path), or a failed state on Gemini / PDF errors.
    """
    if _is_failed(state):
        return state

    query = state["query"]
    analysis = state["analysis"]
    source_urls: list[str] = list(
        {r["url"] for r in state["search_results"] if r.get("url")}
    )
    logger.info("[WRITER] Generating report for query: %s", query)

    user_context = state.get("user_context", "").strip()
    context_block = (
        f"\n\nAdditional context provided by the user:\n{user_context}"
        if user_context
        else ""
    )

    citations_block = "\n".join(f"- {url}" for url in source_urls)
    prompt = (
        "You are a professional research writer. Using the analysis below, "
        "write a comprehensive research report in Markdown.\n\n"
        f"Research Query: \"{query}\"\n\n"
        "The report MUST include these sections in order:\n"
        "1. # Title\n"
        "2. ## Executive Summary (2-3 paragraphs)\n"
        "3. ## Detailed Findings (sub-sections per major theme, with inline "
        "   citations using the source URLs provided)\n"
        "4. ## Key Takeaways (bullet list)\n"
        "5. ## Limitations and Caveats\n"
        f"6. ## References\n{citations_block}\n\n"
        f"Analysis:\n{analysis}{context_block}\n\n"
        "Write in clear, professional prose suitable for a business audience. "
        "Cite URLs inline as Markdown links where relevant.\n\n"
        f"{_lang_instruction(state)}"
    )

    try:
        model = genai.GenerativeModel(MODEL_FLASH)
        response = model.generate_content(prompt)
        report_text: str = response.text.strip()
    except Exception as exc:
        return _fail(
            state,
            f"[WRITER] Gemini ({MODEL_FLASH}) call failed: {type(exc).__name__}: {exc}",
        )

    logger.info("[WRITER] Report text: %d chars.", len(report_text))

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report_filename = f"report_{uuid.uuid4().hex[:8]}_{timestamp}.pdf"
    report_path = str(REPORTS_DIR / report_filename)

    try:
        _render_pdf(report_text, report_path, query, chart_paths=state.get("chart_paths", []))
    except Exception as exc:
        return _fail(
            state,
            f"[WRITER] PDF rendering failed: {type(exc).__name__}: {exc}",
        )

    logger.info("[WRITER] PDF saved: %s", report_path)

    # Upload PDF to Supabase Storage for cloud persistence
    pdf_url = ""
    try:
        with open(report_path, "rb") as fh:
            pdf_bytes = fh.read()
        pdf_url = _supabase_upload("reports", report_filename, pdf_bytes, "application/pdf")
    except Exception as exc:
        logger.warning("[WRITER] PDF upload to Supabase Storage failed (non-fatal): %s", exc)

    try:
        langfuse_trace(
            step_name="WRITER",
            input={"query": query, "source_count": len(source_urls)},
            output={
                "report_char_count": len(report_text),
                "pdf_path": report_path,
                "pdf_url": pdf_url,
            },
        )
    except RuntimeError as exc:
        logger.warning("[WRITER] Langfuse trace skipped (non-fatal): %s", exc)

    return {  # type: ignore[return-value]
        **state,
        "report": report_text,
        "report_path": report_path,
        "pdf_url": pdf_url,
        "status": "writing_complete",
    }


def _sanitize_text(text: str) -> str:
    """Replace common Unicode typographic characters with ASCII equivalents.

    Provides a secondary safety net for any characters not covered by the
    chosen TTF font, keeping the PDF renderer from raising encoding errors.

    Args:
        text: Raw text that may contain typographic Unicode characters.

    Returns:
        Text with typographic quotes, dashes, and other special characters
        replaced by their plain ASCII counterparts.
    """
    replacements = {
        "\u2018": "'", "\u2019": "'",   # left/right single quotation marks
        "\u201c": '"', "\u201d": '"',   # left/right double quotation marks
        "\u2013": "-",                   # en dash
        "\u2014": "--",                  # em dash
        "\u2026": "...",                 # horizontal ellipsis
        "\u00a0": " ",                   # non-breaking space
        "\u2022": "-",                   # bullet (replaced below with proper glyph)
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text


def _load_unicode_fonts(pdf: FPDF) -> str:
    """Register a Unicode-capable TTF font family with the PDF instance.

    Tries Windows system fonts (Arial) first, then falls back to a bundled
    DejaVu Sans if a ``fonts/`` directory exists in the project root.
    Returns the registered font family name.

    Args:
        pdf: The FPDF instance to register fonts on.

    Returns:
        The font family name to use in subsequent ``pdf.set_font()`` calls.
    """
    # Windows: Arial is always present and fully supports Unicode + Polish.
    windows_fonts = Path("C:/Windows/Fonts")
    arial_variants = {
        "": windows_fonts / "arial.ttf",
        "B": windows_fonts / "arialbd.ttf",
        "I": windows_fonts / "ariali.ttf",
        "BI": windows_fonts / "arialbi.ttf",
    }

    if all(p.exists() for p in arial_variants.values()):
        for style, path in arial_variants.items():
            pdf.add_font("Arial", style=style, fname=str(path))
        logger.debug("_load_unicode_fonts: loaded Arial from Windows Fonts")
        return "Arial"

    # macOS fallback
    macos_arial = Path("/Library/Fonts/Arial.ttf")
    if macos_arial.exists():
        pdf.add_font("Arial", style="", fname=str(macos_arial))
        pdf.add_font("Arial", style="B", fname=str(macos_arial))
        return "Arial"

    # Last resort: DejaVu in a local fonts/ folder
    local_regular = Path("fonts/DejaVuSans.ttf")
    local_bold = Path("fonts/DejaVuSans-Bold.ttf")
    if local_regular.exists() and local_bold.exists():
        pdf.add_font("DejaVu", style="", fname=str(local_regular))
        pdf.add_font("DejaVu", style="B", fname=str(local_bold))
        return "DejaVu"

    # No TTF found — raise so the caller can surface a clear error.
    raise FileNotFoundError(
        "No Unicode TTF font found. On Windows, Arial should be at "
        "C:/Windows/Fonts/arial.ttf. Alternatively, place DejaVuSans.ttf and "
        "DejaVuSans-Bold.ttf in a fonts/ subfolder next to agent.py."
    )


def _break_long_tokens(text: str, max_chars: int = 90) -> str:
    """Insert spaces into tokens (e.g. URLs) that exceed ``max_chars``.

    FPDF2 wraps text only at space boundaries.  A token with no spaces that
    is wider than the printable area causes FPDFException.  This function
    splits such tokens by inserting a space every ``max_chars`` characters so
    the renderer can wrap safely.

    Args:
        text: Text that may contain very long space-free tokens.
        max_chars: Maximum number of characters before a forced break.

    Returns:
        Text with oversized tokens split by spaces.
    """
    words = text.split(" ")
    result: list[str] = []
    for word in words:
        if len(word) > max_chars:
            chunks = [word[i : i + max_chars] for i in range(0, len(word), max_chars)]
            result.append(" ".join(chunks))
        else:
            result.append(word)
    return " ".join(result)


def _clean_line(text: str) -> str:
    """Strip Markdown inline formatting and sanitize Unicode in one pass.

    Removes Markdown link syntax ``[label](url)`` → ``label``, bold/italic
    markers ``**text**`` → ``text``, then runs ``_sanitize_text`` and
    ``_break_long_tokens`` to produce a safe string for FPDF2.

    Args:
        text: Raw Markdown-formatted text line.

    Returns:
        Plain text safe for FPDF2 rendering.
    """
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)   # links
    text = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", text)    # bold/italic
    text = re.sub(r"`([^`]+)`", r"\1", text)                 # inline code
    text = _sanitize_text(text)
    text = _break_long_tokens(text)
    return text.strip()


def _render_pdf(
    report_text: str,
    output_path: str,
    title: str,
    chart_paths: list[str] | None = None,
) -> None:
    """Render a Markdown-formatted report string to a PDF file using a Unicode font.

    Converts Markdown headings (``#``, ``##``, ``###``), bullet points,
    horizontal rules, and body paragraphs to styled FPDF2 elements.
    Uses a TTF font (Arial on Windows) for full Unicode and Polish support.

    Key defensive measures:
    - ``set_margins`` is called **before** ``add_page`` so the cursor starts
      at the correct left margin.
    - An explicit ``effective_w`` is passed to every ``multi_cell`` call
      instead of ``0`` to avoid width-calculation drift.
    - ``pdf.set_x(l_margin)`` resets the cursor before every text output.
    - Long tokens (URLs, etc.) are broken before being passed to FPDF2.
    - Each line is wrapped in a try/except; a single bad line is logged and
      skipped rather than aborting the whole document.

    Args:
        report_text: The full report content in Markdown format.
        output_path: Filesystem path where the PDF will be written.
        title: The research query used as the document subtitle.

    Raises:
        FileNotFoundError: If no suitable Unicode TTF font can be located.
        Exception: Propagates any FPDF2 or file I/O exceptions not caught
            at the per-line level.
    """
    L_MARGIN, R_MARGIN, T_MARGIN, B_MARGIN = 20, 20, 15, 15

    pdf = FPDF()
    # set_margins MUST come before add_page so the cursor starts at l_margin.
    pdf.set_margins(left=L_MARGIN, top=T_MARGIN, right=R_MARGIN)
    pdf.set_auto_page_break(auto=True, margin=B_MARGIN)
    pdf.add_page()

    F = _load_unicode_fonts(pdf)

    # Pre-compute the usable text width once; use it for every multi_cell call.
    effective_w: float = pdf.w - L_MARGIN - R_MARGIN  # A4 = 210 - 40 = 170 mm

    def reset_x() -> None:
        """Snap the cursor back to the left margin before writing."""
        pdf.set_x(L_MARGIN)

    def write(
        text: str,
        style: str = "",
        size: int = 11,
        line_h: float = 7.0,
        color: tuple[int, int, int] = (30, 30, 30),
        align: str = "L",
    ) -> None:
        """Write one block of cleaned text, resetting x first."""
        cleaned = _clean_line(text)
        if not cleaned:
            return
        reset_x()
        pdf.set_font(F, style, size)
        pdf.set_text_color(*color)
        pdf.multi_cell(effective_w, line_h, cleaned, align=align)

    # ── Cover header ──────────────────────────────────────────────────────────
    write("InsightAgent Research Report", style="B", size=20, line_h=12,
          color=(25, 25, 112), align="C")
    pdf.ln(2)
    write(f"Query: {title}", style="", size=11, line_h=7,
          color=(90, 90, 90), align="C")
    pdf.ln(8)
    pdf.set_draw_color(200, 200, 220)
    reset_x()
    pdf.line(L_MARGIN, pdf.get_y(), pdf.w - R_MARGIN, pdf.get_y())
    pdf.ln(6)

    # ── Body ──────────────────────────────────────────────────────────────────
    for raw_line in report_text.splitlines():
        stripped = raw_line.strip()

        try:
            if not stripped:
                pdf.ln(3)

            elif stripped in ("---", "***", "___"):
                pdf.ln(2)
                pdf.set_draw_color(200, 200, 220)
                reset_x()
                pdf.line(L_MARGIN, pdf.get_y(), pdf.w - R_MARGIN, pdf.get_y())
                pdf.ln(2)

            elif stripped.startswith("### "):
                pdf.ln(1)
                write(stripped[4:], style="B", size=13, line_h=8, color=(60, 60, 60))
                pdf.ln(1)

            elif stripped.startswith("## "):
                pdf.ln(2)
                write(stripped[3:], style="B", size=15, line_h=9, color=(25, 25, 112))
                pdf.ln(2)

            elif stripped.startswith("# "):
                pdf.ln(3)
                write(stripped[2:], style="B", size=17, line_h=10, color=(25, 25, 112))
                pdf.ln(3)

            elif re.match(r"^[-*]\s", stripped):
                bullet_text = stripped[2:]
                write(f"  \u2022 {bullet_text}", style="", size=11, line_h=7)

            elif re.match(r"^\d+\.\s", stripped):
                # Numbered list item
                write(stripped, style="", size=11, line_h=7)

            else:
                write(stripped, style="", size=11, line_h=7)

        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "_render_pdf: skipping line due to render error (%s): %r",
                exc, stripped[:80],
            )

    # ── A: Embed charts ───────────────────────────────────────────────────────
    if chart_paths:
        pdf.add_page()
        write("Data Visualizations", style="B", size=17, line_h=10, color=(25, 25, 112))
        pdf.ln(4)
        for chart_path in chart_paths:
            if Path(chart_path).exists():
                try:
                    reset_x()
                    pdf.image(chart_path, x=L_MARGIN, w=effective_w)
                    pdf.ln(6)
                except Exception as exc:
                    logger.warning("_render_pdf: failed to embed chart %s: %s", chart_path, exc)

    pdf.output(output_path)


# ── Node 5: STORAGE ───────────────────────────────────────────────────────────

def storage_node(state: ResearchState) -> ResearchState:
    """Persist the completed report to Supabase and return the record ID.

    Inserts a record into the ``research_reports`` table containing metadata
    (query, timestamp, subtask count, source URLs) alongside the full report
    text and PDF path.  Returns the Supabase-assigned record ID in the status.

    Args:
        state: Current pipeline state with completed ``report`` and metadata.

    Returns:
        Updated state with ``status`` set to ``"complete:record_id=<id>"``,
        or a failed state if Supabase credentials are missing or the insert
        raises an exception.
    """
    if _is_failed(state):
        return state

    logger.info("[STORAGE] Persisting report to Supabase.")

    if not SUPABASE_URL or not SUPABASE_KEY:
        return _fail(
            state,
            "[STORAGE] SUPABASE_URL or SUPABASE_KEY is not configured in .env.",
        )

    source_urls: list[str] = list(
        {r["url"] for r in state["search_results"] if r.get("url")}
    )
    # Base record — columns that must exist in the table
    base_record: dict[str, Any] = {
        "query": state["query"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "subtask_count": len(state["subtasks"]),
        "source_urls": source_urls,
        "report_text": state["report"],
        "pdf_path": state.get("report_path", ""),
        "status": "complete",
    }
    # Extended record — requires columns added via ALTER TABLE migration
    extended_record: dict[str, Any] = {
        **base_record,
        "pdf_url": state.get("pdf_url", ""),
        "audio_url": state.get("audio_url", ""),
        "chart_urls": state.get("chart_urls", []),
    }

    supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
    db_response = None

    # Try with extended columns first; fall back to base schema if columns missing
    for record in (extended_record, base_record):
        try:
            db_response = supabase.table("research_reports").insert(record).execute()
            break
        except Exception as exc:
            err_str = str(exc)
            if "PGRST204" in err_str or "schema cache" in err_str or "column" in err_str.lower():
                # Column not found — retry with base record only
                logger.warning(
                    "[STORAGE] Extended columns not in schema, retrying with base record. (%s)", exc
                )
                if record is base_record:
                    # Both attempts failed
                    return _fail(state, f"[STORAGE] Supabase insert failed: {type(exc).__name__}: {exc}")
            else:
                return _fail(state, f"[STORAGE] Supabase insert failed: {type(exc).__name__}: {exc}")

    if db_response is None:
        return _fail(state, "[STORAGE] Supabase insert produced no response.")

    stored_rows: list[dict[str, Any]] = db_response.data or []
    record_id: str = str(stored_rows[0].get("id", "unknown")) if stored_rows else "unknown"
    logger.info("[STORAGE] Report saved. Record ID: %s", record_id)

    try:
        langfuse_trace(
            step_name="STORAGE",
            input={"record_fields": list(record.keys())},
            output={"record_id": record_id, "status": "persisted"},
        )
    except RuntimeError as exc:
        logger.warning("[STORAGE] Langfuse trace skipped (non-fatal): %s", exc)

    # ── C: Slack notification ─────────────────────────────────────────────────
    try:
        slack_notify(title=state["query"], summary=state["report"])
    except RuntimeError as exc:
        logger.warning("[STORAGE] Slack notification failed (non-fatal): %s", exc)

    return {**state, "status": f"complete:record_id={record_id}"}  # type: ignore[return-value]


def audio_node(state: ResearchState) -> ResearchState:
    """Generate a spoken Executive Summary and dispatch it via Telegram / WhatsApp.

    Pipeline:
    1. Gemini Flash Lite distils the full report into a 200-250 word spoken
       summary (no Markdown, short natural sentences).
    2. Gemini 2.5 Flash Preview TTS converts the text to a WAV file stored
       under ``reports/audio/``.
    3. The WAV is sent to a Telegram chat (``sendAudio``) if credentials are
       configured.
    4. The plain-text summary is sent to WhatsApp (Meta Cloud API) if
       credentials are configured.

    This node is **non-fatal**: every sub-step is wrapped in its own
    ``try/except`` so that audio failures never abort the pipeline.  The
    ``audio_path`` field is set to ``""`` when TTS fails.

    Args:
        state: Current pipeline state with a completed ``report`` field.

    Returns:
        Updated state with ``executive_summary``, ``audio_path``, and
        ``status`` set to ``"audio_complete"``.
    """
    if _is_failed(state):
        return state

    query = state["query"]
    report = state.get("report", "")
    logger.info("[AUDIO] Generating Executive Summary audio.")

    # ── Step 1: Extract spoken-friendly executive summary ─────────────────────
    executive_summary = ""
    try:
        summary_prompt = (
            f"Extract a concise executive summary suitable for spoken audio "
            f"(200-250 words) from this research report about: \"{query}\".\n\n"
            "Rules for the spoken summary:\n"
            "- Use short, natural sentences.\n"
            "- No Markdown, no bullet points, no section headers, no URLs.\n"
            "- Structure: one opening sentence stating the topic, three or four "
            "  body sentences with key findings, one closing sentence with the "
            "  main conclusion.\n"
            f"{_lang_instruction(state)}\n\n"
            f"Report:\n{report[:20_000]}"
        )
        model = genai.GenerativeModel(MODEL_FLASH_LITE)
        resp = model.generate_content(summary_prompt)
        executive_summary = resp.text.strip()
        logger.info("[AUDIO] Executive summary extracted: %d chars.", len(executive_summary))
    except Exception as exc:
        logger.warning("[AUDIO] Summary extraction failed (non-fatal): %s", exc)
        # Graceful degradation: use the raw beginning of the report, strip Markdown
        executive_summary = re.sub(r"[#*\[\]`>]", "", report[:1_500]).strip()

    # ── Step 2: Generate WAV via Gemini TTS REST API ──────────────────────────
    audio_path = ""
    audio_url = ""
    wav_bytes = b""
    if not GEMINI_API_KEY:
        logger.warning("[AUDIO] GEMINI_API_KEY not set — skipping TTS.")
    else:
        try:
            wav_bytes = generate_audio_summary(executive_summary, GEMINI_API_KEY)
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            audio_filename = f"audio_{uuid.uuid4().hex[:8]}_{timestamp}.wav"
            audio_path = str(AUDIO_DIR / audio_filename)
            with open(audio_path, "wb") as fh:
                fh.write(wav_bytes)
            logger.info("[AUDIO] WAV saved: %s (%d bytes)", audio_path, len(wav_bytes))
            # Upload to Supabase Storage for cloud persistence
            audio_url = _supabase_upload("audio", audio_filename, wav_bytes, "audio/wav")
        except Exception as exc:
            logger.warning("[AUDIO] TTS generation failed (non-fatal): %s", exc)
            audio_path = ""

    # ── Step 3: Telegram ──────────────────────────────────────────────────────
    try:
        caption = f"🔬 InsightAgent – {query[:80]}"
        send_telegram_audio(audio_path, caption=caption)
    except RuntimeError as exc:
        logger.warning("[AUDIO] Telegram send failed (non-fatal): %s", exc)

    # ── Step 4: WhatsApp ──────────────────────────────────────────────────────
    try:
        wa_message = (
            f"🔬 *InsightAgent Report*\n\n"
            f"Temat / Topic: {query}\n\n"
            f"{executive_summary}"
        )
        send_whatsapp_text(wa_message)
    except RuntimeError as exc:
        logger.warning("[AUDIO] WhatsApp send failed (non-fatal): %s", exc)

    # ── Langfuse trace ────────────────────────────────────────────────────────
    try:
        langfuse_trace(
            step_name="AUDIO",
            input={"query": query, "summary_chars": len(executive_summary)},
            output={
                "audio_path": audio_path,
                "audio_url": audio_url,
                "audio_bytes": len(wav_bytes),
                "telegram_sent": bool(audio_path),
            },
        )
    except RuntimeError as exc:
        logger.warning("[AUDIO] Langfuse trace skipped (non-fatal): %s", exc)

    return {  # type: ignore[return-value]
        **state,
        "executive_summary": executive_summary,
        "audio_path": audio_path,
        "audio_url": audio_url,
        "status": "audio_complete",
    }


# ── Graph assembly ────────────────────────────────────────────────────────────

def _should_continue(state: ResearchState) -> str:
    """Conditional edge predicate: route to END if the state is failed."""
    return "end" if _is_failed(state) else "continue"


def _build_graph() -> Any:
    """Construct and compile the InsightAgent StateGraph.

    Builds a linear pipeline (PLANNER → RESEARCHER → ANALYST → WRITER →
    STORAGE) with conditional edges after every node except STORAGE so that
    any node failure immediately routes to END.

    Returns:
        A compiled LangGraph ``CompiledGraph`` ready for ``.stream()`` calls.
    """
    graph: StateGraph = StateGraph(ResearchState)

    graph.add_node("PLANNER", planner_node)
    graph.add_node("RESEARCHER", researcher_node)
    graph.add_node("SCORER", scorer_node)
    graph.add_node("ANALYST", analyst_node)
    graph.add_node("VISUALIZER", visualizer_node)
    graph.add_node("WRITER", writer_node)
    graph.add_node("AUDIO", audio_node)
    graph.add_node("STORAGE", storage_node)

    graph.set_entry_point("PLANNER")

    pipeline: list[tuple[str, str]] = [
        ("PLANNER", "RESEARCHER"),
        ("RESEARCHER", "SCORER"),
        ("SCORER", "ANALYST"),
        ("ANALYST", "VISUALIZER"),
        ("VISUALIZER", "WRITER"),
        ("WRITER", "AUDIO"),
        ("AUDIO", "STORAGE"),
    ]
    for src, dst in pipeline:
        graph.add_conditional_edges(
            src,
            _should_continue,
            {"continue": dst, "end": END},
        )

    graph.add_edge("STORAGE", END)
    return graph.compile()


_compiled_graph = _build_graph()


# ── Public API ────────────────────────────────────────────────────────────────

def run_agent(
    query: str,
    language: str = "english",
    user_context: str = "",
) -> Generator[tuple[str, ResearchState], None, None]:
    """Execute the InsightAgent pipeline and stream state snapshots per node.

    Uses LangGraph ``stream_mode="updates"`` to receive per-node state deltas,
    then accumulates them into a full ``ResearchState`` before yielding so
    callers always receive the complete current state.

    Args:
        query: The user's research question or topic.  Must be non-empty.
        language: Output language for the generated report.  Pass
            ``"polski"`` for Polish or ``"english"`` for English.
            Defaults to ``"english"``.

    Yields:
        ``(node_name, full_state)`` tuples after each node completes.
        ``node_name`` is one of ``PLANNER``, ``RESEARCHER``, ``ANALYST``,
        ``WRITER``, ``STORAGE``.

    Raises:
        ValueError: If ``query`` is empty or whitespace-only.
    """
    if not query or not query.strip():
        raise ValueError("Research query must be a non-empty string.")

    initial_state: ResearchState = {
        "query": query.strip(),
        "language": language.strip().lower() or "english",
        "subtasks": [],
        "search_results": [],
        "scraped_content": "",
        "source_scores": {},
        "analysis": "",
        "data_gaps": [],
        "user_context": user_context.strip(),
        "chart_paths": [],
        "chart_urls": [],
        "executive_summary": "",
        "audio_path": "",
        "audio_url": "",
        "report": "",
        "report_path": "",
        "pdf_url": "",
        "status": "starting",
        "error": None,
    }

    logger.info("run_agent: starting pipeline for query '%s'", query)

    accumulated: dict[str, Any] = dict(initial_state)

    for chunk in _compiled_graph.stream(initial_state, stream_mode="updates"):
        for node_name, node_updates in chunk.items():
            accumulated.update(node_updates)
            logger.info(
                "run_agent: node '%s' finished, status='%s'",
                node_name,
                accumulated.get("status"),
            )
            yield node_name, accumulated  # type: ignore[misc]
