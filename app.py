"""
InsightAgent — Streamlit dashboard.

Provides a real-time research interface with a live node pipeline status
panel, MCP tool call activity log, prominent error surfacing, and a final
report viewer with PDF download.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

import streamlit as st
from dotenv import load_dotenv

from agent import ResearchState, run_agent

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

NODE_ORDER: list[str] = [
    "PLANNER", "RESEARCHER", "SCORER", "ANALYST", "VISUALIZER", "WRITER", "AUDIO", "STORAGE"
]

NODE_DESCRIPTIONS: dict[str, str] = {
    "PLANNER":    "Planowanie podzadań",
    "RESEARCHER": "Wyszukiwanie i scraping",
    "SCORER":     "Trust score źródeł",
    "ANALYST":    "Synteza wyników",
    "VISUALIZER": "Generowanie wykresów",
    "WRITER":     "Raport & PDF",
    "AUDIO":      "Audio + Telegram/WhatsApp",
    "STORAGE":    "Zapis do bazy + Slack",
}

STATUS_TO_NODE: dict[str, str] = {
    "planning_complete":       "PLANNER",
    "research_complete":       "RESEARCHER",
    "scoring_complete":        "SCORER",
    "analysis_complete":       "ANALYST",
    "visualization_complete":  "VISUALIZER",
    "writing_complete":        "WRITER",
    "audio_complete":          "AUDIO",
}


def _completed_node_from_status(status: str) -> Optional[str]:
    """Map a pipeline status string to its corresponding node name."""
    for key, node in STATUS_TO_NODE.items():
        if key in status:
            return node
    if status.startswith("complete"):
        return "STORAGE"
    return None


# ── UI component renderers ────────────────────────────────────────────────────

def render_pipeline_status(
    container: Any,
    completed: list[str],
    active: Optional[str],
    failed: Optional[str],
) -> None:
    """Render the live node pipeline status panel into ``container``.

    Args:
        container: A Streamlit container or placeholder to render into.
        completed: Node names that have finished successfully.
        active: Node name currently executing (shown as in-progress).
        failed: Node name that raised an error (shown in red).
    """
    with container:
        st.markdown("### Pipeline Progress")
        cols = st.columns(len(NODE_ORDER))
        for idx, node in enumerate(NODE_ORDER):
            with cols[idx]:
                if node == failed:
                    st.error(f"✗ {node}")
                elif node in completed:
                    st.success(f"✓ {node}")
                elif node == active:
                    st.warning(f"⟳ {node}")
                else:
                    st.info(f"◌ {node}")
                st.caption(NODE_DESCRIPTIONS[node])


def render_tool_calls(container: Any, tool_log: list[dict[str, Any]]) -> None:
    """Render the MCP tool call activity log into ``container``.

    Displays the most recent 20 entries in reverse-chronological order as
    collapsible expanders showing the tool name, summary, and JSON payloads.

    Args:
        container: A Streamlit container to render into.
        tool_log: Ordered list of tool call dicts with keys ``tool``,
            ``summary``, ``status``, ``input``, and ``output``.
    """
    with container:
        st.markdown("### Tool Call Activity")
        if not tool_log:
            st.caption("No tool calls recorded yet.")
            return
        for entry in reversed(tool_log[-20:]):
            icon = "✓" if entry["status"] == "success" else "✗"
            label = f"{icon} **{entry['tool']}** — {entry['summary']}"
            with st.expander(label, expanded=False):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**Input**")
                    st.json(entry.get("input", {}))
                with col_b:
                    st.markdown("**Output**")
                    st.json(entry.get("output", {}))


# ── Tool log population helpers ───────────────────────────────────────────────

def _sync_tool_log(
    node_name: str,
    state: ResearchState,
    tool_log: list[dict[str, Any]],
    logged_tools: set[str],
) -> None:
    """Append new tool call entries to ``tool_log`` based on state changes.

    Infers tool invocations from the current node name and state fields
    rather than requiring the agent to explicitly pass events, keeping the
    agent and UI decoupled.

    Args:
        node_name: The node that just completed.
        state: The full accumulated pipeline state after the node.
        tool_log: Mutable list to append new entries to.
        logged_tools: Mutable set of already-logged entry keys to avoid dupes.
    """
    if node_name == "RESEARCHER":
        search_results = state.get("search_results", [])
        if search_results and "parallel_search" not in logged_tools:
            tool_log.append(
                {
                    "tool": "parallel_search",
                    "summary": f"{len(search_results)} results across {len(state.get('subtasks', []))} sub-tasks",
                    "status": "success",
                    "input": {
                        "subtask_count": len(state.get("subtasks", [])),
                        "subtasks": state.get("subtasks", []),
                    },
                    "output": {
                        "result_count": len(search_results),
                        "sample_urls": [r["url"] for r in search_results[:3]],
                    },
                }
            )
            logged_tools.add("parallel_search")

        scraped = state.get("scraped_content", "")
        if scraped and "firecrawl_scrape" not in logged_tools:
            tool_log.append(
                {
                    "tool": "firecrawl_scrape",
                    "summary": f"{len(scraped):,} chars scraped from top URLs",
                    "status": "success",
                    "input": {
                        "url_count": len(
                            [r for r in search_results if r.get("url")]
                        )
                    },
                    "output": {"total_chars": len(scraped)},
                }
            )
            logged_tools.add("firecrawl_scrape")

    if node_name in ("PLANNER", "ANALYST", "WRITER") and f"gemini_{node_name}" not in logged_tools:
        model_version = "gemini-1.5-flash" if node_name == "PLANNER" else "gemini-1.5-pro"
        tool_log.append(
            {
                "tool": f"Gemini ({model_version})",
                "summary": f"{node_name} generation complete",
                "status": "success",
                "input": {"node": node_name, "query": state.get("query", "")},
                "output": {"status": state.get("status", "")},
            }
        )
        logged_tools.add(f"gemini_{node_name}")

    if node_name == "STORAGE" and "supabase_insert" not in logged_tools:
        tool_log.append(
            {
                "tool": "Supabase",
                "summary": "Report record inserted",
                "status": "success",
                "input": {"table": "research_reports"},
                "output": {"status": state.get("status", "")},
            }
        )
        logged_tools.add("supabase_insert")


# ── Main dashboard ────────────────────────────────────────────────────────────

def main() -> None:
    """Entry point for the InsightAgent Streamlit dashboard."""
    st.set_page_config(
        page_title="InsightAgent",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ── Page header ───────────────────────────────────────────────────────────
    st.title("🔬 InsightAgent")
    st.markdown(
        "_Autonomous research powered by **Gemini 1.5 Pro**, "
        "**LangGraph**, **Brave Search**, and **Firecrawl**_"
    )
    st.divider()

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Configuration")

        st.markdown("**🌐 Report language**")
        language_choice: str = st.radio(
            label="Report language",
            options=["Polski 🇵🇱", "English 🇬🇧"],
            index=0,
            label_visibility="collapsed",
        )
        language: str = "polski" if language_choice.startswith("Polski") else "english"

        st.divider()
        st.markdown(
            "Populate a `.env` file in the project root with:\n\n"
            "```\n"
            "GEMINI_API_KEY=\n"
            "SERPER_API_KEY=\n"
            "FIRECRAWL_API_KEY=\n"
            "SUPABASE_URL=\n"
            "SUPABASE_KEY=\n"
            "LANGFUSE_PUBLIC_KEY=\n"
            "LANGFUSE_SECRET_KEY=\n"
            "```"
        )
        st.divider()
        slack_webhook: str = st.text_input(
            "🔔 Slack Webhook URL (opcjonalnie)",
            value=os.getenv("SLACK_WEBHOOK_URL", ""),
            type="password",
            placeholder="https://hooks.slack.com/services/...",
            help="Jeśli podany, po zakończeniu badania zostanie wysłane powiadomienie na Slacka.",
        )
        if slack_webhook:
            os.environ["SLACK_WEBHOOK_URL"] = slack_webhook

        st.divider()
        st.markdown("**🔊 Telegram (audio Executive Summary)**")
        telegram_token: str = st.text_input(
            "Telegram Bot Token",
            value=os.getenv("TELEGRAM_BOT_TOKEN", ""),
            type="password",
            placeholder="1234567890:ABCdef...",
            help="Utwórz bota przez @BotFather i wklej token.",
        )
        telegram_chat: str = st.text_input(
            "Telegram Chat ID",
            value=os.getenv("TELEGRAM_CHAT_ID", ""),
            placeholder="-1001234567890",
            help="ID czatu / grupy / kanału (może być ujemne dla grup).",
        )
        if telegram_token:
            os.environ["TELEGRAM_BOT_TOKEN"] = telegram_token
        if telegram_chat:
            os.environ["TELEGRAM_CHAT_ID"] = telegram_chat

        st.markdown("**💬 WhatsApp (tekst Executive Summary)**")
        wa_token: str = st.text_input(
            "WhatsApp Access Token",
            value=os.getenv("WHATSAPP_TOKEN", ""),
            type="password",
            placeholder="EAAxxxxxxx...",
            help="Token z Meta Developer Console → WhatsApp → API Setup.",
        )
        wa_phone_id: str = st.text_input(
            "Phone Number ID",
            value=os.getenv("WHATSAPP_PHONE_NUMBER_ID", ""),
            placeholder="123456789012345",
        )
        wa_to: str = st.text_input(
            "Odbiorca (numer WhatsApp)",
            value=os.getenv("WHATSAPP_TO_NUMBER", ""),
            placeholder="+48600123456",
        )
        if wa_token:
            os.environ["WHATSAPP_TOKEN"] = wa_token
        if wa_phone_id:
            os.environ["WHATSAPP_PHONE_NUMBER_ID"] = wa_phone_id
        if wa_to:
            os.environ["WHATSAPP_TO_NUMBER"] = wa_to

        st.divider()
        st.caption("PDF i wykresy zapisywane do `./reports/`")
        st.caption("Supabase table: `research_reports`")

    # ── Query input row ───────────────────────────────────────────────────────
    query: str = st.text_area(
        "Research Query",
        placeholder="np. Jakie są najnowsze osiągnięcia w dziedzinie baterii półprzewodnikowych?",
        key="query_input",
        height=100,
        label_visibility="collapsed",
    )
    run_clicked: bool = st.button(
        "▶ Run Research", type="primary", use_container_width=True
    )

    # ── D: Human-in-the-loop context ─────────────────────────────────────────
    with st.expander("➕ Dodaj własny kontekst (opcjonalnie — D: Human-in-the-loop)", expanded=False):
        user_context: str = st.text_area(
            "Dodatkowe informacje lub dane, których agent może nie znaleźć w internecie:",
            placeholder="np. Dane z oferty audytora: cena 12 000 PLN za audyt ISO 27001 dla firm 50-100 pracowników.",
            height=100,
            key="user_context_input",
        )

    if not run_clicked:
        st.info(
            "Enter a research query above and click **Run Research** to start "
            "the autonomous pipeline."
        )
        return

    if not query.strip():
        st.warning("Please enter a research query before clicking **Run Research**.")
        return

    # ── Execution layout ──────────────────────────────────────────────────────
    st.divider()
    pipeline_placeholder = st.empty()
    progress_placeholder = st.empty()

    tool_calls_section = st.container()
    error_placeholder = st.empty()
    results_section = st.container()

    completed_nodes: list[str] = []
    active_node: Optional[str] = "PLANNER"
    failed_node: Optional[str] = None
    tool_log: list[dict[str, Any]] = []
    logged_tools: set[str] = set()
    final_state: Optional[ResearchState] = None

    # Initial render before first node fires
    render_pipeline_status(pipeline_placeholder, completed_nodes, active_node, failed_node)
    progress_placeholder.progress(0.0, text="Initialising agent…")

    start_time = time.monotonic()

    try:
        for node_name, state in run_agent(query, language=language, user_context=user_context):
            final_state = state
            error: Optional[str] = state.get("error")

            if error:
                # Surface the error prominently and stop rendering further progress.
                for node in NODE_ORDER:
                    if f"[{node}]" in error:
                        failed_node = node
                        break
                active_node = None
                render_pipeline_status(
                    pipeline_placeholder, completed_nodes, active_node, failed_node
                )
                with error_placeholder:
                    st.error(
                        f"**Pipeline error in {failed_node or 'unknown node'}**\n\n"
                        f"```\n{error}\n```"
                    )
                progress_placeholder.empty()
                logger.error("Agent pipeline error: %s", error)
                break

            # Mark current node as completed and advance active pointer.
            current_status: str = state.get("status", "")
            completed_node = _completed_node_from_status(current_status)
            if completed_node and completed_node not in completed_nodes:
                completed_nodes.append(completed_node)
                node_idx = NODE_ORDER.index(completed_node)
                active_node = (
                    NODE_ORDER[node_idx + 1]
                    if node_idx + 1 < len(NODE_ORDER)
                    else None
                )
                progress_fraction = (node_idx + 1) / len(NODE_ORDER)
                elapsed = time.monotonic() - start_time
                progress_placeholder.progress(
                    progress_fraction,
                    text=f"✓ {completed_node} completed ({elapsed:.1f}s elapsed)",
                )

            _sync_tool_log(node_name, state, tool_log, logged_tools)

            render_pipeline_status(
                pipeline_placeholder, completed_nodes, active_node, failed_node
            )
            render_tool_calls(tool_calls_section, tool_log)

    except ValueError as exc:
        with error_placeholder:
            st.error(f"**Input error:** {exc}")
        progress_placeholder.empty()
        return
    except Exception as exc:
        with error_placeholder:
            st.error(
                f"**Unexpected error during agent run:**\n\n"
                f"`{type(exc).__name__}: {exc}`"
            )
        progress_placeholder.empty()
        logger.exception("Unhandled exception in Streamlit run loop")
        return

    # ── Final results display ─────────────────────────────────────────────────
    if final_state and not final_state.get("error"):
        elapsed_total = time.monotonic() - start_time
        progress_placeholder.progress(
            1.0,
            text=f"Research complete in {elapsed_total:.1f}s",
        )
        render_pipeline_status(pipeline_placeholder, NODE_ORDER, None, None)

        with results_section:
            st.divider()

            # ── E: Source Trust Scores ────────────────────────────────────
            source_scores: dict[str, int] = final_state.get("source_scores", {})
            if source_scores:
                with st.expander(f"🔒 Wiarygodność źródeł — Trust Scores (E) [{len(source_scores)} źródeł]", expanded=False):
                    sorted_sources = sorted(source_scores.items(), key=lambda x: -x[1])
                    for url, sc in sorted_sources:
                        bar_color = "green" if sc >= 70 else "orange" if sc >= 40 else "red"
                        st.markdown(
                            f"<small><b style='color:{bar_color}'>{sc}%</b> &nbsp;"
                            f"<a href='{url}' target='_blank'>{url[:80]}</a></small>",
                            unsafe_allow_html=True,
                        )

            # ── D: Data gaps ──────────────────────────────────────────────
            data_gaps: list[str] = final_state.get("data_gaps", [])
            if data_gaps:
                with st.expander(f"⚠️ Luki w danych zidentyfikowane przez agenta (D) [{len(data_gaps)}]", expanded=True):
                    for gap in data_gaps:
                        st.warning(f"• {gap}")
                    st.info(
                        "Możesz uzupełnić te informacje w polu **'Dodaj własny kontekst'** "
                        "powyżej i uruchomić badanie ponownie."
                    )

            st.divider()

            # ── A: Charts ─────────────────────────────────────────────────
            chart_paths: list[str] = final_state.get("chart_paths", [])
            chart_urls: list[str] = final_state.get("chart_urls", [])
            # Prefer local files; fall back to Supabase Storage URLs
            chart_sources = [
                cp for cp in chart_paths if Path(cp).exists()
            ] or chart_urls
            if chart_sources:
                st.markdown("### 📊 Wizualizacje danych")
                chart_cols = st.columns(min(len(chart_sources), 2))
                for i, src in enumerate(chart_sources):
                    with chart_cols[i % 2]:
                        st.image(src, use_container_width=True)
                st.divider()

            # ── Audio Executive Summary ───────────────────────────────────
            audio_path: str = final_state.get("audio_path", "")
            audio_url: str = final_state.get("audio_url", "")
            executive_summary: str = final_state.get("executive_summary", "")
            has_local_audio = audio_path and Path(audio_path).exists()

            if has_local_audio or audio_url or executive_summary:
                st.markdown("### 🔊 Executive Summary — Audio")

            if has_local_audio:
                with open(audio_path, "rb") as _af:
                    wav_data = _af.read()
                st.audio(wav_data, format="audio/wav")
                st.download_button(
                    label="📥 Pobierz audio WAV",
                    data=wav_data,
                    file_name=Path(audio_path).name,
                    mime="audio/wav",
                )
            elif audio_url:
                # Cloud deployment: local file gone — link to Supabase Storage
                st.audio(audio_url)
                st.markdown(f"[📥 Pobierz audio WAV]({audio_url})")

            if executive_summary:
                with st.expander("📄 Tekst Executive Summary", expanded=not has_local_audio and not audio_url):
                    st.markdown(executive_summary)

            if has_local_audio or audio_url or executive_summary:
                st.divider()

            # ── Report ────────────────────────────────────────────────────
            st.markdown("## Raport badawczy")
            report_text: str = final_state.get("report", "")
            if report_text:
                with st.container():
                    st.markdown(report_text)
            else:
                st.warning("Raport nie został wygenerowany.")

            st.divider()

            # ── PDF download ──────────────────────────────────────────────
            report_path: str = final_state.get("report_path", "")
            pdf_url: str = final_state.get("pdf_url", "")
            pdf_file = Path(report_path) if report_path else None

            if pdf_file and pdf_file.exists():
                with open(pdf_file, "rb") as fh:
                    pdf_bytes = fh.read()
                st.download_button(
                    label="📥 Pobierz raport PDF",
                    data=pdf_bytes,
                    file_name=pdf_file.name,
                    mime="application/pdf",
                    type="primary",
                )
            elif pdf_url:
                # Cloud deployment: local file gone — link to Supabase Storage
                st.markdown(
                    f'<a href="{pdf_url}" target="_blank" style="'
                    "display:inline-block;padding:0.5rem 1.2rem;"
                    "background:#6366f1;color:white;border-radius:0.4rem;"
                    'text-decoration:none;font-weight:600;">📥 Pobierz raport PDF</a>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("PDF zostanie wygenerowany po zakończeniu badania.")

            # ── Debug state viewer ────────────────────────────────────────
            with st.expander("🔍 Raw Agent State (debug)", expanded=False):
                display_state: dict[str, Any] = {
                    k: v for k, v in final_state.items() if k != "scraped_content"
                }
                if "scraped_content" in final_state:
                    display_state["scraped_content"] = (
                        f"[{len(final_state['scraped_content']):,} chars — "
                        "omitted for display]"
                    )
                st.json(display_state)


if __name__ == "__main__":
    main()
