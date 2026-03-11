# InsightAgent 🔬

An autonomous AI research agent that takes a query, searches the web, analyses sources, and delivers a structured report — complete with PDF export, data visualisations, and a spoken audio summary.

## What it does

1. **Plans** the research by breaking the query into focused sub-tasks
2. **Searches** the web via Serper.dev and scrapes full page content with Firecrawl
3. **Scores** each source for credibility (0–100 trust score based on domain heuristics)
4. **Analyses** all gathered content using Gemini Flash
5. **Visualises** key numerical data as bar charts (matplotlib)
6. **Writes** a structured Markdown report and renders it as a PDF
7. **Narrates** an Executive Summary using Gemini 2.5 Flash TTS and sends it to Telegram / WhatsApp
8. **Stores** the report in Supabase (text + PDF/audio/chart public URLs)

## Tech stack

| Layer | Technology |
|---|---|
| LLM | Google Gemini 2.5 Flash / Gemini Flash |
| Agent orchestration | LangGraph |
| UI | Streamlit |
| PDF generation | FPDF2 |
| Database | Supabase (PostgreSQL + Storage) |
| Observability | Langfuse |
| Web search | Serper.dev |
| Web scraping | Firecrawl |
| Charts | Matplotlib |
| Notifications | Slack webhook, Telegram Bot API, WhatsApp Cloud API |

## Quick start

```bash
# 1. Clone the repo
git clone https://github.com/mjmurawski/InsightAgent.git
cd InsightAgent

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure secrets
cp .env.example .env   # fill in your API keys

# 4. Run
python -m streamlit run app.py
```

## Environment variables

| Variable | Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | ✅ | [Google AI Studio](https://aistudio.google.com/app/apikey) |
| `SERPER_API_KEY` | ✅ | [serper.dev](https://serper.dev/api-key) |
| `FIRECRAWL_API_KEY` | ✅ | [firecrawl.dev](https://www.firecrawl.dev/app/api-keys) |
| `SUPABASE_URL` | ✅ | Supabase project URL |
| `SUPABASE_KEY` | ✅ | Supabase anon/public key |
| `LANGFUSE_PUBLIC_KEY` | ✅ | [Langfuse](https://cloud.langfuse.com) |
| `LANGFUSE_SECRET_KEY` | ✅ | Langfuse |
| `SLACK_WEBHOOK_URL` | ☑️ | Slack incoming webhook |
| `TELEGRAM_BOT_TOKEN` | ☑️ | [@BotFather](https://t.me/botfather) token |
| `TELEGRAM_CHAT_ID` | ☑️ | Target chat / group ID |
| `WHATSAPP_TOKEN` | ☑️ | Meta WhatsApp Cloud API token |
| `WHATSAPP_PHONE_NUMBER_ID` | ☑️ | Meta phone number ID |
| `WHATSAPP_TO_NUMBER` | ☑️ | Recipient WhatsApp number |

## Supabase setup

Create a table and three storage buckets:

```sql
-- Table
CREATE TABLE research_reports (
  id              bigserial PRIMARY KEY,
  query           text,
  timestamp       timestamptz,
  subtask_count   int,
  source_urls     text[],
  report_text     text,
  pdf_path        text DEFAULT '',
  pdf_url         text DEFAULT '',
  audio_url       text DEFAULT '',
  chart_urls      text[] DEFAULT '{}',
  status          text
);

-- If the table already exists, add the new columns:
ALTER TABLE research_reports
  ADD COLUMN IF NOT EXISTS pdf_url    text DEFAULT '',
  ADD COLUMN IF NOT EXISTS audio_url  text DEFAULT '',
  ADD COLUMN IF NOT EXISTS chart_urls text[] DEFAULT '{}';
```

Storage buckets (set each to **Public**): `reports` · `charts` · `audio`

## Deploying to Streamlit Community Cloud

1. Fork / push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
3. Select the repo, branch `main`, file `app.py`
4. Set **Python version** to **3.11**
5. In **Advanced settings → Secrets** paste all required environment variables
6. Click **Deploy**

## Pipeline

```
PLANNER → RESEARCHER → SCORER → ANALYST → VISUALIZER → WRITER → AUDIO → STORAGE
```

## License

MIT
