# Slack SQL Bot

A **Slack** app that answers natural-language questions by running **SQL** against a local **SQLite** database (`synthetic_startup.sqlite`), using an **OpenAI**-powered agent (**LangGraph** + **LangChain** SQL toolkit). Answers are grounded in query results, not hard-coded.

---

## Features

- **Socket Mode** — No public HTTP URL required; the bot connects outbound to Slack over WebSocket.
- **@mentions** — Users tag the bot; it replies in the same channel/thread.
- **SQL agent** — `create_agent` + `SQLDatabaseToolkit`: list tables, inspect schema, check queries, run `SELECT`s (and similar) on SQLite.
- **Thread memory** — `MemorySaver` checkpoint keyed by `channel` + Slack **thread root** so follow-ups in the same thread keep context.
- **Loading UX** — Short placeholder message, then `chat_update` with the final answer.
- **Slack formatting** — Final reply uses **Block Kit** + Slack **mrkdwn** (headers from `###`, bold from `**` converted for Slack).
- **Long text from DB** — `SQLDatabase` uses `max_string_length=8000` so large `content_text` fields are not truncated to the LangChain default (300 chars).
- **FTS safety** — Internal FTS5 shadow tables are **ignored** so the agent does not run invalid `SELECT` against them.
- **Debug logging** — LangGraph `debug` prints tool/graph steps to **stderr** (terminal). Toggle with `SLACK_SQL_AGENT_DEBUG`.

---

## Architecture (simple)

1. Slack sends an **app_mention** event over Socket Mode.
2. **Bolt** handles it in a **background thread** (so Slack stays responsive).
3. The user message is passed to a **LangGraph** graph built with **`create_agent`**, with a **system prompt** tuned for this schema (customers, artifacts, FTS, implementations, etc.).
4. The **LLM** loops: propose tool calls → **SQL tools** run on SQLite → results return → repeat until the model returns a final text answer (no more tool calls).
5. The bot **updates** the Slack message with that answer (blocks + fallback `text`).

**External dependencies:** Slack API, OpenAI API, local SQLite file.

---

## Repository layout

```
Applied AI/
├── synthetic_startup.sqlite    # Database (expected next to slack-ai-bot/)
└── slack-ai-bot/
    ├── app.py                  # Main application
    ├── requirements.txt        # Python dependencies
    ├── .env                    # Your secrets (create locally; do not commit)
    └── .env.example            # Template for .env
```

The app resolves the DB path as:

`Path(__file__).resolve().parent.parent / "synthetic_startup.sqlite"`

So **`synthetic_startup.sqlite` must live in the parent folder** of `slack-ai-bot` (the `Applied AI` directory in this repo layout).

---

## Prerequisites

- **Python 3.10+** (3.10 used in development)
- A **Slack app** with:
  - **Socket Mode** enabled
  - **Bot Token** with scopes such as `app_mentions:read`, `chat:write`, `channels:history` (and `channels:read` if needed for your workspace)
  - **App-Level Token** with `connections:write` for Socket Mode
  - **Event Subscriptions** → **Subscribe to bot events**: `app_mention`
- **OpenAI API key** with access to the model configured in code (`gpt-4o` in `app.py`)
- **`synthetic_startup.sqlite`** in the correct path (see above)

---

## Setup steps

### 1. Clone or copy the project

Ensure you have both `slack-ai-bot/` and `synthetic_startup.sqlite` under the same parent directory (e.g. `Applied AI/`).

### 2. Create a virtual environment (recommended)

```bash
cd slack-ai-bot
python3 -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Edit **`.env`** and set:

| Variable | Description |
|----------|-------------|
| `SLACK_BOT_TOKEN` | Bot User OAuth Token (`xoxb-...`) |
| `SLACK_APP_TOKEN` | App-level token for Socket Mode (`xapp-...`) |
| `OPENAI_API_KEY` | OpenAI API key |

Optional:

| Variable | Description |
|----------|-------------|
| `SLACK_SQL_AGENT_DEBUG` | Set to `0`, `false`, `no`, or `off` to disable LangGraph debug traces on the terminal. Default is on. |

**Security:** Never commit `.env` or share tokens. If tokens were ever exposed, **revoke and rotate** them in Slack and OpenAI.

### 5. macOS SSL (if Slack HTTPS fails)

The app uses **certifi** for TLS when creating `WebClient`. If you still see SSL errors, ensure `certifi` is installed and your Python can reach Slack’s API.

### 6. Invite the bot to a channel

In Slack: `/invite @YourBotName` in the channel where you want to use it.

### 7. Run the bot

```bash
cd slack-ai-bot
source venv/bin/activate   # if using venv
python app.py
```

You should see something like:

- `SQL Bot is waking up...`
- LangGraph debug on/off message
- `Bolt app is running!`

### 8. Use it

Post a message that **@mentions** the bot, e.g.:

`@YourBot what SCIM fields were conflicting at Aureum?`

Reply **in the same thread** for follow-up questions so **thread memory** applies.

---

## How thread memory works

- **Checkpoint key:** `thread_id = f"{channel}:{root_ts}"`
- **New** top-level mention → new `root_ts` → new conversation state.
- **Reply** in an existing thread → same `thread_ts` / root → same state.

---

## Troubleshooting

| Issue | What to check |
|--------|----------------|
| Bot does not respond | Socket Mode on? App token correct? Bot invited? `app_mention` subscribed? |
| `401` / auth errors | `SLACK_BOT_TOKEN` / `SLACK_APP_TOKEN` |
| OpenAI errors | `OPENAI_API_KEY`, billing, model access |
| Empty or wrong SQL answers | See terminal debug logs; widen queries; check `customers.region` exact strings; use `implementations` + `notes` for cohort questions |
| “No such table” / FTS errors | DB path; ensure `synthetic_startup.sqlite` is beside `slack-ai-bot`’s parent folder |
| SSL errors (macOS) | `certifi` installed; try system Python vs python.org build |

---

## Customization

- **Model / temperature:** `ChatOpenAI` in `app.py`
- **System instructions:** `SYSTEM_PROMPT` string in `app.py`
- **Loading message:** `handle_ai_query` → `say(..., text=...)`
- **Slack blocks header:** `"Answer"` block in `chat_update` section

---

## License / data

- Application code: your project license (add a `LICENSE` file if needed).
- `synthetic_startup.sqlite` is **synthetic** demo data for assignments / evals, not production PII.

---

## Quick reference — environment variables

```
SLACK_BOT_TOKEN   # required
SLACK_APP_TOKEN   # required
OPENAI_API_KEY    # required
SLACK_SQL_AGENT_DEBUG  # optional; 0/false/no/off to silence debug
```
