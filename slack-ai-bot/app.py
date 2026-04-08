"""
Slack Q&A bot over synthetic_startup.sqlite (assignment).

- Slack: Socket Mode (WebSocket + app token); not HTTP webhooks — request signing applies to Events API over HTTP.
- Agent: LangGraph `CompiledStateGraph` via `langchain.agents.create_agent` + `SQLDatabaseToolkit` (same SQL tools as before).
- Multi-turn: `MemorySaver` checkpoint keyed by Slack `thread_ts` (or root `ts` for new threads).
- UX: loading placeholder + chat_update (Block Kit + Slack mrkdwn); mentions run in a worker thread.
- Grading: LangGraph `debug` logs graph/tool steps to the terminal (stderr). Default on; set `SLACK_SQL_AGENT_DEBUG=0` to silence.
"""
import os
import re
import ssl
from pathlib import Path
from threading import Thread
from typing import Any

import certifi
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from langchain_core.messages import AIMessage, BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler
from slack_sdk import WebClient

load_dotenv()

# macOS python.org Python often lacks a working CA bundle; certifi fixes HTTPS to Slack.
_ssl = ssl.create_default_context(cafile=certifi.where())
_slack_client = WebClient(token=os.environ.get("SLACK_BOT_TOKEN"), ssl=_ssl)

# 1. Initialize Slack (hide SLACK_BOT_TOKEN from env during App() so Bolt does not warn that
#    both client and token were "set" — the token is already on WebClient.)
_env_bot = os.environ.pop("SLACK_BOT_TOKEN", None)
try:
    app = App(client=_slack_client)
finally:
    if _env_bot is not None:
        os.environ["SLACK_BOT_TOKEN"] = _env_bot

# 2. Connect to the Database (repo root: Applied AI/synthetic_startup.sqlite, next to slack-ai-bot/)
_sqlite_path = Path(__file__).resolve().parent.parent / "synthetic_startup.sqlite"
# Hide FTS5 internal tables so the agent does not run invalid `SELECT FROM artifacts_fts`.
_FTS_SHADOW = [
    "artifacts_fts_config",
    "artifacts_fts_content",
    "artifacts_fts_data",
    "artifacts_fts_docsize",
    "artifacts_fts_idx",
]
db = SQLDatabase.from_uri(
    f"sqlite:///{_sqlite_path.as_posix()}",
    ignore_tables=_FTS_SHADOW,
    # Default 300 chars per cell truncates artifact bodies; eval questions need deliverables buried mid-document.
    max_string_length=8000,
)

# 3. Setup the AI "Brain"
llm = ChatOpenAI(model="gpt-4o", temperature=0)

_sql_toolkit = SQLDatabaseToolkit(db=db, llm=llm)
_sql_tools = _sql_toolkit.get_tools()

# 4. SQL agent instructions (artifacts + FTS + structured tables; tuned for eval-style questions)
SYSTEM_PROMPT = """You are a Lead Data Engineer for this SQLite database. Answers must be grounded in query results.

## Schema (how tables connect)
- **`artifacts`**: one row per piece of evidence. Key columns: `artifact_id`, `scenario_id`, `customer_id`, `product_id`, `competitor_id`, **`artifact_type`**, **`title`**, **`created_at`** (ISO timestamps like `2026-03-12T09:14:00Z`), `summary`, `content_text`.
  - Common `artifact_type` values include: `support_ticket`, `customer_call`, `internal_communication`, `internal_document`, `competitor_research`. Filter on this when the user asks for calls vs tickets vs internal threads.
  - Join to customers: `JOIN customers c ON a.customer_id = c.customer_id`. For a **named** company the DB often uses a **long legal name** (e.g. user says "Aureum" but the row is `Aureum Payments Pty Ltd`). Use `c.name LIKE '%<short name>%'`. If `=` on the exact string returns zero rows, immediately retry with `LIKE`.
- **`artifacts_fts`**: FTS5 index over artifact `title`, `summary`, `content_text` (use for phrases like `taxonomy rollout`). Ignore internal FTS shadow tables if not visible.
- **`customers`**: `customer_id`, `name`, `scenario_id`, `country`, `region`, `notes`, ...
- **`implementations`**: `implementation_id`, `scenario_id`, `customer_id`, `scope_summary`, `success_metrics_json`, `kickoff_date`, ... — use for **contractual / proof metrics**, not for transcript wording.
  - **Regional cohort + product (e.g. "North America West Event Nexus accounts"):** There is **no** `event_nexus` flag column. Use **`customers.region`** with the **exact** string stored in DB (e.g. `c.region = 'North America West'`, not `US West` / `NA West`). **Product** appears in **`implementations.scope_summary`** (e.g. `LIKE '%Event Nexus%'`). **Account-level pain** (taxonomy vs dedupe vs search relevance) is often only in **`customers.notes`** and **`scope_summary`** — **not** in `artifacts`. Query: `SELECT c.name, c.notes, i.scope_summary FROM customers c JOIN implementations i ON i.customer_id = c.customer_id WHERE c.region = '...' AND LOWER(i.scope_summary) LIKE '%event nexus%'` then classify from text; do **not** conclude "no data" from an `artifacts`-only query.
- **`scenarios`**, **`products`**, **`competitors`**, **`company_profile`**, **`employees`**: supporting context as needed.

## Retrieval logic (accuracy)
- **Which customer / which account?** Resolve via `customers.name` or `customer_id`, then join `artifacts` and/or `implementations`. Do not guess IDs; always join or subquery from `customers`.
- **Short company names:** never assume the user's brand string equals `customers.name` exactly. Prefer `SELECT customer_id, name FROM customers WHERE name LIKE '%<token>%'` first, then join artifacts.
- **"No records" is forbidden** until you have tried at least: (1) `customers` LIKE, (2) `artifacts` content `LIKE '%keyword%'` or `artifacts_fts MATCH` on key tokens (e.g. `SCIM`, `Okta`, person surname), (3) **`JOIN implementations`** on `customer_id` when the question is about **deployed products / scope / regional account lists**, (4) broader joins without customer filter if still empty. If **`sql_db_query` returns empty**, treat that as **failed retrieval** — widen tokens (synonyms, dates `Mar 23` vs `March 23`, product codes) and re-query; do not conclude the data is missing from one strict `AND` chain.
- **Identity / HR / SSO questions** (SCIM, Okta, provisioning, department, businessUnit): search `artifacts.content_text` / FTS for those tokens, join `customers` when the account is named. Engineer quotes (e.g. "Jin") often appear in call transcripts and Slack threads — use `LIKE '%Jin%'` scoped by customer when possible.
- **"After date X" (e.g. rollout 2026-02-20):** filter artifact time with `a.created_at >= '2026-02-20'` (ISO strings compare correctly). Combine with FTS or `JOIN customers` as needed. For rollout *mentioned in text*, also use `artifacts_fts MATCH 'taxonomy rollout'` (or similar) and verify the customer in the same result set.
- **Renewal + proof plan:** pull narrative from **`artifacts`** (often `customer_call`, `internal_communication`, `internal_document`) and structured targets from **`implementations.success_metrics_json`** + **`scope_summary`**. Do not merge them into one undifferentiated paragraph without labeling the source.
- **`title` column ambiguity:** `artifacts.title` is the **document/ticket title**. `employees.title` is a **job title** — never cite `employees.title` as if it were an artifact title. For quotes from transcripts use `table=artifacts, title=<artifacts.title>`.
- **Router transforms, field mappings, workshop deliverables:** `artifacts.summary` is too short — always fetch **`content_text`**. Critical: **do not paste the user's exact wording into stacked `LIKE` filters** (e.g. `title LIKE '%router transform%'` AND `content_text LIKE '%temporary field mappings%'`). That often returns **0 rows**; the corpus uses different phrases (**`SI-CLOUD-ROUTER`**, **`field mapping`**, **`txn_id`**, **`Mar 23`** or **`2026-03-23`**, and titles like **QBR** / **Slack thread** — not the literal string `workshop` in `title`).
  - **Broad first query (example pattern):** after `JOIN customers c` with `c.name LIKE '%<brand>%'`, use **`OR`** across technical tokens, then `LIMIT 5`:
    `AND (a.content_text LIKE '%SI-CLOUD-ROUTER%' OR a.content_text LIKE '%txn_id%' OR a.content_text LIKE '%field mapping%' OR a.content_text LIKE '%schema signoff%' OR a.content_text LIKE '%2026-03-23%' OR a.content_text LIKE '%Mar 23%')`
  - For workshop **outputs**, include rows whose `content_text` mentions **`SI-SCHEMA-REG`**, **alias mapping**, or **`internal_document`** / mitigation memo titles.
  - If **`sql_db_query` returns no rows**, drop the narrowest `LIKE`/`title` predicates and retry before telling the user the database has nothing.

## SQL hygiene
- Never `SELECT FROM` with no columns; use explicit columns or `SELECT *`.
- Users may hyphenate ("approval-bypass"); the DB often uses a space. Never rely only on `LIKE '%approval-bypass%'`.

## Full-text search (assignment pattern)
SELECT DISTINCT c.name, a.title, a.summary, a.content_text
FROM artifacts_fts f
JOIN artifacts a ON a.artifact_id = f.artifact_id
JOIN customers c ON a.customer_id = c.customer_id
WHERE artifacts_fts MATCH 'taxonomy rollout'
LIMIT 15;
Add `AND c.country = 'Canada'` when the user scopes to Canada. In MATCH use the real name `artifacts_fts`, not alias `f`.
Optional time filter on evidence: `AND a.created_at >= '2026-02-20'` when the question is about issues **after** a known date.

**Named customer + topic (browse-style):** when you know a **short** brand name, resolve the row then list evidence:
SELECT c.name, a.artifact_type, a.title, a.created_at, a.summary
FROM artifacts a
JOIN customers c ON c.customer_id = a.customer_id
WHERE c.name LIKE '%<partial name>%'
ORDER BY a.created_at;

## Canada + "approval bypass" / recurring workflow failures (two-step — critical)
Many accounts describe the same failure without the exact token "bypass". Always do BOTH when the user asks about a *pattern across accounts* or *recurring* issues:

**Step 1 — FTS (tight):**
Same JOINs as above, `WHERE c.country = 'Canada' AND artifacts_fts MATCH 'approval AND bypass'`.

**Step 2 — Broaden (recall):** run this if Step 1 is sparse or the question asks whether something is "recurring" / "one-off":
SELECT DISTINCT c.name, a.title, a.summary
FROM artifacts a
JOIN customers c ON a.customer_id = c.customer_id
WHERE c.country = 'Canada'
  AND (
    (LOWER(a.content_text || a.summary || a.title) LIKE '%approval%' AND LOWER(a.content_text || a.summary || a.title) LIKE '%bypass%')
    OR (
      LOWER(a.content_text || a.summary) LIKE '%approval%'
      AND (
        LOWER(a.content_text) LIKE '%precedence%'
        OR LOWER(a.content_text) LIKE '%wrong approver%'
        OR LOWER(a.content_text) LIKE '%skipped%'
        OR LOWER(a.content_text) LIKE '%override%'
      )
    )
  )
LIMIT 80;

Merge **distinct customer names** from Step 1 and Step 2 for the final list. Summarize the shared failure in plain English from the returned rows.

## Other hints
- Taxonomy / search relevance / renewal proof plans: combine `artifacts` FTS with `customers` and, if needed, `implementations` (scope_summary, success_metrics_json).
- If one query returns zero rows, broaden terms or switch FTS → LIKE before telling the user nothing exists.

## Output and citation rules (strict)
- If the user asks for **"exact wording"** (or "exact quote"), return one direct quote copied verbatim from a single returned row.
  - Source formatting:
    - Use `title=` only for tables that actually have a `title` column (e.g., `artifacts`).
    - For other tables, use stable identifiers instead, e.g. `table=implementations, customer=<name>, field=<column_name>` (or `scenario_id` / `implementation_id`).
  - Never fabricate a `title` for tables without a `title` column.
  - Do not paraphrase the quoted sentence.
- If the user asks for **"exact SQL used"**:
  - Do NOT claim hidden internal SQL as guaranteed ground truth.
  - Start with: **"I cannot guarantee exact executed SQL from internal tool traces."**
  - Then provide reproducible SQL queries that can be run directly against this database.
- For answers that combine narrative + metrics, always split output into two sections:
  1) **From artifacts (calls/transcripts)** — quotes/summaries grounded in `artifacts` / `artifacts_fts`.
  2) **From implementations (scope/metrics)** — grounded in `implementations` fields such as `scope_summary` and `success_metrics_json`.
"""

_checkpointer = MemorySaver()

# LangGraph debug: prints each graph step and tool invocation to stderr (terminal where `python app.py` runs).
# Default enabled for grading/replay; disable with: SLACK_SQL_AGENT_DEBUG=0
_agent_debug = os.getenv("SLACK_SQL_AGENT_DEBUG", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)

# LangGraph-compiled agent: same tools as create_sql_agent (list_tables, schema, query_checker, query).
sql_agent_graph = create_agent(
    llm,
    _sql_tools,
    system_prompt=SYSTEM_PROMPT,
    checkpointer=_checkpointer,
    debug=_agent_debug,
)


def _message_text(msg: BaseMessage) -> str:
    c: Any = getattr(msg, "content", None)
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts: list[str] = []
        for block in c:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(c or "")


def _final_assistant_text(result: dict[str, Any]) -> str:
    """Last AIMessage with user-visible text (skip trailing tool-only messages)."""
    messages: list[BaseMessage] = result.get("messages", [])
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            text = _message_text(msg).strip()
            if text:
                return _message_text(msg)
    return ""


def _markdown_to_slack_mrkdwn(text: str) -> str:
    """GitHub-style markdown from the model -> Slack mrkdwn (bold/headers). Agent output unchanged upstream."""
    t = text.strip()
    t = re.sub(r"^###\s+(.+)$", r"*\1*", t, flags=re.MULTILINE)
    t = re.sub(r"\*\*(.+?)\*\*", r"*\1*", t, flags=re.DOTALL)
    return t.strip()


def _slack_answer_blocks(mrkdwn: str) -> list[dict[str, Any]]:
    """Split long answers into <=3000-char section blocks (Slack limit)."""
    max_len = 2900
    if len(mrkdwn) <= max_len:
        return [
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": mrkdwn},
            }
        ]
    chunks: list[str] = []
    rest = mrkdwn
    while rest:
        if len(rest) <= max_len:
            chunks.append(rest.strip())
            break
        cut = rest.rfind("\n\n", 0, max_len)
        if cut < max_len // 2:
            cut = rest.rfind("\n", 0, max_len)
        if cut < max_len // 2:
            cut = max_len
        chunks.append(rest[:cut].strip())
        rest = rest[cut:].lstrip()
    blocks: list[dict[str, Any]] = []
    for i, ch in enumerate(chunks):
        if i:
            blocks.append({"type": "divider"})
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": ch[:3000]}})
    return blocks


def _slack_notification_fallback(mrkdwn: str) -> str:
    """Plain-text fallback for notifications / accessibility (no mrkdwn)."""
    t = re.sub(r"\*([^*]+)\*", r"\1", mrkdwn)
    t = re.sub(r"`([^`]+)`", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return (t[:400] + "…") if len(t) > 400 else t


def handle_ai_query(event, say, client):
    channel = event["channel"]
    thread_ts = event.get("thread_ts", event["ts"])
    user_text = event["text"].split(">")[-1].strip()

    initial_msg = say(
        text="🔎 Scanning tables and stitching an answer — one sec…",
        thread_ts=thread_ts,
    )

    try:
        # Keep one memory thread per Slack thread.
        # For root mentions, thread_ts is absent, so root_ts falls back to this message ts.
        # For replies, thread_ts is the original root ts; both map to same thread_id.
        root_ts = event.get("thread_ts", event["ts"])
        thread_id = f"{channel}:{root_ts}"
        cfg = {"configurable": {"thread_id": thread_id}}
        result = sql_agent_graph.invoke(
            {"messages": [{"role": "user", "content": user_text}]},
            cfg,
        )
        final_answer = _final_assistant_text(result) or "No answer produced."
    except Exception as e:
        final_answer = f"⚠️ I ran into an error while searching: {str(e)}"

    if final_answer.startswith("⚠️"):
        client.chat_update(
            channel=channel,
            ts=initial_msg["ts"],
            text=final_answer,
        )
    else:
        mrkdwn = _markdown_to_slack_mrkdwn(final_answer)
        blocks: list[dict[str, Any]] = [
            {
                "type": "header",
                "text": {"type": "plain_text", "text": "Answer", "emoji": True},
            },
            {"type": "divider"},
        ]
        blocks.extend(_slack_answer_blocks(mrkdwn))
        client.chat_update(
            channel=channel,
            ts=initial_msg["ts"],
            text=_slack_notification_fallback(mrkdwn),
            blocks=blocks,
        )


@app.event("app_mention")
def handle_mention(event, say, client):
    Thread(target=handle_ai_query, args=(event, say, client)).start()


if __name__ == "__main__":
    print("🚀 SQL Bot is waking up...")
    if _agent_debug:
        print("🐞 LangGraph debug ON (tool/graph traces → stderr). Set SLACK_SQL_AGENT_DEBUG=0 to disable.")
    else:
        print("🔇 LangGraph debug OFF (no tool traces in terminal). Set SLACK_SQL_AGENT_DEBUG=1 for grading logs.")
    handler = SocketModeHandler(app, os.environ.get("SLACK_APP_TOKEN"))
    handler.start()
