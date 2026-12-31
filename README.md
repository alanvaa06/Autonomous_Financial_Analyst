---
title: MarketMind v2
emoji: 📈
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.50.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Multi-agent equity analyst — 5 specialists + supervisor.
---

<div align="center">

# MarketMind v2 — Multi-Agent Equity Analyst

**Enter a ticker, get an institutional-style equity report: five specialist agents in parallel, a QA supervisor, and a verdict with conviction and confidence.**

[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20demo-Hugging%20Face%20Space-ffcc4d)](https://huggingface.co/spaces/alanvaa/Autonomous_Financial_Analyst)
![Python](https://img.shields.io/badge/python-3.12-3776ab?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.3.7-1c3c3c?logo=langchain&logoColor=white)
![Claude](https://img.shields.io/badge/Claude-Sonnet%204.6%20%2B%20Haiku%204.5-d97757?logo=anthropic&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-5.x-f97316?logo=gradio&logoColor=white)
![Data](https://img.shields.io/badge/data-SEC%20EDGAR%20%C2%B7%20yfinance%20%C2%B7%20FRED%20%C2%B7%20Tavily-555)

[Live demo](#live-demo) · [How it works](#what-it-does) · [Architecture](#architecture) · [Specialists](#specialists) · [Quick start](#quick-start-local) · [API keys](#api-keys) · [Disclaimer](#disclaimer)

</div>

---

A deterministic, structured equity analysis pipeline that runs five domain specialists
in parallel via LangGraph fan-out/fan-in and assembles a sectioned markdown report with
a verdict, conviction level, and confidence score.

> **Educational and research use only — not financial advice.** See the [disclaimer](#disclaimer).

## Live demo

Live on HF Space at https://huggingface.co/spaces/alanvaa/Autonomous_Financial_Analyst
(the Space slug retains the v1 name; the app inside is v2).
BYO-key model — paste your Anthropic and Tavily keys in the collapsible panel; keys are
session-scoped and never visible to other users.

## What it does

Enter a ticker. The orchestrator validates it, resolves the SEC CIK, and fans out to
five specialist agents that run in a single LangGraph superstep (parallel). A supervisor
performs light QA — checking for missing data, contradictions, and short sections — and
may request at most one retry round for flagged agents. After the supervisor approves
(or forces synthesis after one retry), a synthesis layer assembles a sectioned markdown
report containing a labeled verdict (e.g. "Strong Buy"), conviction, and confidence score.

## Architecture

```mermaid
flowchart TD
    User[User: ticker] --> Orchestrator
    Orchestrator --> Price[Price]
    Orchestrator --> Sentiment[Sentiment]
    Orchestrator --> Fundamentals[Fundamentals]
    Orchestrator --> Macro[Macro]
    Orchestrator --> Risk[Risk]
    Price --> Supervisor
    Sentiment --> Supervisor
    Fundamentals --> Supervisor
    Macro --> Supervisor
    Risk --> Supervisor
    Supervisor -->|approved or forced| Synthesis
    Supervisor -->|retry once| RetryFanout[Re-run flagged]
    RetryFanout --> Supervisor
    Synthesis --> Report[Sectioned Report]
```

## Specialists

| Specialist | Data source | What it analyzes |
|---|---|---|
| **Price** | yfinance 90-day OHLC | RSI(14), MACD(12/26/9), Bollinger %B, 7/30/90-day price change |
| **Sentiment** | Tavily (last 7 days) | News headline sentiment, top drivers, 3–5 cited headlines |
| **Fundamentals** | SEC EDGAR 10-Q + 10-K (raw requests + BeautifulSoup) | Revenue trend, margins, balance-sheet health, MD&A narrative |
| **Macro** | FRED API + Fear & Greed (alternative.me) | DXY, Fed funds, 2s10s spread, yield curve regime |
| **Risk** | yfinance 90-day returns + ^VIX | Annualized vol, max drawdown, Sharpe, beta, short ratio |

## Output format

The final report contains these sections in order:

1. **Executive Summary** — verdict label, confidence %, 3-bullet thesis, data-quality note
2. **Technical Analysis** — Price agent section
3. **News & Sentiment** — Sentiment agent section
4. **Fundamentals** — Fundamentals agent section
5. **Macro Backdrop** — Macro agent section
6. **Risk Profile** — Risk agent section
7. **Synthesis & Final Verdict** — integrated reasoning, conflicts called out, explicit verdict
8. **Disclaimers** — static block

**Verdict labels** (verdict × conviction):

| | Strong | Standard | Cautious |
|---|---|---|---|
| **BUY** | Strong Buy | Buy | Cautious Buy |
| **HOLD** | Hold (High Conviction) | Hold | Hold (Mixed Signals) |
| **SELL** | Strong Sell | Sell | Cautious Sell |

## Stack

| Component | Version / detail |
|---|---|
| Python | 3.12 (pinned) |
| LangGraph | 0.3.7 |
| Anthropic Claude | Sonnet 4.6 (reasoning) + Haiku 4.5 (fast sentiment scoring) |
| yfinance | ≥ 1.3.0, < 2.0 (with `curl_cffi`) |
| Tavily | BYO key |
| SEC EDGAR | Raw `requests` + BeautifulSoup; no third-party EDGAR library |
| FRED | Raw `requests` (no fredapi dep); BYO key, optional |
| Fear & Greed | `alternative.me` public endpoint, no key |
| Gradio | ≥ 5.0, < 6.0 (HF Space SDK 5.50.0) |

## Quick start (local)

```bash
git clone https://github.com/alanvaa06/Autonomous_Financial_Analyst.git
cd Autonomous_Financial_Analyst

python3.12 -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

pip install -r requirements.txt

# Optional — for running the test suite locally:
pip install -r requirements-dev.txt

cp .env.example .env   # then paste your keys
ALLOW_ENV_KEYS=1 python app.py
```

Open **http://127.0.0.1:7860**. Run the test suite with `pytest tests/ -v`.

## API keys

| Key | Required | Where to get it |
|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | https://console.anthropic.com/settings/keys |
| `TAVILY_API_KEY` | Yes (sentiment) | https://tavily.com |
| `FRED_API_KEY` | No — enables full Macro | https://fred.stlouisfed.org/docs/api/api_key.html |
| `SEC_USER_AGENT` | Defaults to repo contact | Set to `"AppName/1.0 yourname@example.com"` per SEC policy |

Without a FRED key the Macro agent runs in degraded mode (Fear & Greed only) and marks
its section accordingly; the run still completes.

## BYO-key model and security

Keys are held in `gr.State` (per-session) and passed to LLM clients via constructor
kwargs. They are never written to `os.environ` on the public code path and never logged.
Each session has an independent sliding-window rate limit: 1 analysis per 60 seconds,
queue cap 1. The `ALLOW_ENV_KEYS=1` env flag (for local dev / private Spaces) is the
only path that reads keys from the environment; it is unset on the public Space.

## Repository layout

```
app.py                  Gradio shell — ticker input, streaming, BYO-key panel
graph.py                LangGraph graph wiring (fan-out/fan-in + supervisor)
state.py                MarketMindState, AgentSignal, SupervisorReview TypedDicts
edgar.py                SEC EDGAR client — CIK resolution, 10-Q/10-K, XBRL facts
agents/
  __init__.py           LLM client factory (Sonnet + Haiku, prompt caching)
  orchestrator.py
  price_agent.py
  sentiment_agent.py
  fundamentals_agent.py
  macro_agent.py
  risk_agent.py
  supervisor_agent.py
  synthesis_agent.py
ratelimit.py            Sliding-window per-session rate limiter
scripts/
  smoke_run.py          Headless end-to-end smoke test
tests/                  Unit tests per agent
docs/superpowers/       Design spec and planning docs
```

## Smoke test

```bash
ANTHROPIC_API_KEY=sk-ant-... TAVILY_API_KEY=tvly-... python scripts/smoke_run.py MSFT
```

The script exits 0 on success and prints the final verdict + confidence. Use an
environment without a FRED key to exercise the Macro degraded-mode path.

## Known pins

| Package | Pin | Reason |
|---|---|---|
| Python | **3.12** | pydub (via gradio) uses `audioop` removed in 3.13; pydantic v1 shims break on 3.14+ |
| `gradio` | `>= 5.0, < 6.0` | gradio-client 1.14 (bundled with gradio 5.50) accepts `websockets <16, >=10`, which lets yfinance 1.3 (`websockets >= 13`) co-exist. gradio 4.44 pinned `gradio-client 1.3.0` (`websockets < 13`), making it unresolvable with current yfinance. |
| `huggingface_hub` | `< 1.0` | 1.x removed `HfFolder` still imported by some langchain integrations; safer to stay on 0.x |
| `yfinance` | `>= 1.3.0, < 2.0` | Yahoo Finance blocks default Python User-Agents on yfinance 0.2.x — every `yf.download(...)` returns empty. yfinance 1.3 routes all data fetches through `curl_cffi` to impersonate Chrome. |
| `curl_cffi` | `>= 0.7, < 1.0` | Hard dependency of yfinance 1.3 (imported unconditionally at module load). Without it, the Price and Risk agents degrade. |

`app.py` includes a defensive monkey-patch at the top for a historic `gradio_client`
bug where `_json_schema_to_python_type(True)` crashed with
`TypeError: argument of type 'bool' is not iterable` (triggered by `gr.File` +
`gr.State` introspection). The bug may be fixed in newer gradio_client; the patch
is a no-op in that case. The `audioop-lts` shim is retained for environments that
inadvertently run Python 3.13+.

## Disclaimer

This software is provided for educational and research purposes only. Nothing produced
by MarketMind constitutes financial advice, an investment recommendation, or a solicitation
to buy or sell any security. All outputs are generated by automated language models and
may be incomplete, inaccurate, or outdated. Past data does not guarantee future results.
Use at your own risk. No warranty of any kind is provided.

---

Detailed design: [`docs/superpowers/specs/2026-05-01-marketmind-v2-design.md`](docs/superpowers/specs/2026-05-01-marketmind-v2-design.md)

<div align="center">

**Author:** Alan Vazquez, CFA ([@alanvaa06](https://github.com/alanvaa06))

</div>
