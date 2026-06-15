# Polybot

**An autonomous prediction-market trading agent that uses Claude as a probability-estimation engine, wrapped in a multi-track scanning loop with portfolio-level risk controls and a self-calibrating learning loop.**

Polybot scans live [Polymarket](https://polymarket.com) (and optionally [Kalshi](https://kalshi.com)) markets, asks an AI ensemble — anchored on Claude — to estimate the *true* probability of each market resolving `YES`, compares that estimate to the market's implied price, and acts on the edge through the Polymarket CLOB order book. Every prediction is logged and scored against its eventual outcome (Brier score) so model weights can be recalibrated over time.

> **Status: research / educational project.** This is a portfolio piece demonstrating agent-driven decision-making, API integration, and risk engineering. It is **not** financial advice and ships with `signal` mode as the safe default. See [Disclaimer](#disclaimer).

---

## Why this project

Prediction markets are an unusually clean test bed for AI reasoning: every position has a crisp, falsifiable resolution and a market-implied probability to benchmark against. That makes them ideal for studying whether an LLM can produce *calibrated* probability estimates and whether those estimates carry exploitable edge after fees.

Polybot is built around three ideas worth highlighting for a technical reviewer:

1. **Claude as a probability engine, not a chatbot.** The model is prompted to return a strict JSON estimate (`estimated_probability`, `edge_pct`, `confidence`, `recommended_action`), which is parsed, validated, type-coerced, and clamped before it can ever influence a trade.
2. **Ensemble + graceful degradation.** Claude is weighted alongside GPT-4o and Gemini; if any provider is unavailable, its weight is redistributed and the system keeps running. Every external dependency (Kalshi, news feeds, XGBoost, Telegram) is optional and fails soft.
3. **Calibration as a first-class loop.** Predictions are not fire-and-forget — they are recorded, resolved daily, and scored, turning the bot into a measurable forecasting experiment rather than a black box.

---

## Architecture

### High-level data flow

```
                         ┌─────────────────────────────────────────────┐
                         │                  main.py                     │
                         │        (orchestrator — 5 parallel tracks)    │
                         └─────────────────────────────────────────────┘
                                            │
        ┌───────────────┬──────────────────┼───────────────────┬────────────────┐
        ▼               ▼                  ▼                   ▼                ▼
 ┌────────────┐  ┌─────────────┐   ┌──────────────┐   ┌──────────────┐  ┌──────────────┐
 │ Track 1    │  │ Track 2     │   │ Track 3      │   │ Track 4      │  │ Track 5      │
 │ Cross-     │  │ BTC price   │   │ Weather      │   │ General      │  │ Outcome      │
 │ platform   │  │ markets     │   │ markets      │   │ markets      │  │ tracking     │
 │ arbitrage  │  │ (Black-     │   │ (NWS         │   │ (AI ensemble │  │ (Brier       │
 │ (Poly↔     │  │  Scholes)   │   │  forecast →  │   │  + pure arb) │  │  calibration)│
 │  Kalshi)   │  │             │   │  temp bucket)│   │              │  │              │
 └────────────┘  └─────────────┘   └──────────────┘   └──────────────┘  └──────────────┘
        │               │                  │                   │                │
        └───────────────┴──────────────────┴─────────┬─────────┴────────────────┘
                                                      ▼
                ┌─────────────────────────────────────────────────────────┐
                │  PortfolioRiskManager  →  PolymarketFeeCalculator  →      │
                │  TradeExecutor (py-clob-client)  →  Polymarket CLOB API   │
                └─────────────────────────────────────────────────────────┘
                                                      │
                         ┌────────────────────────────┴───────────────┐
                         ▼                                             ▼
                ┌──────────────────┐                        ┌────────────────────┐
                │ state.json        │  ◀── written every 30s │ Flask dashboard     │
                │ (transport layer) │  ───────────────────▶  │ (localhost:8080)    │
                └──────────────────┘    overrides read back  └────────────────────┘
```

### The analysis engine (Claude + ensemble)

The core decision is made in `claude_brain.py` and `ensemble_brain.py`:

- **`ClaudeBrain`** sends a structured analyst prompt to Claude (`claude-sonnet-4-6` by default) asking for the true `YES` probability and a signed edge versus the market price. The response is defensively parsed: markdown fences stripped, JSON extracted via fallback regex, every field type-coerced, probabilities clamped to `[0, 1]`, and missing keys defaulted — a malformed model response can never crash a trade decision.
- **`EnsembleBrain`** runs Claude (weight `0.40`), GPT-4o (`0.35`), and Gemini 1.5 Pro (`0.25`) **concurrently** via `asyncio.gather` with a per-model timeout. It computes a weight-redistributed probability, derives confidence from inter-model agreement spread, and only emits a `buy_yes` / `buy_no` action when the edge clears a threshold. If the ensemble fails entirely, it falls back to Claude alone.
- **Statistical fallbacks** (`statistical_model.py`, `classifier_model.py`) — a logistic-regression model and an XGBoost classifier expose the *same* `analyze()` interface, so they're drop-in substitutes when AI budget is exhausted or wheels are unavailable.

### Market data & order execution (Polymarket CLOB)

- **`scanner.py`** reads the **Gamma API** (`gamma-api.polymarket.com`) for active market discovery and the **CLOB API** (`clob.polymarket.com`) for L2 order books. It normalizes Gamma's JSON-string-encoded `outcomes`/`outcomePrices` fields, filters by volume and time-to-resolution, and finds pure arbitrage (`YES + NO < $0.97`).
- **`executor.py`** wraps [`py-clob-client`](https://github.com/Polymarket/py-clob-client) and is the only component that places real orders. Authentication uses an **EOA wallet private key** (`POLY_PRIVATE_KEY`) to sign orders on-chain (secp256k1 / ECDSA on Polygon), combined with **L2 API credentials** (`POLY_API_KEY` / `POLY_API_SECRET` / passphrase) for the CLOB REST layer. Every action logs timestamp, market, size, price, and fee paid; limit orders are preferred to avoid taker fees.

> **Auth note:** Polymarket order authentication here is ECDSA wallet signing + HMAC L2 API credentials via `py-clob-client` — *not* Ed25519. (Ed25519-style request signing is used by some other venues; this codebase does not use it.) The optional Kalshi integration authenticates separately via email/password → JWT bearer token.

### The trading loop

`main.py` runs a single-threaded supervised loop. Each track is rate-limited independently and wrapped in its own `try/except`, so one failing track never takes down the others:

| Track | Cadence | What it does |
|------:|---------|--------------|
| 1 — Cross-platform arb | every 60s | Matches equivalent Polymarket/Kalshi events; trades risk-free mispricing (requires Kalshi creds). |
| 2 — BTC price markets | every 60s | Prices digital-option BTC markets from exchange spot consensus + volatility; detects oracle lag. |
| 3 — Weather markets | every 30 min | Maps NWS forecast highs to temperature-bucket markets across 6 US cities. |
| 4 — General markets | every 30s | Pure arbitrage first, then the AI ensemble on the top remaining markets. |
| 5 — Outcome tracking | daily ~04:00 UTC | Resolves logged predictions and updates per-model Brier scores. |

Before any cycle, the loop checks dashboard overrides (`pause` / `halt`), the weekly drawdown limit, and the monthly API budget — any of which can halt trading.

---

## Key features

- **AI ensemble probability estimation** — Claude-anchored, multi-provider, concurrent, with graceful weight redistribution on failure.
- **Five concurrent strategies** — cross-platform arbitrage, BTC digital options, weather, general AI-driven, and calibration.
- **Portfolio-level risk engineering** (`risk_portfolio.py`) — layered on top of a base `RiskManager` via **composition, not inheritance**: per-category exposure caps (30%), per-platform caps (50%), naive correlation checks, Kelly-fraction position sizing, weekly drawdown halt (15%), and pre-event blackouts that auto-close political positions before elections/FOMC.
- **Fee-aware execution** — `PolymarketFeeCalculator` models taker/maker/resolution/gas costs so a trade is only taken if edge survives all-in fees.
- **Self-calibrating learning loop** — `outcome_tracker.py` records every prediction and grades it (Brier score) per model, exportable as retraining data.
- **API cost governance** — `api_cost_tracker.py` meters spend per provider and hard-stops at a monthly budget cap.
- **Live ops dashboard** — a password-protected Flask UI (`dashboard.py`) reads `state.json` and can pause, halt, or flatten positions; `main.py` and the dashboard communicate purely through an atomically-written JSON state file (no shared DB).
- **Three safety modes** — `signal` (print only), `paper` (simulate), `live` (real capital), with `signal` as the default.
- **Optional everything** — Kalshi, news context (NewsAPI / CryptoPanic / Reddit / RSS), XGBoost, and Telegram alerts are all opt-in and degrade silently when unconfigured.

---

## Tech stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.11+ (developed against 3.14) |
| AI / LLM | Anthropic Claude (`claude-sonnet-4-6`), OpenAI GPT-4o, Google Gemini 1.5 Pro |
| Market APIs | Polymarket CLOB + Gamma APIs via `py-clob-client`; Kalshi REST v2 (optional) |
| ML | scikit-learn (logistic regression), XGBoost (classifier), NumPy / SciPy / pandas |
| Data feeds | NWS weather API, exchange spot prices, NewsAPI / CryptoPanic / Reddit / RSS |
| Web / ops | Flask dashboard, `colorlog` structured logging, Telegram Bot API alerts |
| Concurrency | `asyncio` for parallel multi-model inference |

---

## Project layout

```
polybot/
├── main.py                 # Orchestrator — the 5-track supervised loop
├── config.py               # All constants + env-var loading (single source of truth)
│
├── claude_brain.py         # Claude probability estimation + JSON validation
├── ensemble_brain.py       # Claude + GPT-4o + Gemini concurrent ensemble
├── statistical_model.py    # Logistic-regression fallback (same interface)
├── classifier_model.py     # XGBoost fallback (same interface)
│
├── scanner.py              # Polymarket Gamma/CLOB market discovery + arb finder
├── executor.py             # Polymarket order placement (py-clob-client)
├── micro_trader.py         # Maker/limit-order spread capture
│
├── bitcoin.py              # BTC digital-option strategy
├── weather.py              # NWS forecast → temperature-bucket strategy
├── kalshi_scanner.py       # Kalshi market discovery (optional)
├── kalshi_executor.py      # Kalshi order placement (optional)
├── cross_platform.py       # Poly↔Kalshi arbitrage matching
│
├── risk.py                 # Base risk manager (size, daily loss, exposure)
├── risk_portfolio.py       # Portfolio risk wrapper (composition)
├── fees.py                 # Per-platform fee/edge calculators
│
├── news_engine.py          # News context aggregation + relevance scoring
├── outcome_tracker.py      # Prediction logging + Brier-score calibration
├── api_cost_tracker.py     # Multi-provider spend metering + budget cap
├── alerts.py               # Telegram push notifications
├── dashboard.py            # Flask ops dashboard (localhost:8080)
│
├── requirements.txt
└── .env.example            # Template — copy to .env (never committed)
```

---

## Setup & installation

### Prerequisites

- Python 3.11+
- A Polymarket account with API credentials and a funded Polygon wallet (only required for `live` mode)
- An Anthropic API key (the analysis engine works in `signal` / `paper` mode without any trading credentials)

### Install

```bash
git clone <your-fork-url> polybot
cd polybot

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

> ML extras (`xgboost`, `scipy`, `numpy`, `pandas`) ship C extensions. If wheels aren't available for your Python version, the statistical/classifier models degrade gracefully (`model=None`) and the rest of the bot is unaffected.

### Configure

```bash
cp .env.example .env
# Open .env and fill in your keys — see the table below.
```

`.env` is git-ignored and must **never** be committed. Only the placeholder `.env.example` is tracked.

---

## Environment variables

All credentials are loaded from `.env` via `python-dotenv`. Referenced **by name only** below — never commit real values.

### Required for AI analysis

| Variable | Purpose |
|----------|---------|
| `ANTHROPIC_API_KEY` | Claude — the primary analysis engine. |

### Required for live/paper Polymarket trading

| Variable | Purpose |
|----------|---------|
| `POLY_API_KEY` | Polymarket CLOB L2 API key. |
| `POLY_API_SECRET` | Polymarket CLOB L2 API secret (HMAC). |
| `POLY_API_PASSPHRASE` | Polymarket CLOB L2 API passphrase. |
| `POLY_WALLET_ADDRESS` | Polygon wallet address (`0x…`). |
| `POLY_PRIVATE_KEY` | Polygon wallet private key — signs orders. **Most sensitive value; controls funds.** |
| `WEATHER_MODE` | Default trading mode (`signal` / `paper` / `live`); overridable with `--mode`. |

### Optional — ensemble models

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | Adds GPT-4o to the ensemble (weight 0.35). |
| `GEMINI_API_KEY` | Adds Gemini 1.5 Pro to the ensemble (weight 0.25). |

### Optional — Kalshi cross-platform arbitrage

| Variable | Purpose |
|----------|---------|
| `KALSHI_API_KEY` | Kalshi account email (used for JWT login). |
| `KALSHI_API_SECRET` | Kalshi account password. |

### Optional — news context & alerts

| Variable | Purpose |
|----------|---------|
| `NEWSAPI_KEY` | NewsAPI.org headlines. |
| `CRYPTOPANIC_KEY` | CryptoPanic crypto news. |
| `TELEGRAM_BOT_TOKEN` | Telegram bot token for push alerts. |
| `TELEGRAM_CHAT_ID` | Telegram chat to deliver alerts to. |

### Optional — dashboard & supplementary data feeds

| Variable | Purpose |
|----------|---------|
| `DASHBOARD_PASSWORD` | Password for the Flask ops dashboard (set a strong value). |
| `DASHBOARD_PORT` | Dashboard port (default `8080`). |
| `CONGRESS_API_KEY`, `OPEN_FEC_KEY`, `ODDS_API_KEY`, `TOMORROW_IO_KEY`, `FINNHUB_API_KEY` | Supplementary data feeds (all optional). |

---

## Usage

```bash
# Signal mode (default, safest) — analyzes markets and prints opportunities, places no orders
python main.py

# Paper mode — simulates trades to JSON, no real money
python main.py --mode paper

# Live mode — executes real orders (requires funded wallet + Polymarket creds)
python main.py --mode live
```

On startup the bot prints a banner with wallet balance and fee breakdown, then launches the dashboard automatically:

```
Dashboard: http://localhost:8080   |   Press Ctrl+C to stop.
```

### Dashboard

The Flask dashboard (auto-launched by `main.py`, or run standalone with `python dashboard.py`) is password-protected and lets you:

- Watch live balances, open positions, daily P&L, per-model Brier scores, and API spend
- **Pause** trading (loop keeps running, no new positions)
- **Halt** trading (cancels open orders and stops the bot)

`main.py` writes `state.json` atomically every 30 seconds; the dashboard reads it and writes control overrides back through the same file — a deliberately simple, dependency-free transport between the two processes.

### Graceful shutdown

`SIGINT` / `SIGTERM` trigger an orderly shutdown: open orders are cancelled, the dashboard subprocess is terminated, and final API costs are logged.

---

## Safety & risk controls

Polybot is designed defensively. Layered protections, all configurable in `config.py`:

- **Mode gating** — `signal` is the default; `live` mode refuses to start if the executor can't authenticate.
- **Edge after fees** — no trade unless estimated edge clears the all-in fee model.
- **Position & exposure limits** — max position size, max open positions, per-category (30%) and per-platform (50%) caps.
- **Kelly-fraction sizing** — conservative 25% of full Kelly.
- **Drawdown & budget halts** — weekly drawdown limit (15%) and monthly API budget cap both stop the bot.
- **Pre-event blackouts** — auto-closes political positions ahead of elections/FOMC dates.
- **Kill switch** — dashboard `halt` cancels all orders immediately.

---

## Roadmap / status

**Implemented**

- [x] Claude-anchored multi-model ensemble with concurrent inference and graceful degradation
- [x] Five parallel trading tracks (arb, BTC, weather, general, calibration)
- [x] Polymarket CLOB execution via `py-clob-client` (signal / paper / live)
- [x] Portfolio-level risk layer (composition over the base risk manager)
- [x] Brier-score calibration loop + per-model performance tracking
- [x] API cost metering + monthly budget enforcement
- [x] Password-protected Flask ops dashboard with pause/halt controls
- [x] Optional Kalshi cross-platform arbitrage
- [x] Telegram alerting

**Planned / in progress**

- [ ] Automated retraining pipeline wired from `outcome_tracker.export_training_data()`
- [ ] Backtesting harness over historical resolutions to validate edge before live deployment
- [ ] Unit + integration test suite with mocked CLOB/LLM clients (targeting 80%+ coverage)
- [ ] Structured tool-use / function-calling for the LLM analysts instead of free-form JSON parsing
- [ ] Migrate `state.json` transport to a lightweight DB if multi-process contention grows
- [ ] Confidence-weighted position sizing driven by realized per-model calibration

---

## Disclaimer

This project is for **research and educational purposes only**. It is not financial advice, and prediction-market trading carries real risk of loss. Automated trading can lose money quickly. Run in `signal` or `paper` mode first, never commit your `.env`, treat `POLY_PRIVATE_KEY` as you would a bank password, and only deploy real capital you can afford to lose. The authors accept no liability for financial losses incurred through use of this software.
