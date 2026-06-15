# Polybot Upgrade Prompt

Paste the section below into a fresh Claude Code / Cowork session opened in this repo (`/Users/kaesa/polybot`). It's written to be self-contained — Claude shouldn't need to ask you anything before starting, but it will pause and ask before adding any paid API.

---

## Prompt

You are working in `/Users/kaesa/polybot`, a Polymarket + Kalshi trading bot. Read these files first to ground yourself before writing anything: `main.py`, `config.py`, `scanner.py`, `executor.py`, `news_engine.py`, `weather.py`, `ensemble_brain.py`, `claude_brain.py`, `statistical_model.py`, `risk.py`, `cross_platform.py`, `kalshi_scanner.py`, `kalshi_executor.py`, `outcome_tracker.py`. Then read this brief in full before touching code.

### Goal

Move the bot from "Polymarket + Kalshi execution with NWS weather, basic news/Reddit, Claude-scored relevance" toward an information-advantage trader that ingests news, weather, sports, economics, and political signals in real time and feeds them into the existing ensemble decision layer. Do not rewrite the architecture — extend it. Every new feed becomes a module that exposes a clean interface to `ensemble_brain.py` / `claude_brain.py`.

### Constraints — read these carefully

1. **Do not break existing functionality.** `main.py`, `executor.py`, `kalshi_executor.py`, `risk.py`, the dashboard, and the existing weather/news flows must keep working. Run the bot in `signal` mode after each major change to confirm nothing regresses.
2. **No silent paid signups.** Before adding any feed that requires a paid API key (Tomorrow.io, Bloomberg, Twitter/X API, paid odds feeds, etc.), stop and ask the user which to enable. Free tiers / public endpoints first.
3. **Every new module must:**
   - Live in its own file (e.g. `feeds/twitter.py`, `feeds/ecmwf.py`, `feeds/fomc_calendar.py`).
   - Read API keys from `config.py` with safe `os.getenv` fallbacks; missing key → module returns empty results, never crashes.
   - Cache aggressively (use the same TTL pattern as `news_engine.py`'s `_relevance_cache`).
   - Log via the standard `logging.getLogger(__name__)`, not prints.
   - Have a `__main__` block or `tests/test_<module>.py` that I can run standalone to confirm it returns real data.
4. **No fake "sub-second" claims.** Use websockets/streaming where the source actually supports it; otherwise honest interval polling with the interval documented in the module's docstring.
5. **Cost discipline.** Anything that calls the Anthropic API must go through `api_cost_tracker.py` like `news_engine.py` does.
6. **Verify URLs before shipping.** The current `news_engine.py` points to `feeds.reuters.com/reuters/topNews`, which has been dead for years. Confirm every new RSS/API URL actually returns 200 with content before committing.

### Work plan — execute in this order, not in parallel

Use `TaskCreate` to track this. Mark each phase complete only after the verification step passes.

**Phase 0 — fix what's broken.**
- Replace dead Reuters RSS with a working source (Reuters via Google News RSS query, or AP/Bloomberg/BBC alternatives — verify each returns content).
- Add a `feeds/` package and move `news_engine.py`'s source-fetcher methods into per-source files (`feeds/newsapi.py`, `feeds/reddit.py`, `feeds/cryptopanic.py`, `feeds/rss.py`). Keep `NewsEngine` as the orchestrator. Verify the test still passes.

**Phase 1 — weather ensemble (highest edge-per-hour, machinery already exists).**
- Add `feeds/openmeteo.py` — Open-Meteo is free, no key, and exposes ECMWF + GFS + ICON forecasts via one endpoint. This gives you the ECMWF signal you wanted without paying.
- Add `feeds/tomorrow_io.py` as a stub that activates only if `TOMORROW_IO_KEY` is set (ask the user before signing up).
- Add `feeds/weather_ensemble.py` that averages NWS + Open-Meteo (ECMWF) + Open-Meteo (GFS) forecasts for each city, weighted by recent skill (start with equal weights; record per-source error in `outcome_tracker.py` so weights can be re-fit later).
- Modify `weather.py` to call `weather_ensemble.get_consensus_forecast(city)` instead of `get_nws_forecast(city)` directly. Keep the old method as a fallback.
- Verification: run `python -m weather` and confirm it prints a multi-source forecast with a consensus number for each of the six cities.

**Phase 2 — economics calendar (cheap, high-signal).**
- `feeds/fomc_calendar.py` — scrape the Fed's `https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm` page; expose `next_meeting()` and `is_blackout_window()`.
- `feeds/bls_calendar.py` — BLS publishes its release schedule as ICS. Parse it; expose `next_release(series="CPI"|"NFP"|...)`.
- `feeds/treasury_auctions.py` — TreasuryDirect has a public JSON endpoint at `https://www.treasurydirect.gov/TA_WS/securities/auctioned`. Parse last 30 days of results.
- Wire these into `ensemble_brain.py` so the brain can ask "is there an FOMC meeting in the next 24h?" and use that as a confidence modifier on rate-related markets.

**Phase 3 — political signal (free sources only in this phase).**
- `feeds/congress.py` — congress.gov has a free API (`api.congress.gov`, key required but free). Pull recent roll-call votes and the upcoming floor schedule.
- `feeds/fec.py` — `api.open.fec.gov` is free with a key. Pull recent independent expenditures and large contributions.
- `feeds/predictit.py` — PredictIt has a public JSON feed at `https://www.predictit.org/api/marketdata/all/`. Add it to `cross_platform.py` so arb checks span Poly + Kalshi + PredictIt.
- Do **not** attempt "congressional staffer tracking" — that's not a real productizable feed; flag it as out of scope.

**Phase 4 — sports signal.**
- `feeds/odds_api.py` — `the-odds-api.com` has a free tier that gives Vegas lines for major leagues. Use it as the implied-probability anchor.
- `feeds/espn.py` — ESPN has undocumented but stable JSON endpoints (`site.api.espn.com/apis/site/v2/sports/...`) for injury reports and lineups. Use them; document that they're unofficial.
- Wire results into a new `sports_brain.py` that produces an edge estimate vs. Polymarket sports markets.

**Phase 5 — Twitter/X and SEC EDGAR (last, biggest lift).**
- Twitter/X firehose access is paid and gated. Stop and ask the user before doing anything here. Cheap alternative: `feeds/nitter_search.py` polling a list of high-signal accounts via a Nitter instance, with the caveat that Nitter instances die regularly.
- `feeds/sec_edgar.py` — EDGAR full-text search and the new `data.sec.gov/submissions/CIK########.json` endpoints are free. Implement filings-for-ticker and recent-8-K-filers.

### After each phase

1. Run `python main.py --mode signal` and confirm it still emits signals without errors.
2. Run any new module standalone (`python -m feeds.<module>`) and paste the first few lines of output into the chat so the user can see real data is flowing.
3. Update `README.md` (create one if missing) with: which feeds are wired, which require keys, and the polling interval for each.
4. Commit with a clear message — one commit per phase, not one per file.

### What to ask me before starting

Only these:
1. Which paid keys (if any) am I willing to add now? Default to none — proceed with free sources.
2. Which phases should be skipped? Default to "do them all in order."

That's it. Don't ask permission for individual file edits within a phase.
