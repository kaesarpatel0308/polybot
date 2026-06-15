"""
Polymarket Trading Bot — main orchestrator.

Usage:
  python main.py                   # signal mode (print opportunities only)
  python main.py --mode paper      # paper-trade all markets
  python main.py --mode live       # live trading (real capital)

Five parallel tracks:
  Track 1 — Cross-platform arb   (every 60s, highest priority)
  Track 2 — BTC price markets     (every 60s)
  Track 3 — Weather markets       (every 30 min)
  Track 4 — General markets       (every 30s)
  Track 5 — Outcome tracking      (once daily at ~4am UTC)
"""

import argparse
import json
import logging
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import colorlog

from alerts import AlertManager
from api_cost_tracker import APICostTracker
from bitcoin import BitcoinTrader
from claude_brain import ClaudeBrain
from config import (
    BTC_SCAN_INTERVAL_SECONDS,
    CROSS_PLATFORM_SCAN_INTERVAL_SECONDS,
    KALSHI_API_KEY,
    MAX_OPEN_POSITIONS,
    MONTHLY_API_BUDGET_USD,
    SCAN_INTERVAL_SECONDS,
    STATE_FILE,
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
    WEATHER_SCAN_INTERVAL_SECONDS,
)
from ensemble_brain import EnsembleBrain
from executor import TradeExecutor
from fees import PolymarketFeeCalculator
from micro_trader import MicroTrader
from news_engine import NewsEngine
from outcome_tracker import OutcomeTracker
from risk import RiskManager
from risk_portfolio import PortfolioRiskManager
from scanner import MarketScanner
from weather import WeatherTrader

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def _setup_logging() -> None:
    handler = colorlog.StreamHandler()
    handler.setFormatter(colorlog.ColoredFormatter(
        "%(log_color)s%(asctime)s [%(levelname)s]%(reset)s %(message)s",
        datefmt="%H:%M:%S",
        log_colors={
            "DEBUG":    "cyan",
            "INFO":     "green",
            "WARNING":  "yellow",
            "ERROR":    "red",
            "CRITICAL": "bold_red",
        },
    ))
    file_handler = logging.FileHandler("bot.log")
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    root.addHandler(file_handler)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

_executor: TradeExecutor | None = None
_micro:    MicroTrader   | None = None
_running = True
_dashboard_proc: subprocess.Popen | None = None


def _shutdown(signum, frame):
    global _running
    logger.warning("Interrupt received — shutting down gracefully…")
    _running = False


signal.signal(signal.SIGINT,  _shutdown)
signal.signal(signal.SIGTERM, _shutdown)

# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------

def _print_banner(balance: float, fee_calc: PolymarketFeeCalculator) -> None:
    print()
    print("=" * 60)
    print("  Polymarket Trading Bot  (5-track final-form)")
    print("=" * 60)
    print(f"  Wallet balance   : ${balance:.4f} USDC")
    print(f"  Max positions    : {MAX_OPEN_POSITIONS}")
    print(f"  Scan interval    : {SCAN_INTERVAL_SECONDS}s (general)")
    print(f"  BTC interval     : {BTC_SCAN_INTERVAL_SECONDS}s")
    print(f"  Weather interval : {WEATHER_SCAN_INTERVAL_SECONDS}s")
    print()
    print("  Sample trade cost breakdown ($10 position → $1.00 payout @ YES=0.90):")
    fee_calc.breakdown(position_size=10.0, expected_payout=11.11, use_taker=True)
    print()

# ---------------------------------------------------------------------------
# Track 1 — General markets (ensemble analysis)
# ---------------------------------------------------------------------------

def _run_general_track(
    scanner:       MarketScanner,
    ensemble:      EnsembleBrain,
    news_engine:   NewsEngine,
    fee_calc:      PolymarketFeeCalculator,
    risk:          PortfolioRiskManager,
    outcome_track: OutcomeTracker,
    alerts:        AlertManager,
    mode:          str,
) -> dict:
    summary = {"arb_executed": 0, "claude_opportunities": 0, "skipped": 0}

    markets = scanner.filter_markets(min_volume=1000, max_hours_to_resolution=720)
    if not markets:
        logger.info("[general] No markets passed filter")
        return summary

    # Pure arbitrage — fastest, no AI needed
    arbs = scanner.find_arb_opportunities(markets)
    for arb in arbs:
        trade_dict = {**arb, "platform": "polymarket", "title": arb.get("title", "")}
        if not risk.can_open_position(5.0, trade_dict):
            summary["skipped"] += 1
            continue
        yes_cost = arb["yes_price"] * 5
        no_cost  = arb["no_price"]  * 5
        if fee_calc.is_trade_profitable(yes_cost + no_cost, arb["arb_pct"] / 100):
            if mode == "live" and _executor:
                try:
                    _executor.execute_arb(
                        market_id=arb["market_id"],
                        yes_token_id=arb["market_id"],
                        no_token_id=arb["market_id"],
                        yes_size_usd=yes_cost,
                        no_size_usd=no_cost,
                        yes_price=arb["yes_price"],
                        no_price=arb["no_price"],
                    )
                    risk.log_trade({**arb, "action": "arb", "size_usd": yes_cost + no_cost})
                    summary["arb_executed"] += 1
                except Exception as exc:
                    logger.error("[general] Arb execution failed: %s", exc)
            else:
                logger.info(
                    "[general] ARB signal: %s | combined=%.4f | arb=%.2f%%",
                    (arb.get("title") or "?")[:50], arb["combined"], arb["arb_pct"],
                )
                summary["arb_executed"] += 1

    # Ensemble AI analysis on remaining markets (cap at 20 per cycle)
    arb_ids = {a["market_id"] for a in arbs}
    non_arb = [m for m in markets if (m.get("id") or m.get("conditionId")) not in arb_ids][:20]

    for market in non_arb:
        try:
            news_context = news_engine.build_news_context(market)
            result = ensemble.analyze_market_ensemble(market, news_context)
        except Exception as exc:
            logger.warning("[general] ensemble failed for %s: %s", market.get("title", "?")[:40], exc)
            continue

        if result is None:
            continue

        edge_pct   = result.get("edge_pct", 0)
        confidence = result.get("confidence", "low")
        action     = result.get("recommended_action", "skip")
        summary["claude_opportunities"] += 1

        if action == "skip":
            summary["skipped"] += 1
            continue

        position_size = risk.size_position(abs(edge_pct), confidence)
        trade_dict = {
            "market_id":    market.get("id") or market.get("conditionId"),
            "market_title": market.get("question") or market.get("title") or "",
            "platform":     "polymarket",
            "title":        market.get("question") or market.get("title") or "",
            "size_usd":     position_size,
        }

        if not risk.can_open_position(position_size, trade_dict):
            summary["skipped"] += 1
            continue
        if not fee_calc.is_trade_profitable(position_size, abs(edge_pct)):
            summary["skipped"] += 1
            continue

        outcome = "YES" if action == "buy_yes" else "NO"
        logger.info(
            "[general] %s %s $%.2f | edge=%.2f%% | conf=%s | model=%s | %s",
            action.upper(), outcome, position_size, edge_pct * 100,
            confidence, result.get("model", "?"),
            (market.get("title") or "?")[:40],
        )

        full_trade = {
            **trade_dict,
            "action":     action,
            "outcome":    outcome,
            "edge_pct":   edge_pct,
            "confidence": confidence,
            "mode":       mode,
            "timestamp":  datetime.now(timezone.utc).isoformat(),
        }

        if mode == "live" and _executor:
            try:
                _executor.buy_shares(
                    market_id=trade_dict["market_id"],
                    outcome=outcome,
                    size_usd=position_size,
                    order_type="limit",
                )
                risk.log_trade(full_trade)
                alerts.trade_alert(full_trade)
            except Exception as exc:
                logger.error("[general] Buy failed: %s", exc)
                alerts.error_alert(str(exc), "general_buy")
        else:
            risk.log_trade(full_trade)

        # Record prediction for learning loop
        try:
            outcome_track.record_prediction(
                market_id=trade_dict["market_id"],
                market_title=trade_dict["market_title"],
                predicted_prob=result.get("estimated_probability", 0.5),
                actual_action=action,
                models_used=list((result.get("model_weights") or {}).keys()) or [result.get("model", "claude")],
                model_weights=result.get("model_weights"),
            )
        except Exception as exc:
            logger.debug("[general] outcome_tracker failed: %s", exc)

    return summary

# ---------------------------------------------------------------------------
# State file helpers (for dashboard)
# ---------------------------------------------------------------------------

def _read_state() -> dict:
    path = Path(STATE_FILE)
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return {"manual_overrides": {"paused": False, "halt_trading": False}}


def _read_overrides() -> dict:
    return _read_state().get("manual_overrides", {})


def _write_state(
    balance:       float,
    risk:          PortfolioRiskManager,
    cost_tracker:  APICostTracker,
    outcome_track: OutcomeTracker,
    mode:          str,
    start_time:    float,
    general_stats: dict,
    connected:     bool,
    last_general:  float,
    last_weather:  float,
    last_btc:      float,
) -> None:
    """Write bot state to state.json atomically (preserves dashboard overrides)."""
    existing = _read_state()

    try:
        costs = cost_tracker.spend_summary()
    except Exception:
        costs = {}

    try:
        model_perf = outcome_track.model_performance_breakdown()
    except Exception:
        model_perf = {}

    try:
        open_positions = [
            {"market_id": t.get("market_id"), "platform": t.get("platform", "polymarket"),
             "outcome": t.get("outcome"), "size_usd": t.get("size_usd", 0),
             "market_title": t.get("market_title") or t.get("title", ""),
             "unrealized_pnl": 0.0}
            for t in risk._get_open_trades()
        ]
    except Exception:
        open_positions = []

    iso_now = datetime.now(timezone.utc).isoformat()

    state = {
        "timestamp":      iso_now,
        "mode":           mode,
        "uptime_seconds": int(time.time() - start_time),
        "balances": {
            "polymarket_usd": balance,
            "kalshi_usd":     0.0,
        },
        "open_positions": open_positions,
        "daily_pnl":      risk.get_daily_pnl(),
        "weekly_pnl":     0.0,
        "today_trades":   general_stats.get("arb_executed", 0) + general_stats.get("claude_opportunities", 0),
        "api_costs":      costs,
        "model_performance": {
            m: {"brier": s.get("brier_score"), "n": s.get("n", 0)}
            for m, s in model_perf.items()
        },
        "system_health": {
            "last_general_scan": datetime.fromtimestamp(last_general, tz=timezone.utc).isoformat() if last_general else "—",
            "last_weather_scan": datetime.fromtimestamp(last_weather, tz=timezone.utc).isoformat() if last_weather else "—",
            "last_btc_scan":     datetime.fromtimestamp(last_btc,     tz=timezone.utc).isoformat() if last_btc     else "—",
            "executor_connected": connected,
            "budget_ok":          not cost_tracker.check_budget(),
        },
        "manual_overrides": existing.get("manual_overrides", {"paused": False, "halt_trading": False}),
    }

    path = Path(STATE_FILE)
    tmp  = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.rename(path)


def _should_run_outcome_check(now: float, last_run: float) -> bool:
    """Fire once per day around 4am UTC."""
    if now - last_run < 82_800:  # less than 23h ago
        return False
    hour = datetime.fromtimestamp(now, tz=timezone.utc).hour
    return hour == 4

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global _executor, _micro, _dashboard_proc

    _setup_logging()

    parser = argparse.ArgumentParser(description="Polymarket Trading Bot")
    parser.add_argument(
        "--mode",
        choices=["signal", "paper", "live"],
        default="signal",
        help="Trading mode: signal (print only), paper (simulate), live (real trades)",
    )
    args = parser.parse_args()
    mode = args.mode
    logger.info("Starting in mode: %s", mode.upper())

    # --- Core components (unchanged from original) ---
    fee_calc       = PolymarketFeeCalculator()
    scanner        = MarketScanner()
    risk_base      = RiskManager()
    weather_trader = WeatherTrader()
    executor       = TradeExecutor()

    # --- New infrastructure ---
    cost_tracker   = APICostTracker()
    outcome_track  = OutcomeTracker()
    alerts         = AlertManager(TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID)
    brain          = ClaudeBrain(cost_tracker=cost_tracker)
    ensemble       = EnsembleBrain(brain, cost_tracker, outcome_track)
    news_engine    = NewsEngine(cost_tracker=cost_tracker)
    btc_trader     = BitcoinTrader()
    risk           = PortfolioRiskManager(risk_base)

    # --- Optional Kalshi integration ---
    cross_arb = None
    if KALSHI_API_KEY:
        try:
            from cross_platform import CrossPlatformArbitrage
            from kalshi_executor import KalshiExecutor
            from kalshi_scanner import KalshiScanner
            kal_scanner = KalshiScanner()
            if kal_scanner.authenticate():
                kal_exec  = KalshiExecutor(kal_scanner)
                cross_arb = CrossPlatformArbitrage(
                    scanner, kal_scanner, executor, kal_exec, brain, risk, fee_calc,
                )
                logger.info("Kalshi integration enabled")
            else:
                logger.warning("Kalshi authentication failed — cross-platform arb disabled")
        except Exception as exc:
            logger.warning("Kalshi setup error: %s — cross-platform arb disabled", exc)

    # --- Connect executor ---
    connected = executor.connect()
    if not connected:
        if mode == "live":
            logger.critical("Cannot start in live mode without executor. Exiting.")
            sys.exit(1)
        logger.warning("Executor not connected — running in %s mode without real orders.", mode)
        balance = 0.0
    else:
        _executor = executor
        _micro    = MicroTrader(executor.client) if executor.client else None
        balance   = executor.get_balance()

    _print_banner(balance, fee_calc)

    # --- Launch dashboard subprocess ---
    try:
        _dashboard_proc = subprocess.Popen(
            [sys.executable, "dashboard.py"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        logger.info("Dashboard launched at http://localhost:8080")
    except Exception as exc:
        logger.warning("Dashboard failed to start: %s", exc)

    # --- Timing state ---
    start_time        = time.time()
    last_weather_run  = 0.0
    last_btc_run      = 0.0
    last_cross_run    = 0.0
    last_outcome_run  = 0.0
    last_general_run  = 0.0
    last_state_write  = 0.0
    all_weather_actions: list[dict] = []
    general_stats: dict = {"arb_executed": 0, "claude_opportunities": 0, "skipped": 0}

    logger.info("Bot running. Dashboard: http://localhost:8080  |  Press Ctrl+C to stop.")

    # =========================================================================
    # Main loop
    # =========================================================================
    while _running:
        loop_start = time.time()
        now        = time.time()

        # --- Dashboard overrides ---
        overrides = _read_overrides()
        if overrides.get("halt_trading"):
            logger.critical("Halt requested via dashboard — stopping.")
            alerts.system_halted_alert("Dashboard halt command")
            if _executor:
                try:
                    _executor.cancel_all_open_orders()
                except Exception:
                    pass
            break

        if not overrides.get("paused"):

            # -- Pre-cycle guards --
            if not risk.weekly_drawdown_check():
                alerts.system_halted_alert("Weekly drawdown limit exceeded")
                logger.critical("Weekly drawdown limit hit — halting.")
                _running = False
                break

            if cost_tracker.check_budget():
                alerts.budget_alert(cost_tracker.get_monthly_spend(), MONTHLY_API_BUDGET_USD)
                logger.critical("Monthly API budget exceeded — halting.")
                _running = False
                break

            # Pre-event blackout: close political positions if needed
            try:
                risk.close_political_positions(_executor if connected else None)
            except Exception as exc:
                logger.debug("pre_event_blackout check: %s", exc)

            # ── Track 1: Cross-platform arb (every 60s, highest priority) ──
            if cross_arb and now - last_cross_run >= CROSS_PLATFORM_SCAN_INTERVAL_SECONDS:
                try:
                    arbs = cross_arb.find_arb_opportunities()
                    for arb in arbs:
                        alerts.arb_alert(arb)
                        if mode == "live":
                            result = cross_arb.execute_arb(arb)
                            logger.info("[cross] Arb result: %s", result.get("status"))
                        else:
                            logger.info(
                                "[cross/signal] ARB %.2f%% | %s ↔ %s",
                                arb.get("arb_pct", 0) * 100,
                                (arb.get("poly_market") or {}).get("title", "?")[:35],
                                (arb.get("kalshi_market") or {}).get("title", "?")[:35],
                            )
                    last_cross_run = now
                except Exception as exc:
                    logger.error("[cross] Error: %s", exc)
                    alerts.error_alert(str(exc), "cross_platform")

            # ── Track 2: BTC markets (every 60s) ──────────────────────────
            if now - last_btc_run >= BTC_SCAN_INTERVAL_SECONDS:
                try:
                    btc_actions = btc_trader.run_btc_session(
                        scanner, _executor, fee_calc, risk, mode,
                    )
                    for act in btc_actions:
                        if act.get("action") in ("LIVE_BUY", "PAPER_BUY"):
                            alerts.trade_alert(act)
                    last_btc_run = now
                except Exception as exc:
                    logger.error("[btc] Error: %s", exc)
                    alerts.error_alert(str(exc), "btc_track")

            # ── Track 3: Weather markets (every 30 min) ───────────────────
            if now - last_weather_run >= WEATHER_SCAN_INTERVAL_SECONDS:
                try:
                    actions = weather_trader.run_weather_session(
                        scanner=scanner,
                        executor=executor if connected else None,
                        fee_calculator=fee_calc,
                        risk_manager=risk,
                        mode=mode,
                    )
                    all_weather_actions.extend(actions)
                    for act in actions:
                        if act.get("action") in ("LIVE_BUY", "PAPER_BUY"):
                            alerts.trade_alert(act)
                    last_weather_run = now
                except Exception as exc:
                    logger.error("[weather] Error: %s", exc)
                    alerts.error_alert(str(exc), "weather_track")

            # ── Track 4: General markets (every scan interval) ────────────
            try:
                stats = _run_general_track(
                    scanner, ensemble, news_engine, fee_calc,
                    risk, outcome_track, alerts, mode,
                )
                for key in general_stats:
                    general_stats[key] += stats.get(key, 0)
                last_general_run = now
            except Exception as exc:
                logger.error("[general] Track error: %s", exc)
                alerts.error_alert(str(exc), "general_track")

        # ── Track 5: Outcome tracking (once daily ~4am UTC) ───────────────
        if _should_run_outcome_check(now, last_outcome_run):
            try:
                resolved = outcome_track.check_resolutions(scanner)
                logger.info("[outcome] %d predictions resolved", len(resolved))
                last_outcome_run = now
            except Exception as exc:
                logger.error("[outcome] Error: %s", exc)

        # ── Daily loss alert check ─────────────────────────────────────────
        daily_pnl = risk.get_daily_pnl()
        if daily_pnl < -50:
            alerts.daily_loss_alert(abs(daily_pnl))

        # ── Write state.json for dashboard ────────────────────────────────
        if now - last_state_write >= 30:
            try:
                _write_state(
                    balance, risk, cost_tracker, outcome_track,
                    mode, start_time, general_stats, connected,
                    last_general_run, last_weather_run, last_btc_run,
                )
                last_state_write = now
            except Exception as exc:
                logger.debug("_write_state error: %s", exc)

        # ── Sleep ─────────────────────────────────────────────────────────
        elapsed = time.time() - loop_start
        sleep_for = max(0, SCAN_INTERVAL_SECONDS - elapsed)
        if sleep_for > 0 and _running:
            time.sleep(sleep_for)

    # =========================================================================
    # Graceful shutdown
    # =========================================================================
    logger.info("Shutting down…")
    if _executor:
        try:
            _executor.cancel_all_open_orders()
            logger.info("All open orders cancelled.")
        except Exception as exc:
            logger.error("Error cancelling orders: %s", exc)

    if _dashboard_proc:
        _dashboard_proc.terminate()
        logger.info("Dashboard stopped.")

    try:
        logger.info("Final API costs: %s", cost_tracker.spend_summary())
    except Exception:
        pass

    logger.info("Bot stopped cleanly.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logging.getLogger(__name__).critical("Bot crashed: %s", exc, exc_info=True)
        try:
            AlertManager(TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID).crash_alert(str(exc))
        except Exception:
            pass
        sys.exit(1)
