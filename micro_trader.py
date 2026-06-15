import logging
import time
from datetime import datetime, timezone
from typing import Any

from config import MAKER_FEE_PCT, MAX_POSITION_USD, MIN_POSITION_USD

logger = logging.getLogger(__name__)


class MicroTrader:
    """
    Limit-order market-maker that earns the spread without paying taker fees.
    Uses py-clob-client for order management.
    """

    def __init__(self, clob_client: Any):
        """clob_client: an authenticated py_clob_client.client.ClobClient instance."""
        self.client = clob_client
        self._open_orders: dict[str, dict] = {}  # order_id → order metadata

    # ------------------------------------------------------------------
    # Price calculation
    # ------------------------------------------------------------------

    def calculate_limit_price(
        self,
        side: str,              # "BUY" or "SELL"
        orderbook: dict,
        offset_pct: float = 0.005,
    ) -> float | None:
        """
        Place a limit order just inside the spread:
          BUY  → best_bid + offset  (improves best bid)
          SELL → best_ask - offset  (improves best ask)
        Returns None if the book is too thin.
        """
        try:
            asks = orderbook.get("asks", [])
            bids = orderbook.get("bids", [])
            if not asks or not bids:
                return None
            best_ask = float(min(asks, key=lambda x: float(x["price"]))["price"])
            best_bid = float(max(bids, key=lambda x: float(x["price"]))["price"])

            if side.upper() == "BUY":
                price = best_bid + offset_pct
                price = min(price, best_ask - 0.001)   # never cross the spread
            else:
                price = best_ask - offset_pct
                price = max(price, best_bid + 0.001)

            return round(price, 4)
        except (ValueError, TypeError, KeyError) as exc:
            logger.warning("calculate_limit_price failed: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Order management
    # ------------------------------------------------------------------

    def place_maker_order(
        self,
        market_id: str,
        token_id: str,
        side: str,
        size: float,
        price: float,
    ) -> dict | None:
        """
        Place a limit (maker) order via py-clob-client.
        Returns the order response dict or None on failure.
        """
        size = max(MIN_POSITION_USD, min(size, MAX_POSITION_USD))
        logger.info(
            "place_maker_order: market=%s side=%s size=%.2f price=%.4f",
            market_id, side, size, price,
        )
        try:
            from py_clob_client.clob_types import OrderArgs, OrderType

            order_args = OrderArgs(
                token_id=token_id,
                price=price,
                size=size,
                side=side.upper(),
            )
            signed_order = self.client.create_order(order_args)
            resp = self.client.post_order(signed_order, OrderType.GTC)
            order_id = resp.get("orderID") or resp.get("id")
            if order_id:
                self._open_orders[order_id] = {
                    "market_id": market_id,
                    "token_id": token_id,
                    "side": side,
                    "size": size,
                    "price": price,
                    "placed_at": datetime.now(timezone.utc).isoformat(),
                    "status": "open",
                }
            return resp
        except ImportError:
            logger.error("py-clob-client not installed; cannot place maker order")
            return None
        except Exception as exc:
            logger.error("place_maker_order failed: %s", exc)
            return None

    def monitor_fills(self, order_id: str) -> dict | None:
        """Poll order status and return the updated order dict."""
        try:
            order = self.client.get_order(order_id)
            status = order.get("status", "unknown")
            if order_id in self._open_orders:
                self._open_orders[order_id]["status"] = status
            logger.debug("monitor_fills: order=%s status=%s", order_id, status)
            return order
        except Exception as exc:
            logger.warning("monitor_fills(%s) failed: %s", order_id, exc)
            return None

    def cancel_stale_orders(self, max_age_seconds: int = 120) -> list[str]:
        """
        Cancel any open orders older than max_age_seconds.
        Returns list of cancelled order IDs.
        """
        now = datetime.now(timezone.utc)
        cancelled = []
        for order_id, meta in list(self._open_orders.items()):
            if meta.get("status") not in ("open", "OPEN"):
                continue
            placed_at = datetime.fromisoformat(meta["placed_at"])
            age = (now - placed_at).total_seconds()
            if age > max_age_seconds:
                try:
                    self.client.cancel_order(order_id)
                    self._open_orders[order_id]["status"] = "cancelled"
                    cancelled.append(order_id)
                    logger.info("Cancelled stale order %s (age=%.0fs)", order_id, age)
                except Exception as exc:
                    logger.warning("Failed to cancel order %s: %s", order_id, exc)
        return cancelled

    # ------------------------------------------------------------------
    # Session runner
    # ------------------------------------------------------------------

    def run_micro_session(
        self,
        market_id: str,
        token_id_yes: str,
        token_id_no: str,
        orderbook_yes: dict,
        capital_usd: float,
        duration_seconds: int = 300,
    ) -> dict:
        """
        Place both sides of a market and manage fills for duration_seconds.
        Each side gets half the capital.
        Returns a session summary dict.
        """
        half = capital_usd / 2
        session_start = time.time()
        summary = {"market_id": market_id, "fills": [], "cancelled": [], "pnl_estimate": 0.0}

        buy_price = self.calculate_limit_price("BUY", orderbook_yes)
        sell_price = self.calculate_limit_price("SELL", orderbook_yes)

        if buy_price is None or sell_price is None:
            logger.warning("run_micro_session: could not determine limit prices, aborting")
            return summary

        buy_resp = self.place_maker_order(market_id, token_id_yes, "BUY", half, buy_price)
        sell_resp = self.place_maker_order(market_id, token_id_yes, "SELL", half, sell_price)

        buy_id = (buy_resp or {}).get("orderID") or (buy_resp or {}).get("id")
        sell_id = (sell_resp or {}).get("orderID") or (sell_resp or {}).get("id")

        while time.time() - session_start < duration_seconds:
            time.sleep(15)
            if buy_id:
                buy_status = self.monitor_fills(buy_id)
                if (buy_status or {}).get("status") in ("MATCHED", "FILLED"):
                    summary["fills"].append({"side": "BUY", "order_id": buy_id})
            if sell_id:
                sell_status = self.monitor_fills(sell_id)
                if (sell_status or {}).get("status") in ("MATCHED", "FILLED"):
                    summary["fills"].append({"side": "SELL", "order_id": sell_id})
            # Cancel if stale
            cancelled = self.cancel_stale_orders()
            summary["cancelled"].extend(cancelled)

        # Clean up remaining open orders at session end
        remaining = self.cancel_stale_orders(max_age_seconds=0)
        summary["cancelled"].extend(remaining)

        spread = (sell_price - buy_price) if sell_price and buy_price else 0
        summary["pnl_estimate"] = spread * min(half / buy_price if buy_price else 0, half / sell_price if sell_price else 0)
        logger.info("run_micro_session done: %d fills, %d cancelled, est_pnl=%.4f",
                    len(summary["fills"]), len(summary["cancelled"]), summary["pnl_estimate"])
        return summary
