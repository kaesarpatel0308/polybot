import logging
import math
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from kalshi_scanner import KALSHI_REST_BASE, KalshiScanner

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Kalshi contracts are $0.01 per share (cents-denominated)
_CONTRACT_SIZE_USD = 0.01


class KalshiExecutor:
    """
    Places and manages orders on Kalshi via REST API v2.
    Mirrors TradeExecutor's interface so CrossPlatformArbitrage can use both
    platforms interchangeably.
    """

    def __init__(self, scanner: KalshiScanner):
        self._scanner = scanner
        self._session = scanner._session  # reuse authenticated session

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        """Verify connection by fetching balance."""
        try:
            balance = self.get_balance()
            logger.info("KalshiExecutor: connected, balance=$%.2f", balance)
            return True
        except Exception as exc:
            logger.error("KalshiExecutor.connect error: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Account
    # ------------------------------------------------------------------

    def get_balance(self) -> float:
        """Return available USD balance."""
        try:
            resp = self._session.get(f"{KALSHI_REST_BASE}/portfolio/balance", timeout=10)
            resp.raise_for_status()
            data = resp.json()
            # Kalshi returns balance in cents
            cents = data.get("balance") or data.get("available_balance") or 0
            return float(cents) / 100
        except Exception as exc:
            logger.error("KalshiExecutor.get_balance error: %s", exc)
            return 0.0

    def get_positions(self) -> list[dict]:
        """Return open positions."""
        try:
            resp = self._session.get(
                f"{KALSHI_REST_BASE}/portfolio/positions",
                params={"settlement_status": "unsettled"},
                timeout=10,
            )
            resp.raise_for_status()
            positions = resp.json().get("market_positions", [])
            return [self._normalize_position(p) for p in positions]
        except Exception as exc:
            logger.error("KalshiExecutor.get_positions error: %s", exc)
            return []

    # ------------------------------------------------------------------
    # Order placement
    # ------------------------------------------------------------------

    def buy_shares(
        self,
        market_ticker: str,
        outcome: str,          # "YES" or "NO"
        size_usd: float,
        order_type: str = "limit",
        price: float | None = None,
    ) -> dict:
        """Place a buy order. size_usd is converted to contract count."""
        side = "yes" if outcome.upper() == "YES" else "no"
        # Fetch current price if not provided
        if price is None:
            try:
                ob = self._scanner.get_orderbook(market_ticker)
                if ob:
                    asks = ob.get("yes", {}).get("asks", []) if side == "yes" else ob.get("no", {}).get("asks", [])
                    if asks:
                        price = float(asks[0][0]) / 100  # Kalshi prices in cents
            except Exception:
                pass
        if price is None:
            price = 0.5

        count = max(1, math.floor(size_usd / _CONTRACT_SIZE_USD))
        price_cents = max(1, min(99, round(price * 100)))

        order_payload = {
            "ticker": market_ticker,
            "side": side,
            "action": "buy",
            "type": "limit" if order_type == "limit" else "market",
            "count": count,
            "yes_price": price_cents if side == "yes" else 100 - price_cents,
        }

        try:
            resp = self._session.post(
                f"{KALSHI_REST_BASE}/portfolio/orders",
                json={"order": order_payload},
                timeout=10,
            )
            resp.raise_for_status()
            order_data = resp.json().get("order", {})
            logger.info(
                "KalshiExecutor: BUY %s %s × %d @ %d¢",
                side.upper(), market_ticker, count, price_cents,
            )
            return {
                "platform": "kalshi",
                "order_id": order_data.get("order_id"),
                "market_id": market_ticker,
                "outcome": outcome.upper(),
                "size_usd": size_usd,
                "price": price,
                "count": count,
                "status": order_data.get("status"),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as exc:
            logger.error("KalshiExecutor.buy_shares error: %s", exc)
            raise

    def sell_shares(
        self,
        market_ticker: str,
        outcome: str,
        size_usd: float,
        price: float | None = None,
    ) -> dict:
        side = "yes" if outcome.upper() == "YES" else "no"
        count = max(1, math.floor(size_usd / _CONTRACT_SIZE_USD))
        price_cents = max(1, min(99, round((price or 0.5) * 100)))

        order_payload = {
            "ticker": market_ticker,
            "side": side,
            "action": "sell",
            "type": "limit",
            "count": count,
            "yes_price": price_cents if side == "yes" else 100 - price_cents,
        }

        try:
            resp = self._session.post(
                f"{KALSHI_REST_BASE}/portfolio/orders",
                json={"order": order_payload},
                timeout=10,
            )
            resp.raise_for_status()
            order_data = resp.json().get("order", {})
            logger.info(
                "KalshiExecutor: SELL %s %s × %d @ %d¢",
                side.upper(), market_ticker, count, price_cents,
            )
            return {
                "platform": "kalshi",
                "order_id": order_data.get("order_id"),
                "market_id": market_ticker,
                "outcome": outcome.upper(),
                "size_usd": size_usd,
                "price": price or 0.5,
                "count": count,
                "status": order_data.get("status"),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as exc:
            logger.error("KalshiExecutor.sell_shares error: %s", exc)
            raise

    def cancel_all_open_orders(self) -> None:
        """Cancel all resting orders."""
        try:
            resp = self._session.get(
                f"{KALSHI_REST_BASE}/portfolio/orders",
                params={"status": "resting"},
                timeout=10,
            )
            resp.raise_for_status()
            orders = resp.json().get("orders", [])
            for order in orders:
                oid = order.get("order_id")
                if oid:
                    try:
                        self._session.delete(
                            f"{KALSHI_REST_BASE}/portfolio/orders/{oid}",
                            timeout=10,
                        )
                    except Exception as exc:
                        logger.warning("KalshiExecutor: failed to cancel %s: %s", oid, exc)
            logger.info("KalshiExecutor: cancelled %d orders", len(orders))
        except Exception as exc:
            logger.error("KalshiExecutor.cancel_all_open_orders error: %s", exc)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_position(raw: dict) -> dict:
        return {
            "platform": "kalshi",
            "market_id": raw.get("ticker", ""),
            "outcome": "YES",
            "size_usd": float(raw.get("total_cost", 0)) / 100,
            "quantity": raw.get("position", 0),
            "market_title": raw.get("market_title", ""),
        }
