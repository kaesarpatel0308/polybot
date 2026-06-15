import logging
from datetime import datetime, timezone
from typing import Any

from config import (
    GAS_COST_USD,
    POLY_API_KEY,
    POLY_API_SECRET,
    POLY_PRIVATE_KEY,
    POLY_WALLET_ADDRESS,
    TAKER_FEE_PCT,
)

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TradeExecutor:
    """
    Wraps py-clob-client with structured logging on every action.
    All methods log: timestamp, market, size, price, fee paid.
    """

    def __init__(self):
        self.client: Any = None
        self._connected = False

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        """Authenticate with Polymarket CLOB API using configured credentials."""
        try:
            from py_clob_client.client import ClobClient
            from py_clob_client.constants import POLYGON

            from py_clob_client.clob_types import ApiCreds
            self.client = ClobClient(
                host="https://clob.polymarket.com",
                chain_id=POLYGON,
                key=POLY_PRIVATE_KEY,
                creds=ApiCreds(
                    api_key=POLY_API_KEY,
                    api_secret=POLY_API_SECRET,
                    api_passphrase="",
                ),
            )
            # Verify connection by fetching server time (unauthenticated, always available)
            self.client.get_server_time()
            logger.info("[executor] Connected. Wallet: %s", POLY_WALLET_ADDRESS)
            self._connected = True
            return True
        except ImportError:
            logger.error("py-clob-client not installed. Run: pip install py-clob-client")
            return False
        except Exception as exc:
            logger.error("[executor] Connection failed: %s", exc)
            return False

    def _require_connection(self) -> None:
        if not self._connected or self.client is None:
            raise RuntimeError("TradeExecutor not connected. Call connect() first.")

    # ------------------------------------------------------------------
    # Account
    # ------------------------------------------------------------------

    def get_balance(self) -> float:
        """Return USDC balance (in USD) of the configured wallet."""
        self._require_connection()
        try:
            from py_clob_client.clob_types import BalanceAllowanceParams, AssetType
            params = BalanceAllowanceParams(asset_type=AssetType.COLLATERAL)
            raw = self.client.get_balance_allowance(params)
            balance = float(raw.get("balance", 0)) if isinstance(raw, dict) else 0.0
            logger.info("[executor] Balance: $%.4f", balance)
            return balance
        except Exception as exc:
            logger.error("[executor] get_balance failed: %s", exc)
            return 0.0

    def get_positions(self) -> list[dict]:
        """Return current open positions."""
        self._require_connection()
        try:
            positions = self.client.get_positions() or []
            logger.info("[executor] Open positions: %d", len(positions))
            return positions
        except Exception as exc:
            logger.error("[executor] get_positions failed: %s", exc)
            return []

    # ------------------------------------------------------------------
    # Order placement
    # ------------------------------------------------------------------

    def buy_shares(
        self,
        market_id: str,
        outcome: str,          # "YES" or "NO"
        size_usd: float,
        order_type: str = "limit",
        price: float | None = None,
    ) -> dict:
        """
        Buy shares for a given outcome.
        order_type: 'limit' (maker, 0% fee) or 'market' (taker, 1% fee).
        price: required for limit orders; ignored for market orders.
        """
        self._require_connection()
        fee_paid = size_usd * TAKER_FEE_PCT if order_type == "market" else 0.0
        logger.info(
            "[executor] BUY %s | market=%s | outcome=%s | size=$%.2f | price=%s | fee=$%.4f | ts=%s",
            order_type, market_id, outcome, size_usd, price, fee_paid, _now_iso(),
        )
        try:
            from py_clob_client.clob_types import OrderArgs, OrderType

            # Look up the token_id for the requested outcome
            token_id = self._get_token_id(market_id, outcome)
            effective_price = price if price else self._get_best_ask(token_id)
            if effective_price is None:
                raise ValueError("Cannot determine price for limit order")

            size_shares = size_usd / effective_price
            order_args = OrderArgs(token_id=token_id, price=effective_price, size=size_shares, side="BUY")
            signed = self.client.create_order(order_args)
            ot = OrderType.GTC if order_type == "limit" else OrderType.FOK
            resp = self.client.post_order(signed, ot)
            logger.info("[executor] BUY order response: %s", resp)
            return {
                "action": "buy",
                "market_id": market_id,
                "outcome": outcome,
                "size_usd": size_usd,
                "price": effective_price,
                "fee_paid": fee_paid,
                "gas": GAS_COST_USD,
                "timestamp": _now_iso(),
                "response": resp,
            }
        except Exception as exc:
            logger.error("[executor] buy_shares failed: %s", exc)
            raise

    def sell_shares(
        self,
        market_id: str,
        outcome: str,
        size_usd: float,
        price: float | None = None,
    ) -> dict:
        """Sell (or exit) shares for a given outcome via limit order."""
        self._require_connection()
        logger.info(
            "[executor] SELL | market=%s | outcome=%s | size=$%.2f | price=%s | ts=%s",
            market_id, outcome, size_usd, price, _now_iso(),
        )
        try:
            from py_clob_client.clob_types import OrderArgs, OrderType

            token_id = self._get_token_id(market_id, outcome)
            effective_price = price if price else self._get_best_bid(token_id)
            if effective_price is None:
                raise ValueError("Cannot determine price for sell limit order")

            size_shares = size_usd / effective_price
            order_args = OrderArgs(token_id=token_id, price=effective_price, size=size_shares, side="SELL")
            signed = self.client.create_order(order_args)
            resp = self.client.post_order(signed, OrderType.GTC)
            logger.info("[executor] SELL order response: %s", resp)
            return {
                "action": "sell",
                "market_id": market_id,
                "outcome": outcome,
                "size_usd": size_usd,
                "price": effective_price,
                "fee_paid": 0.0,
                "gas": GAS_COST_USD,
                "timestamp": _now_iso(),
                "response": resp,
            }
        except Exception as exc:
            logger.error("[executor] sell_shares failed: %s", exc)
            raise

    def execute_arb(
        self,
        market_id: str,
        yes_token_id: str,
        no_token_id: str,
        yes_size_usd: float,
        no_size_usd: float,
        yes_price: float,
        no_price: float,
    ) -> dict:
        """
        Execute an intra-market arbitrage: buy both YES and NO when combined < $0.97.
        Both legs placed as limit orders to avoid taker fees where possible.
        """
        self._require_connection()
        combined = yes_price + no_price
        logger.info(
            "[executor] ARB | market=%s | YES=%.4f NO=%.4f combined=%.4f | ts=%s",
            market_id, yes_price, no_price, combined, _now_iso(),
        )
        yes_result = self.buy_shares(market_id, "YES", yes_size_usd, order_type="limit", price=yes_price)
        no_result = self.buy_shares(market_id, "NO", no_size_usd, order_type="limit", price=no_price)
        total_cost = yes_size_usd + no_size_usd
        expected_payout = max(yes_size_usd / yes_price, no_size_usd / no_price)  # one leg wins $1
        return {
            "action": "arb",
            "market_id": market_id,
            "yes_order": yes_result,
            "no_order": no_result,
            "total_cost_usd": total_cost,
            "combined_price": combined,
            "expected_payout_estimate": expected_payout,
            "timestamp": _now_iso(),
        }

    def cancel_all_open_orders(self) -> None:
        """Cancel every open order — called on graceful shutdown."""
        if not self._connected or self.client is None:
            return
        try:
            resp = self.client.cancel_all()
            logger.info("[executor] cancel_all_open_orders: %s", resp)
        except Exception as exc:
            logger.error("[executor] cancel_all_open_orders failed: %s", exc)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_token_id(self, market_id: str, outcome: str) -> str:
        """Fetch the outcome token ID from the CLOB market endpoint."""
        try:
            market = self.client.get_market(market_id)
            tokens = market.get("tokens") or market.get("outcomes") or []
            for t in tokens:
                if (t.get("outcome") or t.get("name") or "").upper() == outcome.upper():
                    return t.get("token_id") or t.get("tokenId") or t.get("id")
        except Exception:
            pass
        # Fallback: assume market_id is already the token_id (some endpoints)
        return market_id

    def _get_best_ask(self, token_id: str) -> float | None:
        try:
            book = self.client.get_order_book(token_id)
            asks = book.get("asks", [])
            if asks:
                return float(min(asks, key=lambda x: float(x["price"]))["price"])
        except Exception:
            pass
        return None

    def _get_best_bid(self, token_id: str) -> float | None:
        try:
            book = self.client.get_order_book(token_id)
            bids = book.get("bids", [])
            if bids:
                return float(max(bids, key=lambda x: float(x["price"]))["price"])
        except Exception:
            pass
        return None
