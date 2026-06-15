from config import (
    GAS_COST_USD,
    KALSHI_TAKER_FEE_PCT,
    MAKER_FEE_PCT,
    MIN_REQUIRED_EDGE_PCT,
    POLY_MAKER_REBATE_PCT,
    POLY_TAKER_FEE_PCT,
    RESOLUTION_FEE_PCT,
    TAKER_FEE_PCT,
)


class FeeCalculator:
    """Calculates all-in costs for Polymarket trades."""

    def calculate_taker_cost(self, position_size: float) -> float:
        """Taker fee paid on entry when crossing the spread."""
        return position_size * TAKER_FEE_PCT

    def calculate_maker_cost(self, position_size: float) -> float:
        """Maker fee — free on Polymarket."""
        return position_size * MAKER_FEE_PCT

    def calculate_resolution_fee(self, profit: float) -> float:
        """2% of gross profit taken at resolution."""
        return max(0.0, profit) * RESOLUTION_FEE_PCT

    def calculate_total_round_trip_cost(
        self, position_size: float, expected_payout: float, use_taker: bool = True
    ) -> float:
        """
        Full cost of a round-trip trade:
          entry fee + gas (entry) + resolution fee on profit + gas (exit).
        """
        entry_fee = (
            self.calculate_taker_cost(position_size)
            if use_taker
            else self.calculate_maker_cost(position_size)
        )
        gross_profit = expected_payout - position_size
        resolution_fee = self.calculate_resolution_fee(gross_profit)
        gas_total = GAS_COST_USD * 2  # entry + exit transactions
        return entry_fee + resolution_fee + gas_total

    def calculate_minimum_edge_required(self, position_size: float) -> float:
        """
        Minimum edge (in USD) needed to break even on a taker trade,
        respecting the MIN_REQUIRED_EDGE_PCT floor.
        """
        taker_cost = self.calculate_taker_cost(position_size)
        gas_total = GAS_COST_USD * 2
        # Resolution fee is applied to profit, so we iterate once to estimate it.
        # gross_min = edge before resolution fee; net = gross_min - resolution_fee
        # net = gross_min * (1 - RESOLUTION_FEE_PCT)  =>  gross_min = net / (1 - fee)
        base_cost = taker_cost + gas_total
        # gross edge needed so that (gross - resolution_fee(gross)) >= base_cost
        gross_needed = base_cost / (1 - RESOLUTION_FEE_PCT)
        # Also enforce the absolute minimum edge percentage
        pct_floor = position_size * MIN_REQUIRED_EDGE_PCT
        return max(gross_needed, pct_floor)

    def is_trade_profitable(
        self,
        position_size: float,
        raw_edge_pct: float,
        use_taker: bool = True,
    ) -> bool:
        """
        Returns True only if the raw edge in USD exceeds all combined fees.

        raw_edge_pct: fractional edge (e.g. 0.08 for 8% edge).
        """
        raw_edge_usd = position_size * raw_edge_pct
        min_edge = self.calculate_minimum_edge_required(position_size)
        return raw_edge_usd > min_edge

    def breakdown(
        self,
        position_size: float,
        expected_payout: float,
        use_taker: bool = True,
    ) -> None:
        """Print a human-readable cost breakdown for a proposed trade."""
        entry_fee = (
            self.calculate_taker_cost(position_size)
            if use_taker
            else self.calculate_maker_cost(position_size)
        )
        gross_profit = expected_payout - position_size
        resolution_fee = self.calculate_resolution_fee(gross_profit)
        gas = GAS_COST_USD * 2
        total_cost = entry_fee + resolution_fee + gas
        net_profit = gross_profit - total_cost
        raw_edge_pct = gross_profit / position_size if position_size else 0
        net_edge_pct = net_profit / position_size if position_size else 0

        print("=" * 48)
        print(f"  Trade Cost Breakdown")
        print("=" * 48)
        print(f"  Position size      : ${position_size:.2f}")
        print(f"  Expected payout    : ${expected_payout:.2f}")
        print(f"  Gross profit       : ${gross_profit:.4f}")
        print(f"  Entry fee ({('taker' if use_taker else 'maker'):5s}): ${entry_fee:.4f}")
        print(f"  Resolution fee (2%): ${resolution_fee:.4f}")
        print(f"  Gas (2 tx)         : ${gas:.4f}")
        print(f"  Total fees         : ${total_cost:.4f}")
        print(f"  Net profit         : ${net_profit:.4f}")
        print(f"  Raw edge           : {raw_edge_pct * 100:.2f}%")
        print(f"  Net edge           : {net_edge_pct * 100:.2f}%")
        min_edge = self.calculate_minimum_edge_required(position_size)
        profitable = gross_profit > min_edge
        print(f"  Profitable?        : {'YES ✓' if profitable else 'NO ✗'}")
        print("=" * 48)


class PolymarketFeeCalculator(FeeCalculator):
    """Updated Polymarket fee structure: 1.56% taker, 0.1% maker rebate."""

    def calculate_taker_cost(self, position_size: float) -> float:
        return position_size * POLY_TAKER_FEE_PCT

    def calculate_maker_cost(self, position_size: float) -> float:
        return -position_size * POLY_MAKER_REBATE_PCT  # negative = rebate credited


class KalshiFeeCalculator(FeeCalculator):
    """
    Kalshi fees are embedded in the spread (no separate taker/resolution fee).
    We estimate the spread cost at ~1% of position size as a conservative floor.
    """

    ESTIMATED_SPREAD_COST = KALSHI_TAKER_FEE_PCT if KALSHI_TAKER_FEE_PCT > 0 else 0.01

    def calculate_taker_cost(self, position_size: float) -> float:
        return position_size * self.ESTIMATED_SPREAD_COST

    def calculate_maker_cost(self, position_size: float) -> float:
        return position_size * self.ESTIMATED_SPREAD_COST

    def calculate_resolution_fee(self, profit: float) -> float:
        return 0.0  # Kalshi does not charge a separate resolution fee

    def calculate_total_round_trip_cost(
        self, position_size: float, expected_payout: float, use_taker: bool = True
    ) -> float:
        return self.calculate_taker_cost(position_size)  # no gas, no resolution fee


class CrossPlatformFeeCalculator:
    """Sums fees from both platforms for cross-platform arb profitability checks."""

    def __init__(self) -> None:
        self.poly   = PolymarketFeeCalculator()
        self.kalshi = KalshiFeeCalculator()

    def total_arb_cost(
        self,
        poly_leg_size: float,
        kalshi_leg_size: float,
    ) -> float:
        """Combined fee for both legs of an arb trade."""
        return (
            self.poly.calculate_taker_cost(poly_leg_size)
            + self.poly.calculate_resolution_fee(poly_leg_size * 0.02)
            + GAS_COST_USD * 2
            + self.kalshi.calculate_taker_cost(kalshi_leg_size)
        )

    def is_arb_profitable(
        self,
        poly_size: float,
        kalshi_size: float,
        gross_arb_pct: float,
    ) -> bool:
        """True if gross arb (in USD) exceeds combined fees."""
        total_size = poly_size + kalshi_size
        gross_arb_usd = total_size * gross_arb_pct
        total_cost = self.total_arb_cost(poly_size, kalshi_size)
        return gross_arb_usd > total_cost
