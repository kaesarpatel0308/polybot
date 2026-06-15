import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
POLY_API_KEY = os.getenv("POLY_API_KEY", "")
POLY_API_SECRET = os.getenv("POLY_API_SECRET", "")
POLY_WALLET_ADDRESS = os.getenv("POLY_WALLET_ADDRESS", "")
POLY_PRIVATE_KEY = os.getenv("POLY_PRIVATE_KEY", "")

# --- Fee Constants ---
TAKER_FEE_PCT = 0.01        # 1% taker fee
MAKER_FEE_PCT = 0.00        # 0% maker fee
RESOLUTION_FEE_PCT = 0.02   # 2% of profit
GAS_COST_USD = 0.005        # per transaction

# --- Position Limits ---
MAX_POSITION_USD = 10.0
MIN_POSITION_USD = 2.0
MAX_OPEN_POSITIONS = 10

# --- Edge Requirements ---
MIN_REQUIRED_EDGE_PCT = 0.03    # 3% minimum edge after all fees

# --- Timing ---
SCAN_INTERVAL_SECONDS = 30
WEATHER_SCAN_INTERVAL_SECONDS = 1800   # 30 minutes

# --- Polymarket API ---
CLOB_BASE_URL = "https://clob.polymarket.com"
GAMMA_BASE_URL = "https://gamma-api.polymarket.com"

# --- Weather Strategy Constants ---
ENTRY_THRESHOLD = 0.15          # Buy YES below this price
EXIT_THRESHOLD = 0.45           # Exit YES position above this price
MAX_WEATHER_TRADES_PER_RUN = 5
MIN_HOURS_TO_RESOLUTION = 2

WEATHER_CITIES = ["nyc", "chicago", "miami", "dallas", "seattle", "atlanta"]
NWS_BASE_URL = "https://api.weather.gov"

# --- Logging ---
LOG_FILE = "bot.log"
TRADES_FILE = "trades.json"
SIMULATION_FILE = "simulation.json"

# --- Claude Model ---
CLAUDE_MODEL = "claude-sonnet-4-6"

# --- Kelly Criterion ---
KELLY_FRACTION = 0.25   # Use 25% of full Kelly for conservative sizing

# --- Per-platform fees (additive; old TAKER_FEE_PCT kept for existing code) ---
POLY_TAKER_FEE_PCT    = 0.0156
POLY_MAKER_REBATE_PCT = 0.001
KALSHI_TAKER_FEE_PCT  = 0.0   # embedded in spread
KALSHI_MAKER_FEE_PCT  = 0.0

# --- BTC strategy ---
MAX_BTC_POSITION_USD          = 25.0
MAX_BTC_POSITIONS             = 5
BTC_MIN_HOURS_TO_RESOLUTION   = 0.17   # 10 minutes
BTC_MAX_HOURS_TO_RESOLUTION   = 48.0
ORACLE_LAG_THRESHOLD_USD      = 50.0
BTC_SCAN_INTERVAL_SECONDS     = 60

# --- Ensemble model ---
ENSEMBLE_AGREEMENT_THRESHOLD    = 0.10
ENSEMBLE_DISAGREEMENT_THRESHOLD = 0.20

# --- API budget ---
MONTHLY_API_BUDGET_USD = 300.0
API_COST_FILE          = "api_costs.json"
PREDICTIONS_FILE       = "predictions.json"
STATE_FILE             = "state.json"
BLACKOUT_EVENTS_FILE   = "blackout_events.json"

# --- Cross-platform ---
CROSS_PLATFORM_SCAN_INTERVAL_SECONDS = 60

# --- Portfolio risk ---
WEEKLY_DRAWDOWN_LIMIT_PCT    = 0.15
CATEGORY_EXPOSURE_LIMIT_PCT  = 0.30
PLATFORM_EXPOSURE_LIMIT_PCT  = 0.50

# --- New service credentials ---
KALSHI_API_KEY     = os.getenv("KALSHI_API_KEY", "")
KALSHI_API_SECRET  = os.getenv("KALSHI_API_SECRET", "")
OPENAI_API_KEY     = os.getenv("OPENAI_API_KEY", "")
GEMINI_API_KEY     = os.getenv("GEMINI_API_KEY", "")
NEWSAPI_KEY        = os.getenv("NEWSAPI_KEY", "")
CRYPTOPANIC_KEY    = os.getenv("CRYPTOPANIC_KEY", "")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID", "")
DASHBOARD_PASSWORD = os.getenv("DASHBOARD_PASSWORD", "changeme")
DASHBOARD_PORT     = int(os.getenv("DASHBOARD_PORT", "8080"))
