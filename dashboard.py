"""
Local web dashboard for the Polymarket trading bot.
Reads state.json written by main.py every 30 seconds.
Password-protected via DASHBOARD_PASSWORD env var.

Run standalone:  python dashboard.py
Or launched automatically by main.py as a subprocess.
"""
import functools
import json
import os
from pathlib import Path

from flask import Flask, jsonify, redirect, render_template_string, request, session

from config import DASHBOARD_PASSWORD, DASHBOARD_PORT, STATE_FILE

app = Flask(__name__)
app.secret_key = os.urandom(32)

# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def require_auth(f):
    @functools.wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("authenticated"):
            return redirect("/login")
        return f(*args, **kwargs)
    return decorated


@app.route("/login", methods=["GET", "POST"])
def login():
    error = ""
    if request.method == "POST":
        if request.form.get("password") == DASHBOARD_PASSWORD:
            session["authenticated"] = True
            return redirect("/")
        error = "Invalid password."
    return render_template_string(_LOGIN_HTML, error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


# ---------------------------------------------------------------------------
# Main dashboard
# ---------------------------------------------------------------------------

@app.route("/")
@require_auth
def index():
    state = _read_state()
    return render_template_string(_DASHBOARD_HTML, state=state)


@app.route("/api/state")
@require_auth
def api_state():
    return jsonify(_read_state())


@app.route("/api/control", methods=["POST"])
@require_auth
def api_control():
    data = request.get_json(silent=True) or {}
    action = data.get("action", "")
    state = _read_state()
    overrides = state.get("manual_overrides", {"paused": False, "halt_trading": False})

    if action == "pause":
        overrides["paused"] = True
    elif action == "resume":
        overrides["paused"] = False
    elif action == "halt":
        overrides["halt_trading"] = True
    elif action == "close_all":
        overrides["close_all_requested"] = True
    else:
        return jsonify({"ok": False, "error": f"unknown action: {action}"}), 400

    state["manual_overrides"] = overrides
    _write_state(state)
    return jsonify({"ok": True, "overrides": overrides})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_state() -> dict:
    path = Path(STATE_FILE)
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return {
        "timestamp": "—",
        "mode": "unknown",
        "uptime_seconds": 0,
        "balances": {},
        "open_positions": [],
        "daily_pnl": 0.0,
        "api_costs": {},
        "model_performance": {},
        "system_health": {},
        "manual_overrides": {"paused": False, "halt_trading": False},
    }


def _write_state(state: dict) -> None:
    path = Path(STATE_FILE)
    tmp  = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.rename(path)


# ---------------------------------------------------------------------------
# HTML templates (self-contained, no external files)
# ---------------------------------------------------------------------------

_LOGIN_HTML = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Polybot Login</title>
<style>
  body{font-family:monospace;background:#0d1117;color:#c9d1d9;display:flex;justify-content:center;align-items:center;height:100vh;margin:0}
  .box{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:2rem 2.5rem;width:320px}
  h2{margin-top:0;color:#58a6ff}
  input{width:100%;padding:.5rem;background:#0d1117;border:1px solid #30363d;color:#c9d1d9;border-radius:4px;box-sizing:border-box;font-size:1rem}
  button{width:100%;margin-top:1rem;padding:.6rem;background:#238636;border:none;color:#fff;border-radius:4px;font-size:1rem;cursor:pointer}
  button:hover{background:#2ea043}
  .err{color:#f85149;margin-top:.5rem;font-size:.9rem}
</style>
</head>
<body>
<div class="box">
  <h2>🤖 Polybot</h2>
  <form method="post">
    <input type="password" name="password" placeholder="Password" autofocus>
    <button type="submit">Login</button>
    {% if error %}<div class="err">{{ error }}</div>{% endif %}
  </form>
</div>
</body>
</html>"""

_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Polybot Dashboard</title>
<meta http-equiv="refresh" content="15">
<style>
  *{box-sizing:border-box}
  body{font-family:monospace;background:#0d1117;color:#c9d1d9;margin:0;padding:1rem}
  h1{color:#58a6ff;margin:.5rem 0 1rem}
  .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:1rem}
  .card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:1rem}
  .card h3{margin:.2rem 0 .8rem;color:#8b949e;font-size:.85rem;text-transform:uppercase;letter-spacing:.05em}
  .metric{font-size:1.6rem;font-weight:bold;color:#f0f6fc}
  .sub{font-size:.8rem;color:#8b949e;margin-top:.2rem}
  .green{color:#3fb950} .red{color:#f85149} .yellow{color:#d29922}
  .badge{display:inline-block;padding:.1rem .5rem;border-radius:4px;font-size:.75rem;font-weight:bold}
  .badge-green{background:#238636;color:#fff} .badge-red{background:#b91c1c;color:#fff}
  .badge-yellow{background:#9e6a03;color:#fff}
  table{width:100%;border-collapse:collapse;font-size:.82rem}
  th{color:#8b949e;text-align:left;padding:.3rem .4rem;border-bottom:1px solid #21262d}
  td{padding:.3rem .4rem;border-bottom:1px solid #161b22}
  .controls{display:flex;gap:.5rem;flex-wrap:wrap;margin-bottom:1rem}
  .btn{padding:.4rem .9rem;border:none;border-radius:4px;cursor:pointer;font-family:monospace;font-size:.85rem}
  .btn-pause{background:#9e6a03;color:#fff} .btn-resume{background:#238636;color:#fff}
  .btn-halt{background:#b91c1c;color:#fff}
  .status-bar{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:.5rem 1rem;margin-bottom:1rem;display:flex;gap:1.5rem;flex-wrap:wrap;font-size:.82rem}
  .sep{color:#30363d}
</style>
</head>
<body>
<h1>🤖 Polybot Dashboard</h1>

{% set overrides = state.get('manual_overrides', {}) %}
{% set paused = overrides.get('paused', false) %}
{% set halted = overrides.get('halt_trading', false) %}

<div class="status-bar">
  <span>Mode: <strong>{{ state.get('mode', '?')|upper }}</strong></span>
  <span class="sep">|</span>
  <span>Updated: {{ state.get('timestamp', '?')[:19] }}</span>
  <span class="sep">|</span>
  <span>Uptime: {{ (state.get('uptime_seconds', 0) // 60) }}m</span>
  <span class="sep">|</span>
  <span>Status:
    {% if halted %}<span class="badge badge-red">HALTED</span>
    {% elif paused %}<span class="badge badge-yellow">PAUSED</span>
    {% else %}<span class="badge badge-green">RUNNING</span>{% endif %}
  </span>
</div>

<div class="controls">
  {% if not paused %}<button class="btn btn-pause" onclick="ctrl('pause')">⏸ Pause</button>
  {% else %}<button class="btn btn-resume" onclick="ctrl('resume')">▶ Resume</button>{% endif %}
  <button class="btn btn-halt" onclick="if(confirm('Halt all trading?')) ctrl('halt')">🛑 Halt</button>
  <button class="btn" style="background:#1f6feb;color:#fff" onclick="ctrl('close_all')">✕ Close All</button>
  <a href="/logout" style="text-decoration:none"><button class="btn" style="background:#21262d;color:#c9d1d9">Logout</button></a>
</div>

<div class="grid">

  <!-- Balances -->
  <div class="card">
    <h3>Balances</h3>
    {% set bal = state.get('balances', {}) %}
    <div class="metric">${{ "%.2f"|format(bal.get('polymarket_usd', 0)) }}</div>
    <div class="sub">Polymarket USDC</div>
    {% if bal.get('kalshi_usd') %}
    <div class="metric" style="font-size:1.2rem;margin-top:.6rem">${{ "%.2f"|format(bal.get('kalshi_usd', 0)) }}</div>
    <div class="sub">Kalshi USD</div>
    {% endif %}
  </div>

  <!-- P&L -->
  <div class="card">
    <h3>P&amp;L</h3>
    {% set pnl = state.get('daily_pnl', 0) %}
    <div class="metric {{ 'green' if pnl >= 0 else 'red' }}">${{ "%+.4f"|format(pnl) }}</div>
    <div class="sub">Today's realised P&L</div>
    {% set wpnl = state.get('weekly_pnl', 0) %}
    <div style="margin-top:.6rem;color:{{ '#3fb950' if wpnl >= 0 else '#f85149' }}">${{ "%+.4f"|format(wpnl) }} this week</div>
  </div>

  <!-- API Costs -->
  <div class="card">
    <h3>API Costs</h3>
    {% set costs = state.get('api_costs', {}) %}
    <div class="metric">${{ "%.4f"|format(costs.get('daily_usd', 0)) }}</div>
    <div class="sub">Today</div>
    <div style="margin-top:.5rem">${{ "%.2f"|format(costs.get('monthly_usd', 0)) }} / ${{ "%.0f"|format(costs.get('budget_usd', 300)) }} this month</div>
    <div style="margin-top:.3rem;font-size:.8rem;color:#8b949e">Remaining: ${{ "%.2f"|format(costs.get('budget_remaining_usd', 300)) }}</div>
  </div>

  <!-- System Health -->
  <div class="card">
    <h3>System Health</h3>
    {% set h = state.get('system_health', {}) %}
    <div><span class="badge {{ 'badge-green' if h.get('executor_connected') else 'badge-red' }}">Executor {{ 'OK' if h.get('executor_connected') else 'DOWN' }}</span></div>
    <div style="margin-top:.5rem"><span class="badge {{ 'badge-green' if h.get('budget_ok', true) else 'badge-red' }}">Budget {{ 'OK' if h.get('budget_ok', true) else 'EXCEEDED' }}</span></div>
    <div class="sub" style="margin-top:.6rem">Last general scan: {{ h.get('last_general_scan', '—')[:19] }}</div>
    <div class="sub">Last BTC scan: {{ h.get('last_btc_scan', '—')[:19] }}</div>
    <div class="sub">Last weather scan: {{ h.get('last_weather_scan', '—')[:19] }}</div>
  </div>

  <!-- Model Performance -->
  <div class="card">
    <h3>Model Performance</h3>
    {% set perf = state.get('model_performance', {}) %}
    {% if perf %}
    <table>
      <tr><th>Model</th><th>Brier ↓</th><th>N</th></tr>
      {% for model, stats in perf.items() %}
      <tr>
        <td>{{ model }}</td>
        <td>{{ "%.4f"|format(stats.get('brier', 0) or 0) if stats.get('brier') else '—' }}</td>
        <td>{{ stats.get('n', 0) }}</td>
      </tr>
      {% endfor %}
    </table>
    {% else %}
    <div class="sub">No resolved predictions yet.</div>
    {% endif %}
  </div>

</div><!-- /grid -->

<!-- Open Positions -->
{% set positions = state.get('open_positions', []) %}
<div class="card" style="margin-top:1rem">
  <h3>Open Positions ({{ positions|length }})</h3>
  {% if positions %}
  <table>
    <tr><th>Platform</th><th>Market</th><th>Side</th><th>Size</th><th>P&L</th></tr>
    {% for p in positions %}
    <tr>
      <td>{{ p.get('platform','poly') }}</td>
      <td title="{{ p.get('market_title','') }}">{{ (p.get('market_title','?'))[:50] }}</td>
      <td>{{ p.get('outcome','?') }}</td>
      <td>${{ "%.2f"|format(p.get('size_usd', 0)) }}</td>
      {% set upnl = p.get('unrealized_pnl', 0) or 0 %}
      <td class="{{ 'green' if upnl >= 0 else 'red' }}">${{ "%+.4f"|format(upnl) }}</td>
    </tr>
    {% endfor %}
  </table>
  {% else %}
  <div class="sub">No open positions.</div>
  {% endif %}
</div>

<script>
function ctrl(action) {
  fetch('/api/control', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action})
  }).then(r => r.json()).then(d => {
    if (d.ok) location.reload();
    else alert('Error: ' + d.error);
  });
}
</script>
</body>
</html>"""


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=DASHBOARD_PORT, debug=False)
