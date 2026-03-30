"""
app.py — Kwik Tips Flask Backend

Runs scraper on startup, serves predictions, generates betslips,
and persists bet history to SQLite.

Run:
    python app.py

Endpoints:
    GET  /api/predictions          → filtered predictions by league/days
    POST /api/betslip              → generate betslip from bankroll
    GET  /api/history              → all bet history
    POST /api/history              → save a betslip to history
    DELETE /api/history/<id>       → delete a history entry
"""

import os
import json
import sqlite3
import subprocess
import threading
from datetime import datetime
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE        = '/home/roberto/Desktop/football_model'
SCRAPER     = os.path.join(BASE, 'src', 'scraper.py')
PREDICTIONS = os.path.join(BASE, 'predictions', 'predictions.json')
DB_PATH     = os.path.join(BASE, 'predictions', 'history.db')
FRONTEND    = os.path.join(BASE, 'frontend')

app = Flask(__name__, static_folder=FRONTEND, static_url_path='')
CORS(app)

# ── Bet filter thresholds ──────────────────────────────────────────────────────
MIN_PROB      = 0.65   # minimum model probability
MAX_PROB      = 0.93   # discard overconfident predictions
MIN_EDGE      = 0.05   # minimum edge over bookmaker
MIN_ODDS      = 1.50
MAX_ODDS      = 2.50
MAX_BETS      = 4
MAX_ACC_LEGS  = 4
MAX_STAKE_PCT = 0.20   # never risk more than 20% of bankroll on one bet

# ── Risk thresholds (auto-assigned based on edge) ─────────────────────────────
def get_risk_level(edge):
    if edge >= 0.15:   return 'aggressive',  1.00
    elif edge >= 0.08: return 'moderate',    0.50
    else:              return 'conservative', 0.25


# ══════════════════════════════════════════════════════════════════════════════
# DATABASE
# ══════════════════════════════════════════════════════════════════════════════

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute('''
        CREATE TABLE IF NOT EXISTS bet_history (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at  TEXT    NOT NULL,
            bankroll    REAL    NOT NULL,
            mode        TEXT    NOT NULL,
            risk_level  TEXT    NOT NULL,
            total_stake REAL    NOT NULL,
            bets        TEXT    NOT NULL,
            acca_odds   REAL,
            acca_stake  REAL
        )
    ''')
    conn.commit()
    conn.close()


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ══════════════════════════════════════════════════════════════════════════════
# SCRAPER RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def run_scraper(days=7):
    """Run scraper.py in background thread."""
    def _run():
        try:
            print(f"[Kwik Tips] Running scraper for {days} days...")
            result = subprocess.run(
                ['python', SCRAPER, '--days', str(days), '--output', 'json'],
                capture_output=True, text=True, timeout=300
            )
            if result.returncode == 0:
                print("[Kwik Tips] Scraper completed successfully.")
            else:
                print(f"[Kwik Tips] Scraper error: {result.stderr[:500]}")
        except Exception as e:
            print(f"[Kwik Tips] Scraper exception: {e}")
    t = threading.Thread(target=_run, daemon=True)
    t.start()


# ══════════════════════════════════════════════════════════════════════════════
# PREDICTION LOADING & FILTERING
# ══════════════════════════════════════════════════════════════════════════════

def load_predictions():
    if not os.path.exists(PREDICTIONS):
        return None
    with open(PREDICTIONS) as f:
        return json.load(f)


def filter_predictions(data, league_filter='all', pred_filter='all'):
    """Return flat list of matches with valid real odds."""
    matches = []
    for league_name, league_matches in data.get('leagues', {}).items():
        if league_filter != 'all' and league_name != league_filter:
            continue
        for m in league_matches:
            # Skip if no real odds
            if not m.get('avg_over') or not m.get('avg_under'):
                continue
            if pred_filter != 'all' and m.get('prediction') != pred_filter:
                continue
            m['league'] = league_name
            matches.append(m)
    return matches


def qualify_for_betslip(matches):
    """
    Apply strict bet quality filters.
    Returns list of qualified bets with Kelly data.
    """
    qualified = []

    for m in matches:
        prob      = m['over_prob'] / 100 if m['prediction'] == 'OVER 2.5' else m['under_prob'] / 100
        odds      = m['avg_over']        if m['prediction'] == 'OVER 2.5' else m['avg_under']

        if not odds:
            continue

        implied   = 1 / odds
        edge      = prob - implied

        # ── Apply filters ──
        if prob  < MIN_PROB:   continue   # not confident enough
        if prob  > MAX_PROB:   continue   # overconfident — filtered out
        if edge  < MIN_EDGE:   continue   # no real edge
        if odds  < MIN_ODDS:   continue   # odds too short
        if odds  > MAX_ODDS:   continue   # odds too long

        # ── Kelly calculation ──
        b             = odds - 1
        kelly_f       = (b * prob - (1 - prob)) / b
        if kelly_f <= 0:
            continue

        risk_label, kelly_mult = get_risk_level(edge)
        adj_kelly     = kelly_f * kelly_mult
        score         = prob * edge

        qualified.append({
            **m,
            'probability':  round(prob, 4),
            'odds':         odds,
            'implied_prob': round(implied, 4),
            'edge':         round(edge, 4),
            'edge_pct':     round(edge * 100, 1),
            'kelly_f':      round(kelly_f, 4),
            'adj_kelly':    round(adj_kelly, 4),
            'risk_level':   risk_label,
            'score':        round(score, 4),
        })

    # Rank by score descending, take top MAX_BETS
    qualified.sort(key=lambda x: x['score'], reverse=True)
    return qualified[:MAX_BETS]


# ══════════════════════════════════════════════════════════════════════════════
# BETSLIP ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def build_betslip(bets, bankroll):
    """Compute stakes for singles and accumulator."""
    singles = []
    total_stake = 0

    for bet in bets:
        raw_stake   = bankroll * bet['adj_kelly']
        stake       = round(min(raw_stake, bankroll * MAX_STAKE_PCT), 2)
        stake       = max(stake, 0.50)  # minimum meaningful stake
        total_stake += stake

        singles.append({
            'match':        f"{bet['home']} vs {bet['away']}",
            'date':         bet['date'],
            'league':       bet['league'],
            'prediction':   bet['prediction'],
            'probability':  bet['probability'],
            'odds':         bet['odds'],
            'implied_prob': bet['implied_prob'],
            'edge_pct':     bet['edge_pct'],
            'risk_level':   bet['risk_level'],
            'stake':        stake,
        })

    # ── Accumulator ──
    acca = None
    acca_legs = bets[:MAX_ACC_LEGS]
    if len(acca_legs) >= 2:
        acca_odds   = round(1.0, 4)
        acca_prob   = 1.0
        for b in acca_legs:
            acca_odds *= b['odds']
            acca_prob *= b['probability']
        acca_odds = round(acca_odds, 2)
        acca_prob = round(acca_prob, 4)

        b_acca      = acca_odds - 1
        acca_kelly  = (b_acca * acca_prob - (1 - acca_prob)) / b_acca if b_acca > 0 else 0
        # Use conservative Kelly for accas always (high risk)
        acca_adj    = acca_kelly * 0.25
        acca_stake  = round(min(bankroll * acca_adj, bankroll * 0.05), 2)  # cap at 5%
        acca_stake  = max(acca_stake, 0) if acca_kelly > 0 else 0

        acca = {
            'legs':       [f"{b['home']} vs {b['away']} — {b['prediction']}" for b in acca_legs],
            'total_odds': acca_odds,
            'probability': acca_prob,
            'stake':      acca_stake,
            'warning':    'Accumulator significantly increases risk. Stake is capped at 5% bankroll.',
        }

    # ── Risk assessment ──
    stake_pct    = total_stake / bankroll if bankroll > 0 else 0
    avg_edge     = sum(b['edge_pct'] for b in bets) / len(bets) if bets else 0
    risk_label   = 'HIGH' if stake_pct > 0.15 or len(bets) >= 4 else \
                   'MEDIUM' if stake_pct > 0.08 else 'LOW'

    return {
        'bankroll':          round(bankroll, 2),
        'num_bets':          len(singles),
        'total_stake':       round(total_stake, 2),
        'remaining_bankroll': round(bankroll - total_stake, 2),
        'stake_pct':         round(stake_pct * 100, 1),
        'avg_edge_pct':      round(avg_edge, 1),
        'risk_indicator':    risk_label,
        'singles':           singles,
        'accumulator':       acca,
    }


# ══════════════════════════════════════════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return send_from_directory(FRONTEND, 'index.html')


@app.route('/api/predictions')
def get_predictions():
    data = load_predictions()
    if not data:
        return jsonify({'error': 'No predictions available. Scraper may still be running.'}), 404

    league_filter = request.args.get('league', 'all')
    pred_filter   = request.args.get('prediction', 'all')

    matches = filter_predictions(data, league_filter, pred_filter)

    # Filter out overconfident predictions for display too
    matches = [m for m in matches if
               (m['over_prob'] / 100 <= MAX_PROB if m['prediction'] == 'OVER 2.5'
                else m['under_prob'] / 100 <= MAX_PROB)]

    return jsonify({
        'generated_at': data.get('generated_at'),
        'total':        len(matches),
        'matches':      matches,
    })


@app.route('/api/betslip', methods=['POST'])
def generate_betslip():
    body     = request.get_json()
    bankroll = float(body.get('bankroll', 0))

    if bankroll <= 0:
        return jsonify({'error': 'Invalid bankroll. Must be greater than 0.'}), 400

    data = load_predictions()
    if not data:
        return jsonify({'error': 'No predictions available.'}), 404

    matches   = filter_predictions(data)
    qualified = qualify_for_betslip(matches)

    if not qualified:
        return jsonify({
            'message': 'No high-quality bets available today. Check back tomorrow.',
            'bankroll': bankroll,
            'singles': [],
            'accumulator': None,
        })

    betslip = build_betslip(qualified, bankroll)
    return jsonify(betslip)


@app.route('/api/history', methods=['GET'])
def get_history():
    conn = get_db()
    rows = conn.execute(
        'SELECT * FROM bet_history ORDER BY created_at DESC LIMIT 50'
    ).fetchall()
    conn.close()
    history = []
    for row in rows:
        entry = dict(row)
        entry['bets'] = json.loads(entry['bets'])
        history.append(entry)
    return jsonify(history)


@app.route('/api/history', methods=['POST'])
def save_history():
    body = request.get_json()
    conn = get_db()
    conn.execute('''
        INSERT INTO bet_history
          (created_at, bankroll, mode, risk_level, total_stake, bets, acca_odds, acca_stake)
        VALUES (?,?,?,?,?,?,?,?)
    ''', (
        datetime.now().isoformat(),
        body.get('bankroll'),
        body.get('mode', 'singles'),
        body.get('risk_indicator', 'MEDIUM'),
        body.get('total_stake'),
        json.dumps(body.get('singles', [])),
        body.get('accumulator', {}).get('total_odds') if body.get('accumulator') else None,
        body.get('accumulator', {}).get('stake') if body.get('accumulator') else None,
    ))
    conn.commit()
    conn.close()
    return jsonify({'status': 'saved'}), 201


@app.route('/api/history/<int:entry_id>', methods=['DELETE'])
def delete_history(entry_id):
    conn = get_db()
    conn.execute('DELETE FROM bet_history WHERE id = ?', (entry_id,))
    conn.commit()
    conn.close()
    return jsonify({'status': 'deleted'})


@app.route('/api/refresh', methods=['POST'])
def refresh_predictions():
    """Manually trigger scraper refresh."""
    days = int(request.get_json().get('days', 7))
    run_scraper(days)
    return jsonify({'status': 'Scraper started in background.'})


@app.route('/api/status')
def status():
    has_predictions = os.path.exists(PREDICTIONS)
    generated_at    = None
    if has_predictions:
        data = load_predictions()
        generated_at = data.get('generated_at') if data else None
    return jsonify({
        'status':         'online',
        'predictions':    has_predictions,
        'generated_at':   generated_at,
    })


# ══════════════════════════════════════════════════════════════════════════════
# STARTUP
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 55)
    print("  KWIK TIPS — Backend Starting")
    print("=" * 55)
    init_db()
    run_scraper(days=7)   # auto-run scraper on startup
    app.run(debug=False, host='0.0.0.0', port=5000)#!/usr/bin/python3

print("give me a bottle of rum!")
