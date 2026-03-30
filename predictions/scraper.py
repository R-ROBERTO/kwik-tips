"""
scraper.py — Automated match scraper, feature builder, and predictor.

Fetches upcoming fixtures and odds for all 5 major European leagues,
computes rolling features from historical data, feeds the model, and
outputs predictions organized by league.

Usage:
    python scraper.py                  # predict all upcoming matches
    python scraper.py --days 7         # matches in next 7 days (default 3)
    python scraper.py --output json    # save to predictions.json
    python scraper.py --output print   # print to terminal (default)

Requires .env file at project root with:
    FOOTBALL_DATA_API_KEY=your_key
    ODDS_API_KEY=your_key
"""

import os
import json
import time
import argparse
import requests
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
from dotenv import load_dotenv

# ── Load environment variables ─────────────────────────────────────────────────
load_dotenv('/home/roberto/Desktop/football_model/.env')

FOOTBALL_API_KEY = os.getenv('FOOTBALL_DATA_API_KEY')
ODDS_API_KEY     = os.getenv('ODDS_API_KEY')

# ── Paths ──────────────────────────────────────────────────────────────────────
MODEL_PATH   = '/home/roberto/Desktop/football_model/models/lgbm_ou_FINAL.pkl'
HISTORY_PATH = '/home/roberto/Desktop/football_model/data/processed/engineered_features_cleaned.csv'
OUTPUT_PATH  = '/home/roberto/Desktop/football_model/predictions/predictions.json'

# ── League configuration ───────────────────────────────────────────────────────
LEAGUES = {
    'PL':  {'name': 'Premier League',    'code': 'E0',  'odds_key': 'soccer_england_premier_league'},
    'PD':  {'name': 'La Liga',           'code': 'SP1', 'odds_key': 'soccer_spain_la_liga'},
    'BL1': {'name': 'Bundesliga',        'code': 'D1',  'odds_key': 'soccer_germany_bundesliga'},
    'SA':  {'name': 'Serie A',           'code': 'I1',  'odds_key': 'soccer_italy_serie_a'},
    'FL1': {'name': 'Ligue 1',           'code': 'F1',  'odds_key': 'soccer_france_ligue_one'},
}

LEAGUE_MAP = {'D1': 0, 'E0': 1, 'F1': 2, 'I1': 3, 'SP1': 4}

# ── Team name mapping: API name → historical data name ─────────────────────────
TEAM_NAME_MAP = {
    # Premier League
    'Arsenal FC': 'Arsenal',
    'Aston Villa FC': 'Aston Villa',
    'AFC Bournemouth': 'Bournemouth',
    'Brentford FC': 'Brentford',
    'Brighton & Hove Albion FC': 'Brighton',
    'Burnley FC': 'Burnley',
    'Chelsea FC': 'Chelsea',
    'Crystal Palace FC': 'Crystal Palace',
    'Everton FC': 'Everton',
    'Fulham FC': 'Fulham',
    'Ipswich Town FC': 'Ipswich',
    'Leeds United FC': 'Leeds',
    'Leicester City FC': 'Leicester',
    'Liverpool FC': 'Liverpool',
    'Luton Town FC': 'Luton',
    'Manchester City FC': 'Man City',
    'Manchester United FC': 'Man United',
    'Newcastle United FC': 'Newcastle',
    'Nottingham Forest FC': "Nott'M Forest",
    'Sheffield United FC': 'Sheffield United',
    'Southampton FC': 'Southampton',
    'Tottenham Hotspur FC': 'Tottenham',
    'Watford FC': 'Watford',
    'West Ham United FC': 'West Ham',
    'Wolverhampton Wanderers FC': 'Wolves',
    # Bundesliga
    'FC Augsburg': 'Augsburg',
    'FC Bayern München': 'Bayern Munich',
    'DSC Arminia Bielefeld': 'Bielefeld',
    'VfL Bochum 1848': 'Bochum',
    'Borussia Dortmund': 'Dortmund',
    'Eintracht Frankfurt': 'Ein Frankfurt',
    '1. FC Köln': 'Fc Koln',
    'Fortuna Düsseldorf': 'Fortuna Dusseldorf',
    'SC Freiburg': 'Freiburg',
    'Hamburger SV': 'Hamburg',
    'Hannover 96': 'Hannover',
    '1. FC Heidenheim 1846': 'Heidenheim',
    'Hertha BSC': 'Hertha',
    'TSG 1899 Hoffenheim': 'Hoffenheim',
    'Holstein Kiel': 'Holstein Kiel',
    'RB Leipzig': 'Rb Leipzig',
    'Bayer 04 Leverkusen': 'Leverkusen',
    'Borussia Mönchengladbach': "M'Gladbach",
    '1. FSV Mainz 05': 'Mainz',
    'FC St. Pauli 1910': 'St Pauli',
    'VfB Stuttgart': 'Stuttgart',
    '1. FC Union Berlin': 'Union Berlin',
    'SV Werder Bremen': 'Werder Bremen',
    'VfL Wolfsburg': 'Wolfsburg',
    # Serie A
    'Atalanta BC': 'Atalanta',
    'Bologna FC 1909': 'Bologna',
    'Cagliari Calcio': 'Cagliari',
    'AC Monza': 'Monza',
    'Como 1907': 'Como',
    'US Cremonese': 'Cremonese',
    'Empoli FC': 'Empoli',
    'ACF Fiorentina': 'Fiorentina',
    'Frosinone Calcio': 'Frosinone',
    'Genoa CFC': 'Genoa',
    'FC Internazionale Milano': 'Inter',
    'Juventus FC': 'Juventus',
    'SS Lazio': 'Lazio',
    'US Lecce': 'Lecce',
    'AC Milan': 'Milan',
    'SSC Napoli': 'Napoli',
    'Parma Calcio 1913': 'Parma',
    'AC Pisa 1909': 'Pisa',
    'AS Roma': 'Roma',
    'US Salernitana 1919': 'Salernitana',
    'UC Sampdoria': 'Sampdoria',
    'US Sassuolo Calcio': 'Sassuolo',
    'Spezia Calcio': 'Spezia',
    'Torino FC': 'Torino',
    'Udinese Calcio': 'Udinese',
    'Venezia FC': 'Venezia',
    'Hellas Verona FC': 'Verona',
    # La Liga
    'Deportivo Alavés': 'Alaves',
    'UD Almería': 'Almeria',
    'Athletic Club': 'Ath Bilbao',
    'Club Atlético de Madrid': 'Ath Madrid',
    'FC Barcelona': 'Barcelona',
    'Real Betis Balompié': 'Betis',
    'Cádiz CF': 'Cadiz',
    'RC Celta de Vigo': 'Celta',
    'RCD Espanyol de Barcelona': 'Espanol',
    'Getafe CF': 'Getafe',
    'Girona FC': 'Girona',
    'Granada CF': 'Granada',
    'SD Huesca': 'Huesca',
    'UD Las Palmas': 'Las Palmas',
    'CD Leganés': 'Leganes',
    'Levante UD': 'Levante',
    'RCD Mallorca': 'Mallorca',
    'CA Osasuna': 'Osasuna',
    'Real Oviedo': 'Oviedo',
    'Real Madrid CF': 'Real Madrid',
    'Sevilla FC': 'Sevilla',
    'Real Sociedad de Fútbol': 'Sociedad',
    'Valencia CF': 'Valencia',
    'Real Valladolid CF': 'Valladolid',
    'Rayo Vallecano de Madrid': 'Vallecano',
    'Villarreal CF': 'Villarreal',
    'Elche CF': 'Elche',
    # Ligue 1
    'Angers SCO': 'Angers',
    'Racing Club de Lens': 'Lens',
    'AJ Auxerre': 'Auxerre',
    'Stade Brestois 29': 'Brest',
    'Clermont Foot 63': 'Clermont',
    'Le Havre AC': 'Le Havre',
    'RC Lens': 'Lens',
    'Lille OSC': 'Lille',
    'FC Lorient': 'Lorient',
    'Olympique Lyonnais': 'Lyon',
    'Olympique de Marseille': 'Marseille',
    'FC Metz': 'Metz',
    'AS Monaco FC': 'Monaco',
    'Montpellier HSC': 'Montpellier',
    'FC Nantes': 'Nantes',
    'OGC Nice': 'Nice',
    'Nîmes Olympique': 'Nimes',
    'Paris FC': 'Paris Fc',
    'Paris Saint-Germain FC': 'Paris Sg',
    'Stade de Reims': 'Reims',
    'Stade Rennais FC 1901': 'Rennes',
    'RC Strasbourg Alsace': 'Strasbourg',
    'Toulouse FC': 'Toulouse',
    'ES Troyes AC': 'Troyes',
}


# ══════════════════════════════════════════════════════════════════════════════
# 1. FIXTURES — football-data.org
# ══════════════════════════════════════════════════════════════════════════════

def normalize_team_name(name):
    """Map API team name to historical data team name."""
    return TEAM_NAME_MAP.get(name, name)


def fetch_fixtures(league_code, days_ahead=3):
    """Fetch upcoming fixtures from football-data.org."""
    headers = {'X-Auth-Token': FOOTBALL_API_KEY}
    date_from = datetime.today().strftime('%Y-%m-%d')
    date_to   = (datetime.today() + timedelta(days=days_ahead)).strftime('%Y-%m-%d')

    url = f'https://api.football-data.org/v4/competitions/{league_code}/matches'
    params = {'dateFrom': date_from, 'dateTo': date_to, 'status': 'SCHEDULED'}

    try:
        resp = requests.get(url, headers=headers, params=params, timeout=10)
        resp.raise_for_status()
        matches = resp.json().get('matches', [])

        fixtures = []
        for m in matches:
            fixtures.append({
                'match_id':   m['id'],
                'date':       m['utcDate'][:10],
                'home_team':  normalize_team_name(m['homeTeam']['name']),
                'away_team':  normalize_team_name(m['awayTeam']['name']),
                'league_code': LEAGUES[league_code]['code'],
                'league_name': LEAGUES[league_code]['name'],
            })
        return fixtures

    except requests.exceptions.HTTPError as e:
        print(f"  ⚠ Fixtures API error for {league_code}: {e}")
        return []
    except Exception as e:
        print(f"  ⚠ Unexpected error fetching fixtures for {league_code}: {e}")
        return []


# ══════════════════════════════════════════════════════════════════════════════
# 2. ODDS — the-odds-api.com
# ══════════════════════════════════════════════════════════════════════════════

def fetch_odds(odds_key):
    """Fetch Over/Under 2.5 and match result odds from the-odds-api.com."""
    url = f'https://api.the-odds-api.com/v4/sports/{odds_key}/odds/'
    params = {
        'apiKey':  ODDS_API_KEY,
        'regions': 'eu',
        'markets': 'h2h,totals',
        'oddsFormat': 'decimal',
    }

    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        odds_map = {}
        for match in data:
            home = match.get('home_team', '')
            away = match.get('away_team', '')
            key  = f"{home}|{away}"

            result = {
                'avg_over': None, 'avg_under': None,
                'avgh': None, 'avgd': None, 'avga': None,
            }

            over_prices  = []
            under_prices = []
            home_prices  = []
            draw_prices  = []
            away_prices  = []

            for bookie in match.get('bookmakers', []):
                for market in bookie.get('markets', []):
                    if market['key'] == 'totals':
                        for outcome in market.get('outcomes', []):
                            if outcome['name'] == 'Over' and outcome.get('point') == 2.5:
                                over_prices.append(outcome['price'])
                            elif outcome['name'] == 'Under' and outcome.get('point') == 2.5:
                                under_prices.append(outcome['price'])
                    elif market['key'] == 'h2h':
                        for outcome in market.get('outcomes', []):
                            if outcome['name'] == home:
                                home_prices.append(outcome['price'])
                            elif outcome['name'] == 'Draw':
                                draw_prices.append(outcome['price'])
                            elif outcome['name'] == away:
                                away_prices.append(outcome['price'])

            if over_prices:
                result['avg_over']  = round(sum(over_prices) / len(over_prices), 2)
            if under_prices:
                result['avg_under'] = round(sum(under_prices) / len(under_prices), 2)
            if home_prices:
                result['avgh'] = round(sum(home_prices) / len(home_prices), 2)
            if draw_prices:
                result['avgd'] = round(sum(draw_prices) / len(draw_prices), 2)
            if away_prices:
                result['avga'] = round(sum(away_prices) / len(away_prices), 2)

            odds_map[key] = result

        return odds_map

    except requests.exceptions.HTTPError as e:
        print(f"  ⚠ Odds API error: {e}")
        return {}
    except Exception as e:
        print(f"  ⚠ Unexpected error fetching odds: {e}")
        return {}


def match_odds(fixture, odds_map):
    """
    Try to match a fixture to its odds entry.
    Uses fuzzy matching since team names differ between APIs.
    """
    home = fixture['home_team']
    away = fixture['away_team']

    # Try exact match first
    key = f"{home}|{away}"
    if key in odds_map:
        return odds_map[key]

    # Try partial match
    for odds_key, odds_val in odds_map.items():
        oh, oa = odds_key.split('|')
        if (home[:4].lower() in oh.lower() or oh[:4].lower() in home.lower()) and \
           (away[:4].lower() in oa.lower() or oa[:4].lower() in away.lower()):
            return odds_val

    # Return defaults if no match found
    return {'avg_over': 1.90, 'avg_under': 1.90, 'avgh': 2.2, 'avgd': 3.4, 'avga': 3.2}


# ══════════════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING — from historical data
# ══════════════════════════════════════════════════════════════════════════════

def load_history():
    df = pd.read_csv(HISTORY_PATH)
    df['date'] = pd.to_datetime(df['date'])
    return df


def compute_rolling(df, team, team_col, goal_col, against_col, window):
    team_data = df[df[team_col] == team].sort_values('date').tail(window)
    if len(team_data) == 0:
        return 1.3, 1.2, 0.1
    gf = team_data[goal_col].mean()
    ga = team_data[against_col].mean()
    return round(gf, 3), round(ga, 3), round(gf - ga, 3)


def compute_form(df, team, team_col, window):
    team_data = df[df[team_col] == team].sort_values('date').tail(window)
    if len(team_data) == 0:
        return 0, 0
    points = wins = 0
    for _, row in team_data.iterrows():
        if team_col == 'hometeam':
            if row['full_time_home_goals'] > row['full_time_away_goals']:
                points += 3; wins += 1
            elif row['full_time_home_goals'] == row['full_time_away_goals']:
                points += 1
        else:
            if row['full_time_away_goals'] > row['full_time_home_goals']:
                points += 3; wins += 1
            elif row['full_time_away_goals'] == row['full_time_home_goals']:
                points += 1
    return points, wins


def compute_h2h(df, home, away, match_date):
    h2h = df[
        (((df['hometeam'] == home) & (df['awayteam'] == away)) |
         ((df['hometeam'] == away) & (df['awayteam'] == home))) &
        (df['date'] < match_date)
    ]
    if len(h2h) == 0:
        return 2.5, 0.5, 0.0
    goals_avg    = (h2h['full_time_home_goals'] + h2h['full_time_away_goals']).mean()
    home_wins    = len(h2h[h2h['hometeam'] == home])
    home_win_rate = home_wins / len(h2h)
    goal_diffs   = h2h.apply(
        lambda r: r['full_time_home_goals'] - r['full_time_away_goals']
        if r['hometeam'] == home else r['full_time_away_goals'] - r['full_time_home_goals'],
        axis=1
    )
    return round(goals_avg, 3), round(home_win_rate, 3), round(goal_diffs.mean(), 3)


def compute_league_stats(df, league, match_date):
    data = df[(df['league'] == league) & (df['date'] < match_date)].tail(200)
    if len(data) == 0:
        return 2.7, 0.45, 0.25
    avg_goals     = (data['full_time_home_goals'] + data['full_time_away_goals']).mean()
    home_win_rate = (data['full_time_home_goals'] > data['full_time_away_goals']).mean()
    draw_rate     = (data['full_time_home_goals'] == data['full_time_away_goals']).mean()
    return round(avg_goals, 3), round(home_win_rate, 3), round(draw_rate, 3)


def build_feature_row(fixture, odds, df_hist, model_features):
    home       = fixture['home_team']
    away       = fixture['away_team']
    league     = fixture['league_code']
    match_date = pd.to_datetime(fixture['date'])

    avg_over  = odds.get('avg_over')  or 1.90
    avg_under = odds.get('avg_under') or 1.90
    avgh      = odds.get('avgh')      or 2.20
    avgd      = odds.get('avgd')      or 3.40
    avga      = odds.get('avga')      or 3.20

    row = {}

    # Rolling stats
    for window, suffix in [(3, 'MA3'), (5, 'MA5'), (10, 'MA10')]:
        gf, ga, gd = compute_rolling(df_hist, home, 'hometeam',
                                     'full_time_home_goals', 'full_time_away_goals', window)
        row[f'H_GoalsFor_{suffix}']     = gf
        row[f'H_GoalsAgainst_{suffix}'] = ga
        row[f'H_GoalDiff_{suffix}']     = gd

        gf, ga, gd = compute_rolling(df_hist, away, 'awayteam',
                                     'full_time_away_goals', 'full_time_home_goals', window)
        row[f'A_GoalsFor_{suffix}']     = gf
        row[f'A_GoalsAgainst_{suffix}'] = ga
        row[f'A_GoalDiff_{suffix}']     = gd

    # Form
    for window, suffix in [(3, 'L3'), (5, 'L5')]:
        hp, hw = compute_form(df_hist, home, 'hometeam', window)
        ap, aw = compute_form(df_hist, away, 'awayteam', window)
        row[f'H_FormPoints_{suffix}'] = hp
        row[f'H_FormWins_{suffix}']   = hw
        row[f'A_FormPoints_{suffix}'] = ap
        row[f'A_FormWins_{suffix}']   = aw

    # H2H
    h2h_avg, h2h_hwr, h2h_gd = compute_h2h(df_hist, home, away, match_date)
    row['H2H_GoalsAvg']    = h2h_avg
    row['H2H_HomeWinRate'] = h2h_hwr
    row['H2H_GoalDiffAvg'] = h2h_gd

    # League stats
    lg, lhwr, ldr = compute_league_stats(df_hist, league, match_date)
    row['League_AvgGoals']    = lg
    row['League_HomeWinRate'] = lhwr
    row['League_DrawRate']    = ldr

    # Match context
    row['Match_DayOfWeek']  = match_date.weekday()
    row['Match_Month']      = match_date.month
    row['Match_IsWeekend']  = int(match_date.weekday() >= 5)
    season_start = df_hist['date'].min()
    season_end   = df_hist['date'].max()
    season_len   = max((season_end - season_start).days, 1)
    row['Season_Progress'] = min(1.0, (match_date - season_start).days / season_len)

    # League encoded
    row['league_encoded'] = LEAGUE_MAP.get(league, 1)

    # Odds — fill all bookmaker columns
    odds_fill = {
        'b365h': avgh, 'b365d': avgd, 'b365a': avga,
        'bwh': avgh, 'bwd': avgd, 'bwa': avga,
        'gbh': avgh, 'gbd': avgd, 'gba': avga,
        'iwh': avgh, 'iwd': avgd, 'iwa': avga,
        'lbh': avgh, 'lbd': avgd, 'lba': avga,
        'sbh': avgh, 'sbd': avgd, 'sba': avga,
        'whh': avgh, 'whd': avgd, 'wha': avga,
        'sjh': avgh, 'sjd': avgd, 'sja': avga,
        'vch': avgh, 'vcd': avgd, 'vca': avga,
        'bsh': avgh, 'bsd': avgd, 'bsa': avga,
        'bb1x2': 38, 'bbmxh': avgh, 'bbavh': avgh,
        'bbmxd': avgd, 'bbavd': avgd, 'bbmxa': avga, 'bbava': avga,
        'bbou': 35,
        'bbmx>2.5': avg_over, 'bbav>2.5': avg_over,
        'bbmx<2.5': avg_under, 'bbav<2.5': avg_under,
        'bbah': 30, 'bbahh': -0.25,
        'bbmxahh': 1.95, 'bbavahh': 1.92, 'bbmxaha': 1.95, 'bbavaha': 1.92,
        'psh': avgh, 'psd': avgd, 'psa': avga,
        'psch': avgh, 'pscd': avgd, 'psca': avga,
        'maxh': avgh, 'maxd': avgd, 'maxa': avga,
        'avgh': avgh, 'avgd': avgd, 'avga': avga,
        'b365>2.5': avg_over, 'b365<2.5': avg_under,
        'p>2.5': avg_over, 'p<2.5': avg_under,
        'max>2.5': avg_over, 'max<2.5': avg_under,
        'avg>2.5': avg_over, 'avg<2.5': avg_under,
        'ahh': -0.25,
        'b365ahh': 1.95, 'b365aha': 1.95, 'pahh': 1.92, 'paha': 1.92,
        'maxahh': 1.98, 'maxaha': 1.98, 'avgahh': 1.93, 'avgaha': 1.93,
        'b365ch': avgh, 'b365cd': avgd, 'b365ca': avga,
        'bwch': avgh, 'bwcd': avgd, 'bwca': avga,
        'iwch': avgh, 'iwcd': avgd, 'iwca': avga,
        'whch': avgh, 'whcd': avgd, 'whca': avga,
        'vcch': avgh, 'vccd': avgd, 'vcca': avga,
        'maxch': avgh, 'maxcd': avgd, 'maxca': avga,
        'avgch': avgh, 'avgcd': avgd, 'avgca': avga,
        'b365c>2.5': avg_over, 'b365c<2.5': avg_under,
        'pc>2.5': avg_over, 'pc<2.5': avg_under,
        'maxc>2.5': avg_over, 'maxc<2.5': avg_under,
        'avgc>2.5': avg_over, 'avgc<2.5': avg_under,
        'ahch': -0.25,
        'b365cahh': 1.95, 'b365caha': 1.95, 'pcahh': 1.92, 'pcaha': 1.92,
        'maxcahh': 1.98, 'maxcaha': 1.98, 'avgcahh': 1.93, 'avgcaha': 1.93,
        'bfh': avgh, 'bfd': avgd, 'bfa': avga,
        '1xbh': avgh, '1xbd': avgd, '1xba': avga,
        'bfeh': avgh, 'bfed': avgd, 'bfea': avga,
        'bfe>2.5': avg_over, 'bfe<2.5': avg_under,
        'bfeahh': 1.93, 'bfeaha': 1.93,
        'bfch': avgh, 'bfcd': avgd, 'bfca': avga,
        '1xbch': avgh, '1xbcd': avgd, '1xbca': avga,
        'bfech': avgh, 'bfecd': avgd, 'bfeca': avga,
        'bfec>2.5': avg_over, 'bfec<2.5': avg_under,
        'bfecahh': 1.93, 'bfecaha': 1.93,
        'bfdh': avgh, 'bfdd': avgd, 'bfda': avga,
        'bmgmh': avgh, 'bmgmd': avgd, 'bmgma': avga,
        'bvh': avgh, 'bvd': avgd, 'bva': avga,
        'clh': avgh, 'cld': avgd, 'cla': avga,
        'bfdch': avgh, 'bfdcd': avgd, 'bfdca': avga,
        'bmgmch': avgh, 'bmgmcd': avgd, 'bmgmca': avga,
        'bvch': avgh, 'bvcd': avgd, 'bvca': avga,
        'clch': avgh, 'clcd': avgd, 'clca': avga,
        'lbch': avgh, 'lbcd': avgd, 'lbca': avga,
    }
    row.update(odds_fill)

    # Build DataFrame and align to model features
    X = pd.DataFrame([row])
    X.columns = X.columns.str.replace('>', 'gt', regex=False).str.replace('<', 'lt', regex=False)
    for col in model_features:
        if col not in X.columns:
            X[col] = 0.0
    X = X[model_features]

    return X


# ══════════════════════════════════════════════════════════════════════════════
# 4. MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_predictions(days_ahead=3, output_mode='print'):
    print(f"\n{'='*60}")
    print(f"  FOOTBALL OVER/UNDER 2.5 PREDICTION ENGINE")
    print(f"  Fetching matches for next {days_ahead} days...")
    print(f"{'='*60}\n")

    # Load model and history once
    model         = joblib.load(MODEL_PATH)
    model_features = model.booster_.feature_name()
    df_hist       = load_history()

    all_predictions = {}

    for league_code, league_info in LEAGUES.items():
        league_name = league_info['name']
        print(f"── {league_name} ──────────────────────────────────────")

        # Fetch fixtures
        fixtures = fetch_fixtures(league_code, days_ahead)
        if not fixtures:
            print(f"  No upcoming fixtures found.\n")
            continue

        print(f"  Found {len(fixtures)} fixtures. Fetching odds...")

        # Fetch odds
        odds_map = fetch_odds(league_info['odds_key'])
        time.sleep(1)  # be respectful to the API

        league_predictions = []

        for fixture in fixtures:
            odds = match_odds(fixture, odds_map)

            # Build features and predict
            try:
                X          = build_feature_row(fixture, odds, df_hist, model_features)
                proba      = model.predict_proba(X)[0]
                under_prob = proba[0]
                over_prob  = proba[1]
                prediction = 'OVER 2.5' if over_prob > under_prob else 'UNDER 2.5'
                confidence = max(over_prob, under_prob)

                # Edge detection
                edge = None
                if odds.get('avg_over'):
                    implied_over = 1 / odds['avg_over'] * 100
                    diff = over_prob * 100 - implied_over
                    if abs(diff) > 4:
                        edge = f"{diff:+.1f}% on Over 2.5"

                result = {
                    'date':        fixture['date'],
                    'home':        fixture['home_team'],
                    'away':        fixture['away_team'],
                    'league':      league_name,
                    'prediction':  prediction,
                    'over_prob':   round(over_prob * 100, 1),
                    'under_prob':  round(under_prob * 100, 1),
                    'confidence':  round(confidence * 100, 1),
                    'avg_over':    odds.get('avg_over'),
                    'avg_under':   odds.get('avg_under'),
                    'edge':        edge,
                }
                league_predictions.append(result)

                # Print
                edge_str = f"  ⚡ Edge: {edge}" if edge else ""
                print(f"  {fixture['date']}  {fixture['home_team']} vs {fixture['away_team']}")
                print(f"    → {prediction}  ({confidence*100:.1f}% confidence) | "
                      f"Over: {over_prob*100:.1f}%  Under: {under_prob*100:.1f}%{edge_str}")

            except Exception as e:
                print(f"  ⚠ Error predicting {fixture['home_team']} vs {fixture['away_team']}: {e}")

        all_predictions[league_name] = league_predictions
        print()

    # Save to JSON if requested
    if output_mode == 'json':
        os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
        output = {
            'generated_at': datetime.now().isoformat(),
            'days_ahead':   days_ahead,
            'leagues':      all_predictions,
        }
        with open(OUTPUT_PATH, 'w') as f:
            json.dump(output, f, indent=2)
        print(f"Predictions saved to: {OUTPUT_PATH}")

    return all_predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Football Over/Under 2.5 Predictions')
    parser.add_argument('--days',   type=int, default=3,
                        help='Number of days ahead to fetch fixtures (default: 3)')
    parser.add_argument('--output', type=str, default='print',
                        choices=['print', 'json'],
                        help='Output mode: print to terminal or save to JSON (default: print)')
    args = parser.parse_args()

    run_predictions(days_ahead=args.days, output_mode=args.output)