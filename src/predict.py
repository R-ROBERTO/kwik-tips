"""
predict.py — Over/Under 2.5 Goals Prediction Script

Usage:
    python predict.py --home "Arsenal" --away "Chelsea" --date "2026-04-05" \
                      --league "E0" \
                      --avg_over 1.85 --avg_under 2.10 \
                      --b365_over 1.80 --b365_under 2.05 \
                      --avgh 2.10 --avgd 3.40 --avga 3.60

Minimum required args: --home, --away, --date, --league, --avg_over, --avg_under
All other odds default to avg_over/avg_under if not provided.
"""

import argparse
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from sklearn.preprocessing import LabelEncoder

# ── paths ──────────────────────────────────────────────────────────────────────
MODEL_PATH   = '/home/roberto/Desktop/football_model/models/lgbm_ou_FINAL.pkl'
HISTORY_PATH = '/home/roberto/Desktop/football_model/data/processed/engineered_features_cleaned.csv'

# ── league encoding map (must match training) ──────────────────────────────────
LEAGUE_MAP = {'D1': 0, 'E0': 1, 'F1': 2, 'I1': 3, 'SP1': 4}

# ── leakage columns to drop ────────────────────────────────────────────────────
DROP = [
    'full_time_home_goals', 'full_time_away_goals', 'full_time_result',
    'hthg', 'half_time_away_goals', 'half_time_result',
    'hs', 'as', 'hst', 'ast', 'hf', 'af', 'hc', 'ac', 'hy', 'ay', 'hr', 'ar',
    'div', 'date', 'hometeam', 'awayteam', 'referee', 'match_pair', 'time', 'season',
    'ft_goals', 'Target', 'correct_target',
]


def load_history():
    df = pd.read_csv(HISTORY_PATH)
    df['date'] = pd.to_datetime(df['date'])
    return df


def compute_rolling(df, team, team_col, goal_col, against_col, window):
    """Compute rolling average goals for a team from historical data."""
    team_data = df[df[team_col] == team].sort_values('date')
    if len(team_data) == 0:
        return None, None, None
    gf = team_data[goal_col].iloc[-window:].mean()
    ga = team_data[against_col].iloc[-window:].mean()
    gd = gf - ga
    return round(gf, 3), round(ga, 3), round(gd, 3)


def compute_form(df, team, team_col, window):
    """Compute form points and wins from last N matches."""
    team_data = df[df[team_col] == team].sort_values('date').tail(window)
    if len(team_data) == 0:
        return 0, 0

    points = 0
    wins = 0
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


def compute_h2h(df, home_team, away_team, match_date):
    """Compute head-to-head stats before the match date."""
    h2h = df[
        (((df['hometeam'] == home_team) & (df['awayteam'] == away_team)) |
         ((df['hometeam'] == away_team) & (df['awayteam'] == home_team))) &
        (df['date'] < match_date)
    ]
    if len(h2h) == 0:
        return 2.5, 0.5, 0.0

    goals_avg = (h2h['full_time_home_goals'] + h2h['full_time_away_goals']).mean()
    home_wins = len(h2h[h2h['hometeam'] == home_team])
    home_win_rate = home_wins / len(h2h)
    goal_diffs = h2h.apply(
        lambda r: r['full_time_home_goals'] - r['full_time_away_goals']
        if r['hometeam'] == home_team
        else r['full_time_away_goals'] - r['full_time_home_goals'],
        axis=1
    )
    return round(goals_avg, 3), round(home_win_rate, 3), round(goal_diffs.mean(), 3)


def compute_league_stats(df, league, match_date):
    """Compute league-level stats from matches before the given date."""
    league_data = df[(df['league'] == league) & (df['date'] < match_date)].tail(200)
    if len(league_data) == 0:
        return 2.7, 0.45, 0.25

    avg_goals    = (league_data['full_time_home_goals'] + league_data['full_time_away_goals']).mean()
    home_win_rate = (league_data['full_time_home_goals'] > league_data['full_time_away_goals']).mean()
    draw_rate    = (league_data['full_time_home_goals'] == league_data['full_time_away_goals']).mean()
    return round(avg_goals, 3), round(home_win_rate, 3), round(draw_rate, 3)


def build_feature_row(args, df, match_date):
    """Build a single feature row for prediction."""
    home  = args.home
    away  = args.away
    league = args.league

    # ── rolling goal stats ────────────────────────────────────────────────────
    row = {}

    for window, suffix in [(3, 'MA3'), (5, 'MA5'), (10, 'MA10')]:
        gf, ga, gd = compute_rolling(df, home, 'hometeam',
                                     'full_time_home_goals', 'full_time_away_goals', window)
        row[f'H_GoalsFor_{suffix}']     = gf if gf is not None else 1.3
        row[f'H_GoalsAgainst_{suffix}'] = ga if ga is not None else 1.2
        row[f'H_GoalDiff_{suffix}']     = gd if gd is not None else 0.1

        gf, ga, gd = compute_rolling(df, away, 'awayteam',
                                     'full_time_away_goals', 'full_time_home_goals', window)
        row[f'A_GoalsFor_{suffix}']     = gf if gf is not None else 1.1
        row[f'A_GoalsAgainst_{suffix}'] = ga if ga is not None else 1.4
        row[f'A_GoalDiff_{suffix}']     = gd if gd is not None else -0.3

    # ── form ──────────────────────────────────────────────────────────────────
    for window, suffix in [(3, 'L3'), (5, 'L5')]:
        hp, hw = compute_form(df, home, 'hometeam', window)
        ap, aw = compute_form(df, away, 'awayteam', window)
        row[f'H_FormPoints_{suffix}'] = hp
        row[f'H_FormWins_{suffix}']   = hw
        row[f'A_FormPoints_{suffix}'] = ap
        row[f'A_FormWins_{suffix}']   = aw

    # ── H2H ──────────────────────────────────────────────────────────────────
    h2h_avg, h2h_hwr, h2h_gd = compute_h2h(df, home, away, match_date)
    row['H2H_GoalsAvg']     = h2h_avg
    row['H2H_HomeWinRate']  = h2h_hwr
    row['H2H_GoalDiffAvg']  = h2h_gd

    # ── league stats ──────────────────────────────────────────────────────────
    lg, lhwr, ldr = compute_league_stats(df, league, match_date)
    row['League_AvgGoals']    = lg
    row['League_HomeWinRate'] = lhwr
    row['League_DrawRate']    = ldr

    # ── match context ─────────────────────────────────────────────────────────
    row['Match_DayOfWeek']  = match_date.weekday()
    row['Match_Month']      = match_date.month
    row['Match_IsWeekend']  = int(match_date.weekday() >= 5)

    season_start = df['date'].min()
    season_end   = df['date'].max()
    season_len   = (season_end - season_start).days
    row['Season_Progress'] = min(1.0, (match_date - season_start).days / season_len)

    # ── league encoded ────────────────────────────────────────────────────────
    row['league_encoded'] = LEAGUE_MAP.get(league, 1)

    # ── bookmaker odds ────────────────────────────────────────────────────────
    avg_over  = args.avg_over
    avg_under = args.avg_under
    b365_over  = args.b365_over  or avg_over
    b365_under = args.b365_under or avg_under
    avgh  = args.avgh  or 2.2
    avgd  = args.avgd  or 3.4
    avga  = args.avga  or 3.2
    b365h = args.b365h or avgh
    b365d = args.b365d or avgd
    b365a = args.b365a or avga

    # Fill all odds columns with sensible defaults derived from user inputs
    odds_defaults = {
        'b365h': b365h, 'b365d': b365d, 'b365a': b365a,
        'bwh': avgh,  'bwd': avgd,  'bwa': avga,
        'gbh': avgh,  'gbd': avgd,  'gba': avga,
        'iwh': avgh,  'iwd': avgd,  'iwa': avga,
        'lbh': avgh,  'lbd': avgd,  'lba': avga,
        'sbh': avgh,  'sbd': avgd,  'sba': avga,
        'whh': avgh,  'whd': avgd,  'wha': avga,
        'sjh': avgh,  'sjd': avgd,  'sja': avga,
        'vch': avgh,  'vcd': avgd,  'vca': avga,
        'bsh': avgh,  'bsd': avgd,  'bsa': avga,
        'bb1x2': 38,
        'bbmxh': avgh, 'bbavh': avgh,
        'bbmxd': avgd, 'bbavd': avgd,
        'bbmxa': avga, 'bbava': avga,
        'bbou': 35,
        'bbmx>2.5': avg_over,  'bbav>2.5': avg_over,
        'bbmx<2.5': avg_under, 'bbav<2.5': avg_under,
        'bbah': 30, 'bbahh': -0.25,
        'bbmxahh': 1.95, 'bbavahh': 1.92,
        'bbmxaha': 1.95, 'bbavaha': 1.92,
        'psh': avgh, 'psd': avgd, 'psa': avga,
        'psch': avgh, 'pscd': avgd, 'psca': avga,
        'maxh': avgh, 'maxd': avgd, 'maxa': avga,
        'avgh': avgh, 'avgd': avgd, 'avga': avga,
        'b365>2.5': b365_over,  'b365<2.5': b365_under,
        'p>2.5': avg_over,  'p<2.5': avg_under,
        'max>2.5': avg_over, 'max<2.5': avg_under,
        'avg>2.5': avg_over, 'avg<2.5': avg_under,
        'ahh': -0.25,
        'b365ahh': 1.95, 'b365aha': 1.95,
        'pahh': 1.92,    'paha': 1.92,
        'maxahh': 1.98,  'maxaha': 1.98,
        'avgahh': 1.93,  'avgaha': 1.93,
        # Closing odds — mirror opening
        'b365ch': b365h, 'b365cd': b365d, 'b365ca': b365a,
        'bwch': avgh, 'bwcd': avgd, 'bwca': avga,
        'iwch': avgh, 'iwcd': avgd, 'iwca': avga,
        'whch': avgh, 'whcd': avgd, 'whca': avga,
        'vcch': avgh, 'vccd': avgd, 'vcca': avga,
        'maxch': avgh, 'maxcd': avgd, 'maxca': avga,
        'avgch': avgh, 'avgcd': avgd, 'avgca': avga,
        'b365c>2.5': b365_over,  'b365c<2.5': b365_under,
        'pc>2.5': avg_over,  'pc<2.5': avg_under,
        'maxc>2.5': avg_over, 'maxc<2.5': avg_under,
        'avgc>2.5': avg_over, 'avgc<2.5': avg_under,
        'ahch': -0.25,
        'b365cahh': 1.95, 'b365caha': 1.95,
        'pcahh': 1.92,    'pcaha': 1.92,
        'maxcahh': 1.98,  'maxcaha': 1.98,
        'avgcahh': 1.93,  'avgcaha': 1.93,
        # Other bookmakers — mirror avg
        'bfh': avgh,  'bfd': avgd,  'bfa': avga,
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
    row.update(odds_defaults)

    return row


def predict(args):
    # Load model and history
    model   = joblib.load(MODEL_PATH)
    df_hist = load_history()
    df_hist['date'] = pd.to_datetime(df_hist['date'])

    match_date = pd.to_datetime(args.date)

    print(f"\n{'='*55}")
    print(f"  PREDICTION: {args.home} vs {args.away}")
    print(f"  Date:       {args.date}  |  League: {args.league}")
    print(f"  Avg Over 2.5: {args.avg_over}  |  Avg Under 2.5: {args.avg_under}")
    print(f"{'='*55}")

    # Build feature row
    row = build_feature_row(args, df_hist, match_date)
    X   = pd.DataFrame([row])

    # Rename special characters to match training
    X.columns = X.columns.str.replace('>', 'gt', regex=False).str.replace('<', 'lt', regex=False)

    # Align columns with model's expected features
    model_features = model.booster_.feature_name()
    for col in model_features:
        if col not in X.columns:
            X[col] = 0.0
    X = X[model_features]

    # Predict
    proba        = model.predict_proba(X)[0]
    under_prob   = proba[0]
    over_prob    = proba[1]
    prediction   = 'OVER 2.5' if over_prob > under_prob else 'UNDER 2.5'
    confidence   = max(over_prob, under_prob)

    print(f"\n  Over 2.5  probability:  {over_prob*100:.1f}%")
    print(f"  Under 2.5 probability:  {under_prob*100:.1f}%")
    print(f"\n  ► Prediction:  {prediction}")
    print(f"  ► Confidence:  {confidence*100:.1f}%")

    # Implied probability from odds for comparison
    if args.avg_over and args.avg_under:
        implied_over  = 1 / args.avg_over  * 100
        implied_under = 1 / args.avg_under * 100
        print(f"\n  Bookmaker implied Over:  {implied_over:.1f}%")
        print(f"  Bookmaker implied Under: {implied_under:.1f}%")
        diff = over_prob * 100 - implied_over
        if abs(diff) > 3:
            print(f"\n  ⚡ Edge detected: model vs market = {diff:+.1f}% on Over 2.5")

    print(f"{'='*55}\n")

    return over_prob, under_prob, prediction


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict Over/Under 2.5 Goals')

    # Required
    parser.add_argument('--home',      required=True,  help='Home team name (e.g. "Arsenal")')
    parser.add_argument('--away',      required=True,  help='Away team name (e.g. "Chelsea")')
    parser.add_argument('--date',      required=True,  help='Match date YYYY-MM-DD')
    parser.add_argument('--league',    required=True,  help='League code: E0, SP1, D1, I1, F1')
    parser.add_argument('--avg_over',  required=True,  type=float, help='Avg bookmaker Over 2.5 odds')
    parser.add_argument('--avg_under', required=True,  type=float, help='Avg bookmaker Under 2.5 odds')

    # Optional — odds from specific bookmakers
    parser.add_argument('--b365_over',  type=float, default=None)
    parser.add_argument('--b365_under', type=float, default=None)
    parser.add_argument('--avgh',  type=float, default=None, help='Avg home win odds')
    parser.add_argument('--avgd',  type=float, default=None, help='Avg draw odds')
    parser.add_argument('--avga',  type=float, default=None, help='Avg away win odds')
    parser.add_argument('--b365h', type=float, default=None)
    parser.add_argument('--b365d', type=float, default=None)
    parser.add_argument('--b365a', type=float, default=None)

    args = parser.parse_args()
    predict(args)