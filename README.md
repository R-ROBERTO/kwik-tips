# ⚡ Kwik Tips — AI-Powered Football Betting Intelligence

> Model-driven Over/Under 2.5 predictions across Europe's top 5 leagues. No noise. Just signal.

---

## What Is This

Kwik Tips is a full-stack football prediction system built from scratch. It collects 16 seasons of match data, engineers 288 features with strict anti-leakage design, trains machine learning models using temporal splits, scrapes live fixtures and odds, generates Kelly Criterion betslips, and serves everything through a clean web interface.

This is not a tipster site. It is a **decision engine** that converts model probabilities into money allocation under uncertainty.

---

## Model Performance

| Model | Task | Test Accuracy | Macro F1 | ROC-AUC |
|---|---|---|---|---|
| LightGBM | Which half has more goals | 41.0% | 0.416 | — |
| XGBoost | Which half has more goals | 42.2% | 0.422 | — |
| MLP Neural Network | Which half has more goals | 48.4% | 0.355 | — |
| **LightGBM** | **Over/Under 2.5 Goals** | **78.4%** | **0.782** | **0.869** |

Trained on **28,338 matches** across **16 seasons** (2010/11 — 2025/26) from the Premier League, La Liga, Bundesliga, Serie A, and Ligue 1.

The Over/Under model was verified clean — performance holds at **0.7848 accuracy** even after removing all half-specific features, confirming the signal comes from bookmaker odds and rolling averages, not leakage.

---

## Key Design Decisions

### No Random Splits — Ever
All train/val/test splits are **temporal by season**:
- Train: seasons up to 2022/23
- Validation: 2023/24
- Test: 2024/25 onwards (locked away until final evaluation)

Random splits would leak future team form data into training via rolling averages, inflating performance metrics.

### Shift(1) Lag on All Rolling Features
Every rolling average (MA3, MA5, MA10) uses `.shift(1)` before `.rolling()`. This ensures each match's features only use data from **prior matches** — not the current one. A common mistake in sports ML that we explicitly fixed.

### Leakage Investigation
The existing `Target` column in the raw data encoded the **full-time match result** (not which half had more goals). This was caught through cross-tabulation and corrected before any training. The target was rebuilt from scratch using `hthg` and `half_time_away_goals`.

### Overconfident Predictions Filtered
Predictions above **93% confidence** are discarded. These are almost always caused by sparse team history (newly promoted clubs) producing unreliable rolling averages that skew the model. League average fallbacks are used for teams with fewer than 5 historical matches.

---

## Tech Stack

- **ML:** LightGBM, XGBoost, scikit-learn, MLPClassifier
- **Backend:** Flask, SQLite, python-dotenv
- **Frontend:** HTML5, CSS3, Bootstrap 5, Bootstrap Icons, Bebas Neue + Barlow fonts
- **Data:** football-data.co.uk, football-data.org API, the-odds-api.com
- **Other:** pandas, numpy, joblib, requests, selenium, beautifulsoup4

---

## Project Structure

```
kwik-tips/
├── app.py                           # Flask backend — API + betslip engine
├── frontend/
│   └── index.html                   # Kwik Tips web interface (street/bold design)
├── src/
│   ├── data_collection.py           # Raw match data collection (football-data.co.uk)
│   ├── feature_engineering.py       # Rolling stats, form, H2H, half-specific features
│   ├── clean_engineered_features.py # Post-engineering data cleaning pipeline
│   ├── train_model.py               # Half-goals LightGBM + XGBoost training
│   ├── train_model_ou.py            # Over/Under 2.5 LightGBM training + evaluation
│   ├── scraper.py                   # Live fixtures + odds scraper with team name mapping
│   ├── predict.py                   # Single match prediction CLI
│   └── validate_features.py         # Feature validation and visualization
├── models/                          # Saved model files (not tracked in git)
├── data/                            # Raw and processed data (not tracked in git)
├── predictions/                     # Scraper JSON output and SQLite bet history
├── notebooks/
│   └── eda.ipynb                    # Exploratory data analysis
└── requirements.txt
```

---

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/yourusername/kwik-tips.git
cd kwik-tips
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Collect historical data

```bash
python src/data_collection.py
```

This downloads 16 seasons of match data from football-data.co.uk for all 5 leagues.

### 3. Engineer features

```bash
python src/feature_engineering.py
python src/clean_engineered_features.py
```

### 4. Train the model

```bash
# Train Over/Under 2.5 model (recommended)
python src/train_model_ou.py

# Optional: tune hyperparameters first
python src/train_model_ou.py tune

# Final test set evaluation (run once only)
python src/train_model_ou.py final
```

### 5. Set up API keys

Create a `.env` file in the project root:

```
FOOTBALL_DATA_API_KEY=your_key_here
ODDS_API_KEY=your_key_here
```

Get free keys from:
- [football-data.org](https://www.football-data.org) — fixtures and results
- [the-odds-api.com](https://the-odds-api.com) — bookmaker odds (500 requests/month free)

### 6. Run the backend

```bash
python app.py
```

Flask starts on `http://localhost:5000`. The scraper runs automatically on startup and fetches the next 7 days of fixtures and odds.

### 7. Open the frontend

Visit `http://localhost:5000` in your browser.

---

## How It Works

### Feature Engineering (288 features)

| Feature Group | Count | Description |
|---|---|---|
| Rolling goals (MA3, MA5, MA10) | 18 | Goals scored/conceded per team, 3/5/10 game windows |
| Half-specific rolling (MA3, MA5) | 24 | First half and second half goals per team |
| Form indicators (L3, L5) | 8 | Points and wins in last 3/5 matches |
| Head-to-head | 3 | Goals avg, home win rate, goal diff between the two teams |
| League context | 3 | League avg goals, home win rate, draw rate |
| Match context | 4 | Day of week, month, weekend flag, season progress |
| Bookmaker odds | 150+ | Result odds, Over/Under, Asian handicap from multiple bookmakers |

### Betslip Engine

Filters qualify bets by:
- Model probability ≥ **65%** and ≤ **93%**
- Edge over bookmaker ≥ **5%**
- Odds between **1.50** and **2.50**
- Maximum **4 bets** per slip

Stakes calculated using **fractional Kelly Criterion** with risk level auto-assigned:

| Edge | Risk Level | Kelly Fraction |
|---|---|---|
| ≥ 15% | Aggressive | 1.0× Kelly |
| ≥ 8% | Moderate | 0.5× Kelly |
| < 8% | Conservative | 0.25× Kelly |

Maximum stake capped at **20% of bankroll** per bet. Accumulator stake capped at **5% of bankroll**.

### Live Scraper

- Fetches upcoming fixtures from football-data.org API
- Fetches real-time Over/Under and match result odds from the-odds-api.com
- Maps 100+ API team names to historical data names
- Falls back to league average stats for teams with fewer than 5 historical matches
- Runs automatically on Flask startup, refreshable via `/api/refresh`

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/predictions` | All predictions filtered by league/type |
| POST | `/api/betslip` | Generate betslip `{"bankroll": 1000}` |
| GET | `/api/history` | All saved bet history |
| POST | `/api/history` | Save a betslip to history |
| DELETE | `/api/history/<id>` | Delete a history entry |
| POST | `/api/refresh` | Trigger manual scraper refresh |
| GET | `/api/status` | Backend health check |

---

## Leagues Covered

| League | Code | Country |
|---|---|---|
| Premier League | E0 | 🏴󠁧󠁢󠁥󠁮󠁧󠁿 England |
| La Liga | SP1 | 🇪🇸 Spain |
| Bundesliga | D1 | 🇩🇪 Germany |
| Serie A | I1 | 🇮🇹 Italy |
| Ligue 1 | F1 | 🇫🇷 France |

---

## What's Not Included in This Repo

- Trained model files (`models/*.pkl`) — too large for git. Train locally using the steps above.
- Historical match data (`data/`) — collected automatically via `data_collection.py`.
- API keys — add your own in `.env`.
- Predictions JSON and bet history database — generated at runtime.

---

## Important Notes

- This project is for educational and research purposes only
- Past model performance does not guarantee future results
- Bet responsibly. Never risk money you can't afford to lose.

---

## Made with ❤️ by The Water Goat